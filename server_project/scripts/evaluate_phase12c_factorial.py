#!/usr/bin/env python3
"""Evaluate the complete Phase 12C rate-transfer factorial matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from barofusion.datasets.sequence_dataset import (
    ADVIOSequenceDataset,
    collate_advio_sequences,
)
from barofusion.evaluation.rate_transfer import (
    aggregate_event_corrections,
    mismatch_penalties,
    sequence_rate_metrics,
)
from barofusion.models.factorial_residual import (
    FACTORIAL_SPECS,
    phase12c_model_from_checkpoint,
)
from barofusion.preprocessing.normalization import NormalizerState
from barofusion.training.trainer import move_batch_to_device

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase12c_factorial.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def normalizer_file(output_root: Path, train_rate: str, fold: str) -> Path:
    if train_rate == "native":
        return output_root / "audits/normalizers" / f"{fold}.json"
    return output_root / "audits/normalizers_phase11_7/causal_0p5hz" / f"{fold}.json"


def rate_view(
    output_root: Path, test_rate: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = output_root / "phase11_7/rate_views"
    return (
        pd.read_parquet(root / f"{test_rate}_events.parquet"),
        pd.read_parquet(root / f"{test_rate}_event_horizons.parquet"),
        pd.read_parquet(root / f"{test_rate}_time_horizons.parquet"),
    )


def model_settings(config: dict[str, Any]) -> dict[str, Any]:
    loaded = yaml.safe_load((PROJECT_ROOT / config["model_config"]).read_text())
    return {"event_feature_dim": int(loaded["event_feature_dim"]), **loaded["model"]}


def infer_events(
    *,
    checkpoint_file: Path,
    normalizer: NormalizerState,
    settings: dict[str, Any],
    dataset: ADVIOSequenceDataset,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    model = phase12c_model_from_checkpoint(
        checkpoint, normalizer=normalizer, model_settings=settings
    ).to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_advio_sequences,
    )
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for original in loader:
            batch = move_batch_to_device(original, device)
            output = model(
                imu_values=batch["imu_values"],
                imu_mask=batch["imu_mask"],
                event_features=batch["event_features"],
                event_mask=batch["event_mask"],
            )
            for batch_index, sequence in enumerate(original["sequence_id"]):
                count = int(original["event_mask"][batch_index].sum())
                for position in range(count):
                    rows.append(
                        {
                            "sequence_id": str(sequence),
                            "event_index": int(original["event_index"][batch_index, position]),
                            "timestamp_s": float(original["timestamp_s"][batch_index, position]),
                            "delta_t_s": float(original["delta_t_s"][batch_index, position]),
                            "learned_correction_m": float(output.residual_mean[batch_index, position].cpu()),
                            "raw_output": float(output.raw_output[batch_index, position].cpu()),
                            "normalized_output": float(output.normalized_output[batch_index, position].cpu()),
                            "saturation_90": bool(output.saturation_mask_90[batch_index, position].cpu()),
                        }
                    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows), checkpoint["provenance"]


def event_dataset(
    *,
    output_root: Path,
    processed_root: Path,
    test_rate: str,
    sequences: list[str],
    normalizer: NormalizerState,
) -> tuple[ADVIOSequenceDataset, pd.DataFrame]:
    events, event_horizons, time_horizons = rate_view(output_root, test_rate)
    dataset = ADVIOSequenceDataset(
        events,
        event_horizons,
        time_horizons,
        processed_root,
        allowed_sequence_ids=sequences,
        normalizer=normalizer,
        barometer_only=True,
        cache_items=True,
    )
    return dataset, events.loc[events["sequence_id"].isin(sequences)].copy()


def add_rate_mapping(prediction: pd.DataFrame, view_events: pd.DataFrame) -> pd.DataFrame:
    mapping = view_events[
        [
            "sequence_id",
            "baro_event_index",
            "source_baro_event_index",
            "previous_source_baro_event_index",
            "delta_t_s",
        ]
    ].rename(columns={"baro_event_index": "event_index"})
    return prediction.merge(
        mapping,
        on=["sequence_id", "event_index"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_rate_view"),
    )


def bootstrap_effect(
    frame: pd.DataFrame,
    *,
    value: str,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    grouped = frame.groupby("sequence_id", sort=True)[value]
    if grouped.size().ne(1).any():
        raise RuntimeError("factorial bootstrap expects one paired contrast per sequence")
    values = grouped.first().to_numpy(float)
    if len(values) < 2:
        raise RuntimeError("factorial bootstrap requires at least two sequences")
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(values), size=(int(repetitions), len(values)))
    draws = values[indexes].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "repetitions": int(repetitions),
        "bootstrap_seed": int(seed),
        "cluster_count": len(values),
        "observation_count": len(values),
    }


def with_combined_direction(penalties: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "model",
        "source_fold",
        "source_seed",
        "sequence_id",
        "tau_s",
        "metric",
    ]
    combined = penalties.groupby(keys, as_index=False)["penalty"].mean()
    combined["direction"] = "combined"
    return pd.concat([penalties, combined], ignore_index=True, sort=False)


def factorial_statistics(
    penalties: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ].copy()
    primary = with_combined_direction(primary)
    index = ["source_fold", "source_seed", "sequence_id", "direction"]
    wide = primary.pivot_table(index=index, columns="model", values="penalty", aggfunc="first").reset_index()
    required = set(config["conditions"])
    if not required.issubset(wide.columns):
        raise RuntimeError("factorial penalty matrix is incomplete")
    du, db, ru, rb = (
        wide["direct_unbounded"],
        wide["direct_bounded"],
        wide["rate_unbounded"],
        wide["rate_bounded"],
    )
    wide["time_scaling_marginal_effect"] = 0.5 * ((ru - du) + (rb - db))
    wide["bounding_marginal_effect"] = 0.5 * ((db - du) + (rb - ru))
    wide["time_scaling_unbounded_effect"] = ru - du
    wide["time_scaling_bounded_effect"] = rb - db
    wide["bounding_direct_effect"] = db - du
    wide["bounding_rate_effect"] = rb - ru
    wide["interaction_effect"] = rb - ru - db + du
    effect_columns = [
        "time_scaling_marginal_effect",
        "bounding_marginal_effect",
        "time_scaling_unbounded_effect",
        "time_scaling_bounded_effect",
        "bounding_direct_effect",
        "bounding_rate_effect",
        "interaction_effect",
    ]
    repetitions = int(config["statistics"]["bootstrap_repetitions"])
    bootstrap_seed = int(config["statistics"]["bootstrap_seed"])
    effect_rows = []
    for direction in ("native_train", "0p5_train", "combined"):
        selected = wide.loc[wide.direction.eq(direction)]
        for seed_label, seed_frame in [
            *( (str(seed), selected.loc[selected.source_seed.eq(seed)]) for seed in config["seeds"] ),
            ("pooled_seed_mean", selected.groupby("sequence_id", as_index=False)[effect_columns].mean()),
        ]:
            for effect in effect_columns:
                values = seed_frame[["sequence_id", effect]].dropna()
                result = bootstrap_effect(
                    values,
                    value=effect,
                    repetitions=repetitions,
                    seed=bootstrap_seed,
                )
                loo = []
                for sequence in values.sequence_id.unique():
                    loo.append(float(values.loc[~values.sequence_id.eq(sequence), effect].mean()))
                effect_rows.append(
                    {
                        "direction": direction,
                        "seed_scope": seed_label,
                        "effect": effect,
                        "sign_convention": "time/rate minus direct or bounded minus unbounded; negative reduces penalty",
                        **result,
                        "leave_one_sequence_out_min": min(loo),
                        "leave_one_sequence_out_max": max(loo),
                        "leave_one_sequence_out_sign_stable": bool(
                            all(value >= 0 for value in loo) or all(value <= 0 for value in loo)
                        ),
                    }
                )
    comparisons = [
        ("direct_unbounded_minus_rate_unbounded", "direct_unbounded", "rate_unbounded"),
        ("direct_bounded_minus_rate_bounded", "direct_bounded", "rate_bounded"),
        ("direct_unbounded_minus_direct_bounded", "direct_unbounded", "direct_bounded"),
        ("rate_unbounded_minus_rate_bounded", "rate_unbounded", "rate_bounded"),
    ]
    pair_rows = []
    for label, first, second in comparisons:
        wide[label] = wide[first] - wide[second]
        for direction in ("native_train", "0p5_train", "combined"):
            selected = wide.loc[wide.direction.eq(direction)]
            for seed_label, seed_frame in [
                *( (str(seed), selected.loc[selected.source_seed.eq(seed)]) for seed in config["seeds"] ),
                ("pooled_seed_mean", selected.groupby("sequence_id", as_index=False)[[label]].mean()),
            ]:
                values = seed_frame[["sequence_id", label]].dropna()
                result = bootstrap_effect(
                    values,
                    value=label,
                    repetitions=repetitions,
                    seed=bootstrap_seed,
                )
                pair_rows.append(
                    {
                        "direction": direction,
                        "seed_scope": seed_label,
                        "comparison": label,
                        "first_model": first,
                        "second_model": second,
                        "sign_convention": "first penalty minus second penalty; positive favors second",
                        **result,
                    }
                )
    return pd.DataFrame(effect_rows), pd.DataFrame(pair_rows), wide


def summary_table(sequence: pd.DataFrame) -> pd.DataFrame:
    primary = sequence.loc[sequence.tau_s.eq(16.0)].copy()
    per_seed = (
        primary.groupby(
            ["model", "train_rate", "test_rate", "source_seed"],
            as_index=False,
        )
        .agg(
            rmse_m=("rmse_m", "mean"),
            terminal_absolute_error_m=("terminal_error_m", "mean"),
            cumulative_drift_m=("cumulative_drift_m", "mean"),
            catastrophic_error_rate=("catastrophic_error_rate", "mean"),
            negative_transfer_rate=("negative_transfer_rate", "mean"),
            sequence_count=("sequence_id", "nunique"),
        )
    )
    return (
        per_seed.groupby(["model", "train_rate", "test_rate"], as_index=False)
        .agg(
            rmse_m=("rmse_m", "mean"),
            rmse_seed_std_m=("rmse_m", "std"),
            terminal_absolute_error_m=("terminal_absolute_error_m", "mean"),
            cumulative_drift_m=("cumulative_drift_m", "mean"),
            catastrophic_error_rate=("catastrophic_error_rate", "mean"),
            negative_transfer_rate=("negative_transfer_rate", "mean"),
            seed_count=("source_seed", "nunique"),
            sequence_count=("sequence_count", "max"),
        )
    )


def table_tex(frame: pd.DataFrame) -> str:
    primary = frame.loc[frame.test_rate.isin(["native", "causal_0p5hz"])].copy()
    lines = [
        "\\begin{tabular}{llrr}",
        "\\toprule",
        "Model & Train view & Native RMSE & 0.5-Hz RMSE \\\\",
        "\\midrule",
    ]
    labels = {
        "direct_unbounded": "Direct-Unbounded",
        "direct_bounded": "Direct-Bounded",
        "rate_unbounded": "Rate-Unbounded",
        "rate_bounded": "Rate-Bounded",
    }
    for model in labels:
        for train_rate in ("native", "causal_0p5hz"):
            selected = primary.loc[
                primary.model.eq(model) & primary.train_rate.eq(train_rate)
            ].set_index("test_rate")
            lines.append(
                f"{labels[model]} & {'native' if train_rate == 'native' else '0.5 Hz'} & "
                f"{selected.loc['native', 'rmse_m']:.4f} & "
                f"{selected.loc['causal_0p5hz', 'rmse_m']:.4f} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def figures(
    penalties: pd.DataFrame,
    effects: pd.DataFrame,
    saturation: pd.DataFrame,
    destination: Path,
) -> None:
    primary = penalties.loc[
        penalties.metric.eq("rmse_m") & penalties.tau_s.eq(16.0)
    ]
    ordered = ["direct_unbounded", "direct_bounded", "rate_unbounded", "rate_bounded"]
    labels = ["Direct\nunbounded", "Direct\nbounded", "Rate\nunbounded", "Rate\nbounded"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for axis, direction in zip(axes, ["native_train", "0p5_train"], strict=True):
        selected = primary.loc[primary.direction.eq(direction)]
        means = [selected.loc[selected.model.eq(model), "penalty"].mean() for model in ordered]
        axis.bar(labels, means, color=["#4C78A8", "#72B7B2", "#F58518", "#E45756"])
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(direction.replace("_", " "))
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("16-s mismatch penalty (m)")
    fig.tight_layout()
    fig.savefig(destination / "factorial_mismatch_penalty.pdf")
    plt.close(fig)

    selected = effects.loc[
        effects.seed_scope.eq("pooled_seed_mean") & effects.direction.eq("combined")
    ]
    names = ["time_scaling_marginal_effect", "bounding_marginal_effect", "interaction_effect"]
    rows = selected.set_index("effect").loc[names]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    values = rows["estimate"].to_numpy(float)
    errors = np.vstack([values - rows["ci_lower"], rows["ci_upper"] - values])
    ax.errorbar(np.arange(3), values, yerr=errors, fmt="o", capsize=4, color="#2F4B7C")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(3), ["time scaling", "bounding", "interaction"])
    ax.set_ylabel("effect on mismatch penalty (m)\nnegative is favorable")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination / "time_scaling_vs_bounding_effects.pdf")
    plt.close(fig)

    selected_sat = saturation.loc[saturation.bounded]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    labels_sat, values_sat = [], []
    for (model, train_rate), group in selected_sat.groupby(["model", "train_rate"]):
        labels_sat.append(f"{model.replace('_', ' ')}\n{train_rate}")
        values_sat.append(group["fraction_over_90_percent_bound"].mean())
    ax.bar(labels_sat, values_sat, color="#59A14F")
    ax.set_ylabel("fraction above 90% of bound")
    ax.tick_params(axis="x", labelrotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination / "saturation_rate.pdf")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = machine_paths()
    output_root = Path(paths["output_root"])
    processed_root = Path(paths["processed_root"])
    root = output_root / "phase12c"
    metric_root = root / "metrics"
    figure_root = root / "figures"
    table_root = root / "tables"
    audit_root = root / "audits"
    prediction_root = root / "predictions/factorial_events"
    for path in (metric_root, figure_root, table_root, audit_root, prediction_root):
        path.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(metric_root / "factorial_training_manifest.csv")
    if len(manifest) != 120 or not manifest.status.eq("completed").all():
        raise RuntimeError("all 120 factorial jobs must be completed before evaluation")
    grouped_architecture = manifest.groupby(["fold", "seed", "train_rate"])["architecture_sha256"].nunique()
    if grouped_architecture.max() != 1:
        raise RuntimeError("factorial architecture mismatch")
    grouped_training = manifest.groupby(["fold", "seed", "train_rate"])["training_signature_sha256"].nunique()
    if grouped_training.max() != 1:
        raise RuntimeError("factorial training mismatch")
    split = yaml.safe_load((PROJECT_ROOT / config["frozen_split"]).read_text())
    intervals = pd.read_parquet(output_root / "phase11_7/rate_views/frozen_intervals.parquet")
    settings = model_settings(config)
    device = torch.device(args.device)
    all_intervals: list[pd.DataFrame] = []
    saturation_rows: list[dict[str, Any]] = []
    inference_rows: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        fold = next(item for item in split["folds"] if item["fold_id"] == row.fold)
        normalizer_path = normalizer_file(output_root, row.train_rate, row.fold)
        normalizer = NormalizerState.load(normalizer_path)
        checkpoint_file = Path(row.checkpoint_path)
        for test_rate in config["test_rates"]:
            dataset, view_events = event_dataset(
                output_root=output_root,
                processed_root=processed_root,
                test_rate=test_rate,
                sequences=fold["test_groups"],
                normalizer=normalizer,
            )
            prediction, provenance = infer_events(
                checkpoint_file=checkpoint_file,
                normalizer=normalizer,
                settings=settings,
                dataset=dataset,
                device=device,
            )
            if provenance["condition"] != row.condition:
                raise RuntimeError("checkpoint condition mismatch")
            prediction = add_rate_mapping(prediction, view_events)
            prediction["model"] = row.condition
            prediction["source_fold"] = row.fold
            prediction["source_seed"] = row.seed
            prediction["train_rate"] = row.train_rate
            prediction["test_rate"] = test_rate
            destination = prediction_root / f"{row.condition}__{row.train_rate}__{test_rate}__{row.fold}__seed_{row.seed}.parquet"
            prediction.to_parquet(destination, index=False)
            fold_intervals = intervals.loc[intervals.sequence_id.isin(fold["test_groups"])]
            aggregated = aggregate_event_corrections(
                fold_intervals, prediction, correction_column="learned_correction_m"
            )
            aggregated["model"] = row.condition
            aggregated["source_fold"] = row.fold
            aggregated["source_seed"] = row.seed
            aggregated["train_rate"] = row.train_rate
            aggregated["test_rate"] = test_rate
            all_intervals.append(aggregated)
            saturation_rows.append(
                {
                    "model": row.condition,
                    "bounded": bool(row.bounded),
                    "time_scaled": bool(row.time_scaled),
                    "fold": row.fold,
                    "seed": row.seed,
                    "train_rate": row.train_rate,
                    "test_rate": test_rate,
                    "event_count": len(prediction),
                    "fraction_over_90_percent_bound": float(prediction.saturation_90.mean()) if row.bounded else float("nan"),
                    "fraction_over_99_percent_bound": float((prediction.normalized_output.abs() > 0.99).mean()) if row.bounded else float("nan"),
                    "raw_output_abs_p95": float(prediction.raw_output.abs().quantile(0.95)),
                    "correction_per_event_mean_m": float(prediction.learned_correction_m.mean()),
                    "correction_per_second_mean_mps": float((prediction.learned_correction_m / prediction.delta_t_s.clip(lower=1e-12)).mean()),
                }
            )
            inference_rows.append(
                {
                    "model": row.condition,
                    "fold": row.fold,
                    "seed": row.seed,
                    "train_rate": row.train_rate,
                    "test_rate": test_rate,
                    "checkpoint": str(checkpoint_file),
                    "checkpoint_sha256": sha256_file(checkpoint_file),
                    "prediction": str(destination),
                    "prediction_sha256": sha256_file(destination),
                    "normalizer": str(normalizer_path),
                    "normalizer_state_hash": normalizer.state_hash,
                    "test_rate_normalizer_refit": False,
                    "test_labels_used_for_selection": False,
                }
            )
    all_frame = pd.concat(all_intervals, ignore_index=True)
    primary = all_frame.test_rate.isin(["native", "causal_0p5hz"])
    keys = ["model", "source_fold", "source_seed", "train_rate", "interval_id"]
    common = (
        all_frame.loc[primary]
        .groupby(keys)["supported"]
        .agg(lambda values: bool(len(values) == 2 and values.all()))
        .rename("primary_common_supported")
        .reset_index()
    )
    all_frame = all_frame.merge(common, on=keys, how="left")
    all_frame["analysis_eligible"] = np.where(
        primary,
        all_frame.primary_common_supported.fillna(False),
        all_frame.supported,
    )
    all_frame.to_csv(metric_root / "factorial_ablation_all.csv", index=False)
    sequence = sequence_rate_metrics(all_frame.loc[all_frame.analysis_eligible])
    sequence.to_csv(metric_root / "factorial_ablation_sequence.csv", index=False)
    penalties = mismatch_penalties(sequence)
    penalties.to_csv(metric_root / "factorial_mismatch_penalties.csv", index=False)
    effects, pairwise, sequence_contrasts = factorial_statistics(penalties, config)
    effects.to_csv(metric_root / "factorial_main_effects.csv", index=False)
    pairwise.to_csv(metric_root / "factorial_pairwise.csv", index=False)
    sequence_contrasts.to_csv(metric_root / "factorial_sequence_contrasts.csv", index=False)
    saturation = pd.DataFrame(saturation_rows)
    saturation.to_csv(metric_root / "saturation_statistics.csv", index=False)
    inference = pd.DataFrame(inference_rows)
    inference.to_csv(audit_root / "factorial_inference_manifest.csv", index=False)
    diagnostics = []
    for row in manifest.itertuples(index=False):
        best_path = Path(row.checkpoint_path)
        last_path = best_path.parent / "last_checkpoint.pt"
        diagnostic_path = last_path if last_path.exists() else best_path
        checkpoint = torch.load(
            diagnostic_path, map_location="cpu", weights_only=False
        )
        history = checkpoint.get("history", [])
        clip = [item.get("train_gradient_clipping_frequency") for item in history if "train_gradient_clipping_frequency" in item]
        diagnostics.append(
            {
                "model": row.condition,
                "fold": row.fold,
                "seed": row.seed,
                "train_rate": row.train_rate,
                "reused_legacy_checkpoint": bool(row.reused_legacy_checkpoint),
                "convergence_epoch": int(checkpoint.get("best_epoch", checkpoint["epoch"])),
                "epochs_completed": len(history),
                "gradient_clipping_frequency": float(np.mean(clip)) if clip else float("nan"),
                "gradient_clipping_measurement_status": (
                    "recorded_phase12c_training"
                    if clip
                    else "not_recorded_in_reused_legacy_checkpoint"
                ),
                "diagnostic_checkpoint": str(diagnostic_path),
            }
        )
    pd.DataFrame(diagnostics).to_csv(metric_root / "factorial_training_diagnostics.csv", index=False)
    table = summary_table(sequence)
    table.to_csv(table_root / "factorial_ablation.csv", index=False)
    (table_root / "factorial_ablation.tex").write_text(table_tex(table))
    figures(penalties, effects, saturation, figure_root)
    audit = {
        "phase": "12C",
        "job_count": len(manifest),
        "inference_count": len(inference),
        "interval_rows": len(all_frame),
        "sequence_rows": len(sequence),
        "architecture_matched": True,
        "training_matched": True,
        "test_tuning": False,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
    }
    (audit_root / "factorial_evaluation_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

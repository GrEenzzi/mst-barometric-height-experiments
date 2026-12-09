#!/usr/bin/env python3
"""Run the frozen ADVIO train-rate by test-rate transfer matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_advio_residual as direct_train
import train_phase8_5_models as rate_train
from barofusion.datasets.sequence_dataset import (
    ADVIOSequenceDataset,
    collate_advio_sequences,
)
from barofusion.evaluation.cluster_bootstrap import cluster_mean_ci
from barofusion.evaluation.rate_transfer import (
    aggregate_event_corrections,
    mismatch_penalties,
    sequence_rate_metrics,
)
from barofusion.preprocessing.normalization import NormalizerState

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_7_rate_transfer.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalizer_path(output_root: Path, train_rate: str, fold: str) -> Path:
    if train_rate == "native":
        return output_root / "audits/normalizers" / f"{fold}.json"
    return (
        output_root
        / "audits/normalizers_phase11_7/causal_0p5hz"
        / f"{fold}.json"
    )


def _checkpoint_path(
    output_root: Path, model: str, train_rate: str, fold: str, seed: int
) -> Path:
    if train_rate == "native" and model == "barometer_mlp_direct":
        return (
            output_root
            / "checkpoints/phase6/screening/barometer_mlp"
            / fold
            / f"seed_{seed}/best_checkpoint.pt"
        )
    if train_rate == "native":
        return (
            output_root
            / "checkpoints/phase8_5/bounded_residual_rate"
            / fold
            / f"seed_{seed}/best_checkpoint.pt"
        )
    return (
        output_root
        / "checkpoints/phase11_7/causal_0p5hz"
        / model
        / fold
        / f"seed_{seed}/best_checkpoint.pt"
    )


def _prediction_path(
    output_root: Path, model: str, train_rate: str, fold: str, seed: int
) -> Path:
    if train_rate == "native" and model == "barometer_mlp_direct":
        return (
            output_root
            / "predictions/phase6"
            / f"screening__barometer_mlp__{fold}__seed_{seed}.csv"
        )
    return (
        output_root
        / "predictions/phase11"
        / f"bounded_residual_rate__{fold}__seed_{seed}.csv"
    )


def _rate_view(output_root: Path, test_rate: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = output_root / "phase11_7/rate_views"
    return (
        pd.read_parquet(root / f"{test_rate}_events.parquet"),
        pd.read_parquet(root / f"{test_rate}_event_horizons.parquet"),
        pd.read_parquet(root / f"{test_rate}_time_horizons.parquet"),
    )


def _dataset(
    output_root: Path,
    processed_root: Path,
    test_rate: str,
    sequences: list[str],
    normalizer: NormalizerState,
) -> tuple[ADVIOSequenceDataset, pd.DataFrame]:
    events, event_horizons, time_horizons = _rate_view(output_root, test_rate)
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


def _load_direct(
    config: dict[str, Any], checkpoint_path: Path, *, device: torch.device
):
    settings = yaml.safe_load(
        (PROJECT_ROOT / config["source_configs"]["residual_model"]).read_text()
    )
    model = direct_train.make_model(settings, "barometer_mlp").to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint["provenance"]


def _load_rate(
    checkpoint_path: Path,
    normalizer: NormalizerState,
    *,
    device: torch.device,
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    model = rate_train._make_model(
        spec={
            "name": "bounded_residual_rate",
            "kind": "bounded_residual_rate",
            "centered_target": False,
            "feature_ablation": [],
        },
        normalizer=normalizer,
        alpha=float(provenance["alpha_source_only"]),
        b_max=float(provenance["b_max_mps_source_only"]),
        backbone="barometer_mlp",
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    calibration = json.loads(
        (checkpoint_path.parent / "validation_bias_correction.json").read_text()
    )
    return model.eval(), provenance, float(calibration["global_bias_rate_frozen_mps"])


def _reuse_native(
    output_root: Path,
    model: str,
    fold: str,
    seed: int,
    view_events: pd.DataFrame,
) -> pd.DataFrame:
    source = pd.read_csv(_prediction_path(output_root, model, "native", fold, seed))
    if model == "barometer_mlp_direct":
        source = source.rename(columns={"predicted_residual": "learned_correction_m"})
    else:
        source = source.rename(
            columns={
                "predicted_residual_val_bias_corrected_m": "learned_correction_m"
            }
        )
    mapping = view_events[
        [
            "sequence_id",
            "baro_event_index",
            "source_baro_event_index",
            "previous_source_baro_event_index",
            "delta_t_s",
        ]
    ].rename(columns={"baro_event_index": "event_index"})
    result = source.merge(
        mapping,
        on=["sequence_id", "event_index"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_rate_view"),
    )
    if result["source_baro_event_index"].isna().any():
        raise RuntimeError("native reused prediction/event mapping incomplete")
    return result


def _infer(
    config: dict[str, Any],
    output_root: Path,
    processed_root: Path,
    *,
    model_name: str,
    train_rate: str,
    test_rate: str,
    fold: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fold_id = str(fold["fold_id"])
    normalizer_path = _normalizer_path(output_root, train_rate, fold_id)
    normalizer = NormalizerState.load(normalizer_path)
    if set(normalizer.train_groups) != set(fold["train_groups"]):
        raise RuntimeError("train-rate normalizer/fold mismatch")
    dataset, view_events = _dataset(
        output_root,
        processed_root,
        test_rate,
        fold["test_groups"],
        normalizer,
    )
    checkpoint_path = _checkpoint_path(
        output_root, model_name, train_rate, fold_id, seed
    )
    if train_rate == "native" and test_rate == "native":
        prediction = _reuse_native(output_root, model_name, fold_id, seed, view_events)
        provenance = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )["provenance"]
        reused = True
    else:
        loader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_advio_sequences,
        )
        if model_name == "barometer_mlp_direct":
            model, provenance = _load_direct(config, checkpoint_path, device=device)
            prediction = direct_train.predict_loader(
                model,
                loader,
                device=device,
                fold_id=fold_id,
                seed=seed,
                experiment=f"phase11_7_{train_rate}_to_{test_rate}",
            ).rename(columns={"predicted_residual": "learned_correction_m"})
        else:
            model, provenance, bias = _load_rate(
                checkpoint_path, normalizer, device=device
            )
            prediction = rate_train._predict(model, loader, device=device)
            prediction["learned_correction_m"] = (
                prediction["predicted_residual_m"] + bias * prediction["delta_t_s"]
            )
        mapping = view_events[
            [
                "sequence_id",
                "baro_event_index",
                "source_baro_event_index",
                "previous_source_baro_event_index",
                "delta_t_s",
            ]
        ].rename(columns={"baro_event_index": "event_index"})
        prediction = prediction.merge(
            mapping,
            on=["sequence_id", "event_index"],
            how="left",
            validate="one_to_one",
            suffixes=("", "_rate_view"),
        )
        reused = False
    if provenance["normalizer_state_hash"] != normalizer.state_hash:
        raise RuntimeError("checkpoint normalizer does not match train-rate normalizer")
    prediction["model"] = model_name
    prediction["source_fold"] = fold_id
    prediction["source_seed"] = seed
    prediction["train_rate"] = train_rate
    prediction["test_rate"] = test_rate
    prediction["sampling_strategy"] = (
        "native" if test_rate == "native" else "causal_last_observation"
    )
    metadata = {
        "model": model_name,
        "fold": fold_id,
        "seed": seed,
        "train_rate": train_rate,
        "test_rate": test_rate,
        "resampling_strategy": (
            "native" if test_rate == "native" else "causal_last_observation"
        ),
        "data_manifest_hash": config["native_reuse"][
            "canonical_signature_sha256"
        ],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "normalizer_path": str(normalizer_path),
        "normalizer_state_hash": normalizer.state_hash,
        "normalizer_file_sha256": _sha256(normalizer_path),
        "native_prediction_reused": reused,
        "test_rate_normalizer_refit": False,
    }
    return prediction, metadata


def main() -> int:
    args = parse_args()
    run_started = datetime.now(timezone.utc).isoformat()
    config = yaml.safe_load(args.config.read_text())
    paths = _paths()
    output_root = Path(paths["output_root"])
    processed_root = Path(paths["processed_root"])
    split = yaml.safe_load((PROJECT_ROOT / config["frozen_split"]).read_text())
    intervals = pd.read_parquet(
        output_root / "phase11_7/rate_views/frozen_intervals.parquet"
    )
    event_root = output_root / "predictions/phase11_7/cross_rate_events"
    event_root.mkdir(parents=True, exist_ok=True)
    all_rows, inference_manifest = [], []
    device = torch.device(args.device)
    for model_name in config["models"]:
        for fold in split["folds"]:
            fold_id = str(fold["fold_id"])
            fold_intervals = intervals.loc[
                intervals["sequence_id"].isin(fold["test_groups"])
            ]
            for seed in map(int, config["seeds"]):
                for train_rate in config["primary_train_rates"]:
                    for test_rate in [
                        *config["primary_test_rates"],
                        *config["stress_test_rates"],
                    ]:
                        started = datetime.now(timezone.utc).isoformat()
                        prediction, metadata = _infer(
                            config,
                            output_root,
                            processed_root,
                            model_name=model_name,
                            train_rate=train_rate,
                            test_rate=test_rate,
                            fold=fold,
                            seed=seed,
                            device=device,
                        )
                        filename = (
                            f"{model_name}__{train_rate}__{test_rate}__{fold_id}__seed_{seed}.parquet"
                        )
                        destination = event_root / filename
                        prediction.to_parquet(destination, index=False)
                        aggregated = aggregate_event_corrections(
                            fold_intervals,
                            prediction,
                            correction_column="learned_correction_m",
                        )
                        aggregated["model"] = model_name
                        aggregated["source_fold"] = fold_id
                        aggregated["source_seed"] = seed
                        aggregated["train_rate"] = train_rate
                        aggregated["test_rate"] = test_rate
                        aggregated["sampling_strategy"] = (
                            "native"
                            if test_rate == "native"
                            else "causal_last_observation"
                        )
                        aggregated["mean_predicted_rate_mps"] = np.where(
                            model_name == "bounded_residual_rate",
                            aggregated["learned_correction_sum_m"]
                            / aggregated["duration_s"].clip(lower=1e-12),
                            np.nan,
                        )
                        all_rows.append(aggregated)
                        metadata.update(
                            {
                                "command": " ".join(sys.argv),
                                "git_commit": subprocess.check_output(
                                    ["git", "rev-parse", "HEAD"],
                                    cwd=PROJECT_ROOT,
                                    text=True,
                                ).strip(),
                                "config_sha256": _sha256(args.config),
                                "split_sha256": _sha256(
                                    PROJECT_ROOT / config["frozen_split"]
                                ),
                                "prediction_path": str(destination),
                                "prediction_sha256": _sha256(destination),
                                "prediction_rows": len(prediction),
                                "start_time_utc": started,
                                "end_time_utc": datetime.now(timezone.utc).isoformat(),
                                "exit_code": 0,
                                "stdout_path": str(
                                    output_root
                                    / "logs/phase11_7/cross_rate_inference.out"
                                ),
                                "stderr_path": str(
                                    output_root
                                    / "logs/phase11_7/cross_rate_inference.err"
                                ),
                            }
                        )
                        inference_manifest.append(metadata)
                        del prediction
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
    all_interval = pd.concat(all_rows, ignore_index=True)
    fixed = all_interval.loc[
        all_interval["model"].eq("barometer_mlp_direct")
        & all_interval["train_rate"].eq("native")
    ].copy()
    fixed["model"] = "fixed_physics"
    fixed["train_rate"] = "not_applicable"
    fixed["learned_correction_sum_m"] = 0.0
    fixed["prediction_m"] = fixed["physical_prediction_m"]
    fixed["signed_error_m"] = (
        fixed["physical_prediction_m"] - fixed["delta_height_gt_m"]
    )
    fixed["absolute_error_m"] = fixed["signed_error_m"].abs()
    fixed["correction_per_event_m"] = 0.0
    fixed["correction_per_second_mps"] = 0.0
    fixed["mean_predicted_rate_mps"] = np.nan
    all_interval = pd.concat([all_interval, fixed], ignore_index=True, sort=False)
    primary = all_interval["test_rate"].isin(config["primary_test_rates"])
    common_keys = [
        "model",
        "source_fold",
        "source_seed",
        "train_rate",
        "interval_id",
    ]
    common = (
        all_interval.loc[primary]
        .groupby(common_keys)["supported"]
        .agg(lambda values: bool(len(values) == 2 and values.all()))
        .rename("primary_common_supported")
        .reset_index()
    )
    all_interval = all_interval.merge(common, on=common_keys, how="left")
    all_interval["analysis_eligible"] = np.where(
        primary,
        all_interval["primary_common_supported"].fillna(False),
        all_interval["supported"],
    )
    metric_root = output_root / "metrics"
    metric_root.mkdir(parents=True, exist_ok=True)
    all_interval.to_csv(metric_root / "phase11_7_rate_transfer_all.csv", index=False)
    sequence = sequence_rate_metrics(
        all_interval.loc[all_interval["analysis_eligible"]]
    )
    sequence.to_csv(metric_root / "phase11_7_rate_transfer_sequence.csv", index=False)
    penalties = mismatch_penalties(sequence)
    paired_keys = [
        "source_fold",
        "source_seed",
        "sequence_id",
        "tau_s",
        "direction",
        "metric",
    ]
    wide = penalties.pivot_table(
        index=paired_keys, columns="model", values="penalty", aggfunc="first"
    ).reset_index()
    if set(config["models"]).issubset(wide.columns):
        wide["delta_penalty"] = (
            wide["barometer_mlp_direct"] - wide["bounded_residual_rate"]
        )
        penalties = penalties.merge(
            wide[paired_keys + ["delta_penalty"]], on=paired_keys, how="left"
        )
    penalties.to_csv(metric_root / "phase11_7_mismatch_penalties.csv", index=False)
    analysis_config = yaml.safe_load(
        (PROJECT_ROOT / "configs/analysis/phase11_7_accumulation.yaml").read_text()
    )
    repetitions = int(analysis_config["bootstrap"]["repetitions"])
    bootstrap_seed = int(analysis_config["bootstrap"]["seed"])
    bootstrap_rows = []
    seed_mean = (
        penalties.groupby(
            ["model", "sequence_id", "direction", "metric", "tau_s"],
            as_index=False,
        )["penalty"]
        .mean()
    )
    for keys, group in seed_mean.groupby(
        ["model", "direction", "metric", "tau_s"], dropna=False
    ):
        if group["sequence_id"].nunique() < 2:
            continue
        result = cluster_mean_ci(
            group,
            group_column="sequence_id",
            value_column="penalty",
            repetitions=repetitions,
            seed=bootstrap_seed,
        )
        bootstrap_rows.append(
            {
                "experiment": "A_rate_transfer",
                "effect": "mismatch_penalty",
                "model": keys[0],
                "direction": keys[1],
                "metric": keys[2],
                "tau_s": keys[3],
                **{key: value for key, value in result.items() if key != "draws"},
            }
        )
    if "delta_penalty" in penalties:
        delta = (
            penalties.dropna(subset=["delta_penalty"])
            .groupby(["sequence_id", "direction", "metric", "tau_s"], as_index=False)[
                "delta_penalty"
            ]
            .mean()
        )
        for keys, group in delta.groupby(["direction", "metric", "tau_s"]):
            if group["sequence_id"].nunique() < 2:
                continue
            result = cluster_mean_ci(
                group,
                group_column="sequence_id",
                value_column="delta_penalty",
                repetitions=repetitions,
                seed=bootstrap_seed,
            )
            bootstrap_rows.append(
                {
                    "experiment": "A_rate_transfer",
                    "effect": "delta_penalty_direct_minus_rate",
                    "model": "paired",
                    "direction": keys[0],
                    "metric": keys[1],
                    "tau_s": keys[2],
                    **{key: value for key, value in result.items() if key != "draws"},
                }
            )
    primary_combined = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ]
    combined = (
        primary_combined.groupby(["model", "sequence_id"], as_index=False)["penalty"]
        .mean()
    )
    for model, group in combined.groupby("model"):
        result = cluster_mean_ci(
            group,
            group_column="sequence_id",
            value_column="penalty",
            repetitions=repetitions,
            seed=bootstrap_seed,
        )
        bootstrap_rows.append(
            {
                "experiment": "A_rate_transfer",
                "effect": "combined_direction_mismatch_penalty",
                "model": model,
                "direction": "combined",
                "metric": "rmse_m",
                "tau_s": 16.0,
                **{key: value for key, value in result.items() if key != "draws"},
            }
        )
    if "delta_penalty" in primary_combined:
        combined_delta = (
            primary_combined.dropna(subset=["delta_penalty"])
            .groupby("sequence_id", as_index=False)["delta_penalty"]
            .mean()
        )
        result = cluster_mean_ci(
            combined_delta,
            group_column="sequence_id",
            value_column="delta_penalty",
            repetitions=repetitions,
            seed=bootstrap_seed,
        )
        bootstrap_rows.append(
            {
                "experiment": "A_rate_transfer",
                "effect": "combined_direction_delta_penalty_direct_minus_rate",
                "model": "paired",
                "direction": "combined",
                "metric": "rmse_m",
                "tau_s": 16.0,
                **{key: value for key, value in result.items() if key != "draws"},
            }
        )
    pd.DataFrame(bootstrap_rows).to_csv(
        metric_root / "phase11_7_cluster_bootstrap.csv", index=False
    )
    manifest_root = output_root / "manifests"
    artifact_counts = {
        metric_root / "phase11_7_rate_transfer_all.csv": len(all_interval),
        metric_root / "phase11_7_rate_transfer_sequence.csv": len(sequence),
        metric_root / "phase11_7_mismatch_penalties.csv": len(penalties),
        metric_root / "phase11_7_cluster_bootstrap.csv": len(bootstrap_rows),
    }
    for artifact, artifact_count in artifact_counts.items():
        inference_manifest.append(
            {
                "model": "derived_summary",
                "fold": "all_frozen_folds",
                "seed": "three_seed_protocol",
                "train_rate": "native_and_causal_0p5hz",
                "test_rate": "native_causal_0p5hz_causal_0p25hz",
                "resampling_strategy": "native_or_causal_last_observation",
                "data_manifest_hash": config["native_reuse"][
                    "canonical_signature_sha256"
                ],
                "checkpoint_path": "see member inference rows",
                "checkpoint_sha256": "see member inference rows",
                "normalizer_path": "see train-rate member inference rows",
                "normalizer_state_hash": "see member inference rows",
                "normalizer_file_sha256": "see member inference rows",
                "native_prediction_reused": True,
                "test_rate_normalizer_refit": False,
                "command": " ".join(sys.argv),
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
                ).strip(),
                "config_sha256": _sha256(args.config),
                "split_sha256": _sha256(PROJECT_ROOT / config["frozen_split"]),
                "prediction_path": str(artifact),
                "prediction_sha256": _sha256(artifact),
                "prediction_rows": artifact_count,
                "start_time_utc": run_started,
                "end_time_utc": datetime.now(timezone.utc).isoformat(),
                "exit_code": 0,
                "stdout_path": str(
                    output_root / "logs/phase11_7/cross_rate_inference.out"
                ),
                "stderr_path": str(
                    output_root / "logs/phase11_7/cross_rate_inference.err"
                ),
            }
        )
    pd.DataFrame(inference_manifest).to_csv(
        manifest_root / "phase11_7_inference_manifest.csv", index=False
    )
    print(
        json.dumps(
            {
                "event_prediction_files": len(inference_manifest),
                "interval_rows": len(all_interval),
                "sequence_metric_rows": len(sequence),
                "mismatch_penalty_rows": len(penalties),
                "bootstrap_rows": len(bootstrap_rows),
                "unsupported_intervals": int((~all_interval["supported"]).sum()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

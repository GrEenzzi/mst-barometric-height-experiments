#!/usr/bin/env python3
"""Build Phase 12D bound, stress-view, gate, adaptation, and covariance artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_phase12c_factorial_training import (
    eligible_source,
    rate_view,
    source_hash,
)

MODEL_NAMES = {
    "direct_unbounded": "Factorial-DU",
    "direct_bounded": "Factorial-DB-QT",
    "rate_unbounded": "Factorial-RU",
    "rate_bounded": "Factorial-RB-QT",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def build_bounds(
    *, output_root: Path, processed_root: Path, metric_root: Path
) -> pd.DataFrame:
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs/experiments/phase12c_factorial.yaml").read_text()
    )
    split_path = PROJECT_ROOT / str(config["frozen_split"])
    split = yaml.safe_load(split_path.read_text())
    split_hash = sha256_file(split_path)
    qmax = pd.read_csv(output_root / "phase12c/audits/qmax_values.csv")
    manifest = pd.read_csv(
        output_root / "phase12c/metrics/factorial_training_manifest.csv"
    )
    rows: list[dict[str, Any]] = []
    for train_rate in map(str, config["train_rates"]):
        events, _, _ = rate_view(
            output_root, processed_root, train_rate
        )
        for fold_spec in split["folds"]:
            fold = str(fold_spec["fold_id"])
            source = eligible_source(events, list(fold_spec["train_groups"]))
            r_values = np.abs(source["residual_target_m"].to_numpy(float))
            r_max = float(np.quantile(r_values, 0.95, method="linear"))
            r_hash = source_hash(source)
            q_rows = qmax.loc[
                qmax["fold"].eq(fold) & qmax["train_rate"].eq(train_rate)
            ]
            if len(q_rows) != len(config["seeds"]):
                raise RuntimeError(f"incomplete q_max provenance for {fold}/{train_rate}")
            if q_rows["clipped_qmax"].nunique() != 1:
                raise RuntimeError("q_max is unexpectedly seed dependent")
            q_first = q_rows.iloc[0]
            for seed in map(int, config["seeds"]):
                direct = manifest.loc[
                    manifest["condition"].eq("direct_bounded")
                    & manifest["train_rate"].eq(train_rate)
                    & manifest["fold"].eq(fold)
                    & manifest["seed"].astype(int).eq(seed)
                ]
                rate = manifest.loc[
                    manifest["condition"].eq("rate_bounded")
                    & manifest["train_rate"].eq(train_rate)
                    & manifest["fold"].eq(fold)
                    & manifest["seed"].astype(int).eq(seed)
                ]
                q_seed = q_rows.loc[q_rows["seed"].astype(int).eq(seed)]
                if len(direct) != 1 or len(rate) != 1 or len(q_seed) != 1:
                    raise RuntimeError("missing unique bounded checkpoint provenance")
                direct = direct.iloc[0]
                rate = rate.iloc[0]
                q_seed = q_seed.iloc[0]
                if not np.isclose(float(direct["output_bound"]), r_max):
                    raise RuntimeError("reconstructed r_max disagrees with checkpoint")
                if not np.isclose(
                    float(rate["output_bound"]), float(q_seed["clipped_qmax"])
                ):
                    raise RuntimeError("preserved q_max disagrees with checkpoint")
                q_clipping_triggered = not np.isclose(
                    float(q_seed["raw_quantile"]),
                    float(q_seed["clipped_qmax"]),
                )
                rows.append(
                    {
                        "fold": fold,
                        "training_view": train_rate,
                        "seed": seed,
                        "number_of_training_events": len(source),
                        "r_training_event_count": len(source),
                        "q_training_event_count": int(q_seed["sample_count"]),
                        "r_max": r_max,
                        "r_max_unit": "m/event-indexed increment",
                        "q_max": float(q_seed["clipped_qmax"]),
                        "q_max_unit": "m/s",
                        "quantile_method": "linear 95th percentile for both",
                        "secondary_clipping": "r_max:none;q_max:[0.01,0.50] m/s",
                        "q_max_secondary_clipping_triggered": q_clipping_triggered,
                        "source_split_hash": split_hash,
                        "r_source_hash": r_hash,
                        "q_source_hash": str(q_seed["source_hash"]),
                        "q_source_policy": (
                            "matching native fold reused"
                            if train_rate == "causal_0p5hz"
                            else "matching native fold"
                        ),
                        "checkpoint_id": (
                            f"DB:{direct['checkpoint_sha256']};"
                            f"RB:{rate['checkpoint_sha256']}"
                        ),
                        "direct_checkpoint_path": str(direct["checkpoint_path"]),
                        "direct_checkpoint_sha256": str(
                            direct["checkpoint_sha256"]
                        ),
                        "rate_checkpoint_path": str(rate["checkpoint_path"]),
                        "rate_checkpoint_sha256": str(rate["checkpoint_sha256"]),
                        "training_sequences": ";".join(
                            map(str, fold_spec["train_groups"])
                        ),
                    }
                )
    result = pd.DataFrame(rows).sort_values(
        ["fold", "training_view", "seed"]
    )
    if len(result) != 30:
        raise RuntimeError("expected 30 fold/view/seed bound rows")
    result.to_csv(metric_root / "phase12d_bounds.csv", index=False)
    return result


def build_quarter_hz(*, output_root: Path, metric_root: Path) -> pd.DataFrame:
    sequence = pd.read_csv(
        output_root / "phase12c/metrics/factorial_ablation_sequence.csv"
    )
    selected = sequence.loc[
        sequence["test_rate"].eq("causal_0p25hz")
        & sequence["tau_s"].eq(16.0)
        & sequence["model"].isin(MODEL_NAMES)
    ].copy()
    expected_files = 4 * 2 * 5 * 3
    prediction_files = list(
        (output_root / "phase12c/predictions/factorial_events").glob(
            "*__causal_0p25hz__*.parquet"
        )
    )
    if len(prediction_files) != expected_files:
        raise RuntimeError("incomplete 0.25-Hz factorial prediction coverage")
    detail = selected.groupby(
        ["model", "train_rate", "test_rate", "source_seed", "source_fold"],
        as_index=False,
    ).agg(
        sequence_count=("sequence_id", "nunique"),
        macro_sequence_rmse_m=("rmse_m", "mean"),
        macro_sequence_mae_m=("mae_m", "mean"),
    )
    detail["method_display"] = detail["model"].map(MODEL_NAMES)
    if len(detail) != expected_files or not detail["sequence_count"].between(4, 5).all():
        raise RuntimeError("0.25-Hz fold/seed detail is incomplete")
    detail.to_csv(metric_root / "phase12d_0p25hz_fold_seed.csv", index=False)

    sequence_seed_mean = selected.groupby(
        ["model", "train_rate", "test_rate", "sequence_id"], as_index=False
    ).agg(rmse_m=("rmse_m", "mean"), mae_m=("mae_m", "mean"), seed_count=("source_seed", "nunique"))
    per_seed = selected.groupby(
        ["model", "train_rate", "source_seed"], as_index=False
    ).agg(seed_macro_rmse_m=("rmse_m", "mean"))
    rows: list[dict[str, Any]] = []
    for (model, train_rate), group in sequence_seed_mean.groupby(
        ["model", "train_rate"]
    ):
        dispersion = per_seed.loc[
            per_seed["model"].eq(model)
            & per_seed["train_rate"].eq(train_rate),
            "seed_macro_rmse_m",
        ]
        rows.append(
            {
                "model": model,
                "method_display": MODEL_NAMES[str(model)],
                "train_view": train_rate,
                "test_view": "causal_0p25hz",
                "sequence_count": group["sequence_id"].nunique(),
                "seed_count": int(group["seed_count"].min()),
                "macro_sequence_rmse_m": float(group["rmse_m"].mean()),
                "seed_macro_rmse_population_sd_m": float(
                    dispersion.std(ddof=0)
                ),
                "macro_sequence_mae_m": float(group["mae_m"].mean()),
                "sd_ddof": 0,
            }
        )
    summary = pd.DataFrame(rows).sort_values(["model", "train_view"])
    if len(summary) != 8 or not summary["sequence_count"].eq(23).all():
        raise RuntimeError("0.25-Hz macro summary is incomplete")
    summary.to_csv(metric_root / "phase12d_0p25hz_summary.csv", index=False)
    return summary


def build_gate_artifacts(*, output_root: Path, metric_root: Path) -> None:
    thresholds = json.loads(
        (
            output_root
            / "predictions/phase11/phase11_source_gate_thresholds.json"
        ).read_text()
    )
    rows = []
    for seed, values in thresholds.items():
        rows.append({"seed": int(seed), **values})
    pd.DataFrame(rows).sort_values("seed").to_csv(
        metric_root / "phase12d_gate_thresholds.csv", index=False
    )
    results = pd.read_csv(
        output_root / "metrics/phase11_perfloc_zero_shot_multiseed.csv"
    )
    selected = results.loc[
        results["seed"].astype(str).eq("three_seed_ensemble")
        & results["source_fold"].eq("source_fold_ensemble")
        & results["group_kind"].eq("overall")
        & results["sampling_strategy"].eq("native")
        & results["target_rate_hz"].astype(str).eq("native")
    ].copy()
    selected.to_csv(metric_root / "phase12d_gate_results.csv", index=False)


def build_sparse_adaptation(*, output_root: Path, metric_root: Path) -> None:
    # The report-generating Phase 9A artifact is ``phase9a_few_shot.csv``.
    # ``phase9a_few_shot_metrics.csv`` is an older compatibility export whose
    # target-scale rows do not reproduce the frozen macro summary.
    metrics = pd.read_csv(output_root / "metrics/phase9a_few_shot.csv")
    selected = metrics.loc[
        metrics["calibration_scope"].eq("per_device_main")
        & metrics["query_role"].eq("primary")
        & metrics["shot"].isin([1, 3, 5])
        & metrics["method"].isin(["target_scale_only", "fixed_physics"])
    ].copy()
    learned = selected.loc[selected["method"].eq("target_scale_only")].copy()
    fixed = selected.loc[selected["method"].eq("fixed_physics")].copy()
    keys = [
        "shot",
        "draw_id",
        "scenario_id",
        "collection_run_id",
        "device_id",
    ]
    paired = learned.merge(
        fixed[keys + ["mae_m"]].rename(columns={"mae_m": "fixed_mae_m"}),
        on=keys,
        validate="one_to_one",
    )
    paired["relative_mae_change_vs_fixed"] = (
        paired["mae_m"] / paired["fixed_mae_m"] - 1.0
    )
    full_detail = paired[
        keys
        + [
            "method",
            "n_intervals",
            "mae_m",
            "fixed_mae_m",
            "relative_mae_change_vs_fixed",
            "rmse_m",
            "catastrophic_error_rate",
            "negative_transfer_rate",
            "fallback_rate",
            "clipping_rate",
            "gate_mean",
        ]
    ].copy()
    full_detail["relative_mae_change_vs_fixed_percent"] = (
        100.0 * full_detail["relative_mae_change_vs_fixed"]
    )
    full_detail = full_detail.sort_values(
        ["shot", "scenario_id", "collection_run_id", "device_id", "draw_id"]
    )
    if len(full_detail) != 144:
        raise RuntimeError("expected 144 sparse-adaptation device/draw rows")
    full_detail.to_csv(
        metric_root / "phase12d_sparse_adaptation_device_draws_full.csv",
        index=False,
    )
    rows = []
    for keys_value, group in paired.groupby(
        ["shot", "scenario_id", "collection_run_id", "device_id"]
    ):
        shot, scenario, run, device = keys_value
        chronological = group.loc[group["draw_id"].eq("chronological_main")]
        if len(chronological) != 1:
            raise RuntimeError("missing unique chronological support result")
        rows.append(
            {
                "shot": int(shot),
                "scenario_id": scenario,
                "collection_run_id": run,
                "device_id": device,
                "method": "target_scale_only",
                "support_draw_count": group["draw_id"].nunique(),
                "chronological_relative_mae_change_percent": 100.0
                * float(chronological.iloc[0]["relative_mae_change_vs_fixed"]),
                "all_draw_min_relative_mae_change_percent": 100.0
                * float(group["relative_mae_change_vs_fixed"].min()),
                "all_draw_max_relative_mae_change_percent": 100.0
                * float(group["relative_mae_change_vs_fixed"].max()),
                "chronological_query_interval_count": int(
                    chronological.iloc[0]["n_intervals"]
                ),
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        ["shot", "scenario_id", "collection_run_id"]
    )
    if len(summary) != 24 or not summary["support_draw_count"].eq(6).all():
        raise RuntimeError("support-draw/device summary is incomplete")
    summary.to_csv(
        metric_root / "phase12d_sparse_adaptation_device_draws.csv", index=False
    )


def build_covariance(*, output_root: Path, metric_root: Path) -> None:
    fusion = pd.read_csv(
        output_root / "phase12d/metrics/phase12d_fusion_seed_sequence.csv"
    )
    selected = fusion.loc[
        fusion["method"].isin(
            ["full_static", "full_dynamic", "full_shuffled", "full_constant"]
        )
    ]
    summary = selected.groupby(["method", "method_display", "seed"], as_index=False).agg(
        sequence_count=("sequence_id", "nunique"),
        macro_vertical_ate_m=("vertical_ate_m", "mean"),
    )
    summary.to_csv(metric_root / "phase12d_covariance_controls.csv", index=False)
    definition = {
        "variance_head": "Linear(D,32)-SiLU-Linear(32,1)",
        "parameterization": "variance_m2 = softplus(clip(raw,-12,8)) + 0.01^2",
        "not_precision": True,
        "loss": "sequence-normalized Gaussian NLL over event, event-count horizon, time-duration horizon, and direct-horizon terms",
        "validation_calibration": "alpha=mean(error^2/raw_variance), clipped to [0.05,20]",
        "fusion_factor_variance": "one calibrated variance per adjacent barometric increment factor",
        "fusion_safety_clip_m2": [0.0025, 4.0],
        "anomaly_floor_m2": 0.25,
        "shuffled_control": "within-sequence permutation of calibrated event variances; learned means unchanged",
        "constant_control": "fold-validation mean of calibrated dynamic event variance",
    }
    (metric_root / "phase12d_covariance_definition.json").write_text(
        json.dumps(definition, indent=2)
    )


def main() -> int:
    values = machine_paths()
    output_root = Path(values["output_root"])
    processed_root = Path(values["processed_root"])
    metric_root = output_root / "phase12d/metrics"
    metric_root.mkdir(parents=True, exist_ok=True)
    bounds = build_bounds(
        output_root=output_root,
        processed_root=processed_root,
        metric_root=metric_root,
    )
    quarter = build_quarter_hz(output_root=output_root, metric_root=metric_root)
    build_gate_artifacts(output_root=output_root, metric_root=metric_root)
    build_sparse_adaptation(output_root=output_root, metric_root=metric_root)
    build_covariance(output_root=output_root, metric_root=metric_root)
    print(
        json.dumps(
            {
                "bound_rows": len(bounds),
                "quarter_hz_summary_rows": len(quarter),
                "output_root": str(metric_root),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate Phase 6.5 IMU and causal-event contribution diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.evaluation.model_metrics import residual_autocorrelation_rows
from evaluate_advio_residual import evaluate_one

SEED = 260730
EXISTING_MODELS = ("barometer_mlp", "independent_event", "full")
NEW_MODELS = (
    "full_zero_imu",
    "full_shuffle_within",
    "full_shuffle_across",
    "imu_only",
    "barometer_gru",
    "full_no_elapsed",
    "full_no_rolling",
)
IMU_ABLATION_MODELS = (
    "barometer_mlp",
    "independent_event",
    "full",
    "full_zero_imu",
    "full_shuffle_within",
    "full_shuffle_across",
    "imu_only",
)
STRUCTURE_MODELS = (
    "barometer_mlp",
    "barometer_gru",
    "independent_event",
    "full",
    "full_no_elapsed",
    "full_no_rolling",
    "full_without_imu",
)
SEQUENCE_MODELS = (
    "fixed_physics",
    "barometer_mlp",
    "independent_event",
    "full",
    "full_zero_imu",
    "full_shuffle_within",
    "full_shuffle_across",
    "imu_only",
    "barometer_gru",
    "full_no_elapsed",
    "full_no_rolling",
)


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _prediction_path(output_root: Path, model: str, fold: str) -> Path:
    namespace = "phase6" if model in EXISTING_MODELS else "phase6_5"
    return output_root / "predictions" / namespace / (
        f"screening__{model}__{fold}__seed_{SEED}.csv"
    )


def _load_predictions(output_root: Path, folds: list[dict[str, Any]]) -> pd.DataFrame:
    frames = []
    for fold in folds:
        fold_id = str(fold["fold_id"])
        for model in (*EXISTING_MODELS, *NEW_MODELS):
            path = _prediction_path(output_root, model, fold_id)
            if not path.is_file():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path)
            frame["model"] = model
            frame["experiment"] = f"{model}__{fold_id}__seed_{SEED}"
            frames.append(frame)
        fixed = frames[-len(NEW_MODELS) - len(EXISTING_MODELS)].copy()
        fixed["model"] = "fixed_physics"
        fixed["experiment"] = f"fixed_physics__{fold_id}__seed_{SEED}"
        fixed["predicted_residual"] = 0.0
        fixed["final_predicted_delta_height"] = fixed["physical_delta_height"]
        frames.append(fixed)
    return pd.concat(frames, ignore_index=True)


def _metric_frame(
    predictions: pd.DataFrame,
    event_horizons: pd.DataFrame,
    time_horizons: pd.DataFrame,
    models: tuple[str, ...],
    family: str,
) -> pd.DataFrame:
    rows = []
    for (fold, model), frame in predictions.loc[
        predictions["model"].isin(models)
    ].groupby(["fold", "model"]):
        evaluated, _, _ = evaluate_one(frame, event_horizons, time_horizons)
        for row in evaluated:
            row.update(
                {
                    "fold": fold,
                    "seed": SEED,
                    "model": model,
                    "ablation_family": family,
                    "seed_count": 1,
                    "final_paper_result": False,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _sequence_context(processed_root: Path, sequence: str) -> dict[str, Any]:
    root = processed_root / "advio" / sequence
    imu = pd.read_parquet(root / "imu.parquet")
    reference = pd.read_parquet(root / "dense_reference.parquet")
    candidates = pd.read_parquet(root / "events.parquet")
    acc = imu.loc[imu["acc_valid"], ["acc_x_mps2", "acc_y_mps2", "acc_z_mps2"]]
    gyro = imu.loc[imu["gyro_valid"], ["gyro_x_rps", "gyro_y_rps", "gyro_z_rps"]]
    acc_magnitude = np.linalg.norm(acc.to_numpy(float), axis=1)
    gyro_magnitude = np.linalg.norm(gyro.to_numpy(float), axis=1)
    z = reference.loc[reference["position_valid"], "z_m"].to_numpy(float)
    result: dict[str, Any] = {
        "sequence_duration_s": float(reference["timestamp_s"].max()),
        "reference_vertical_range_m": float(np.ptp(z)),
        "acc_magnitude_mean_mps2": float(np.mean(acc_magnitude)),
        "acc_magnitude_std_mps2": float(np.std(acc_magnitude)),
        "acc_magnitude_p90_mps2": float(np.percentile(acc_magnitude, 90)),
        "gyro_magnitude_mean_rps": float(np.mean(gyro_magnitude)),
        "gyro_magnitude_std_rps": float(np.std(gyro_magnitude)),
        "gyro_magnitude_p90_rps": float(np.percentile(gyro_magnitude, 90)),
        "candidate_interval_count": int(len(candidates)),
    }
    for label in ("stairs", "elevator", "escalator"):
        selected = candidates.loc[candidates["candidate_label"] == label]
        result[f"candidate_{label}_count"] = int(len(selected))
        result[f"candidate_{label}_duration_s"] = float(
            (selected["end_time_s"] - selected["start_time_s"]).sum()
        )
    return result


def _sequence_analysis(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    processed_root: Path,
) -> pd.DataFrame:
    rows = metrics.loc[
        (metrics["aggregation"] == "sequence")
        & metrics["model"].isin(SEQUENCE_MODELS)
    ].copy()
    event_predictions = predictions.loc[predictions["model"].isin(SEQUENCE_MODELS)]
    event_stats = []
    for (fold, model, sequence), frame in event_predictions.groupby(
        ["fold", "model", "sequence_id"]
    ):
        frame = frame.sort_values("event_index")
        error = (
            frame["final_predicted_delta_height"].to_numpy(float)
            - frame["reference_delta_height"].to_numpy(float)
        )
        lag1 = (
            float(np.corrcoef(error[:-1], error[1:])[0, 1])
            if len(error) > 3 and np.std(error[:-1]) and np.std(error[1:])
            else float("nan")
        )
        event_stats.append(
            {
                "fold": fold,
                "model": model,
                "sequence_id": sequence,
                "corrected_lag1_autocorrelation": lag1,
                "terminal_signed_error_m": float(error.sum()),
                "terminal_absolute_error_m": float(abs(error.sum())),
                "event_delta_t_mean_s": float(frame["delta_t_s"].mean()),
                "event_delta_t_p95_s": float(frame["delta_t_s"].quantile(0.95)),
                "physical_height_magnitude_mean_m": float(
                    frame["physical_delta_height"].abs().mean()
                ),
            }
        )
    rows = rows.merge(
        pd.DataFrame(event_stats),
        on=["fold", "model", "sequence_id"],
        how="left",
    )
    contexts = []
    for sequence in sorted(rows["sequence_id"].unique()):
        contexts.append(
            {"sequence_id": sequence, **_sequence_context(processed_root, sequence)}
        )
    rows = rows.merge(pd.DataFrame(contexts), on="sequence_id", how="left")
    return rows


def _fold_macro(metrics: pd.DataFrame) -> pd.DataFrame:
    macro = metrics.loc[metrics["aggregation"] == "macro_sequence"]
    multi = macro.loc[macro["metric_family"] != "event"]
    result = multi.groupby(["fold", "model"], as_index=False).agg(
        multi_horizon_rmse_m=("rmse_m", "mean"),
        multi_horizon_mae_m=("mae_m", "mean"),
    )
    event = macro.loc[macro["metric_family"] == "event", [
        "fold",
        "model",
        "rmse_m",
        "mean_absolute_accumulated_drift_m",
        "terminal_net_height_error_m",
    ]].rename(columns={"rmse_m": "event_rmse_m"})
    return result.merge(event, on=["fold", "model"], how="left")


def _decision(metrics: pd.DataFrame) -> dict[str, Any]:
    fold = _fold_macro(metrics).pivot(index="fold", columns="model")
    multi = fold["multi_horizon_rmse_m"]
    drift = fold["mean_absolute_accumulated_drift_m"]
    real_better_zero = int((multi["full"] < multi["full_zero_imu"]).sum())
    real_better_within = int((multi["full"] < multi["full_shuffle_within"]).sum())
    real_better_across = int((multi["full"] < multi["full_shuffle_across"]).sum())
    real_better_zero_drift = int((drift["full"] < drift["full_zero_imu"]).sum())
    full_better_independent = int((multi["full"] < multi["independent_event"]).sum())
    full_better_independent_drift = int(
        (drift["full"] < drift["independent_event"]).sum()
    )
    macro = metrics.loc[metrics["aggregation"] == "macro_sequence"]
    long_counts = {}
    for family, horizon, label in (
        ("event_count_horizon", 8.0, "h8"),
        ("time_duration_horizon", 16.0, "tau16"),
    ):
        selected = macro.loc[
            (macro["metric_family"] == family) & (macro["horizon"] == horizon)
        ].pivot(index="fold", columns="model", values="rmse_m")
        long_counts[label] = int(
            (selected["full"] < selected["independent_event"]).sum()
        )
    imu_supported = bool(
        real_better_zero >= 3
        and real_better_within >= 3
        and real_better_across >= 3
        and real_better_zero_drift >= 3
    )
    gru_supported = bool(
        full_better_independent >= 3
        and max(
            full_better_independent_drift,
            long_counts["h8"],
            long_counts["tau16"],
        )
        >= 3
    )
    return {
        "real_imu_better_zero_multihorizon_folds": real_better_zero,
        "real_imu_better_within_shuffle_multihorizon_folds": real_better_within,
        "real_imu_better_across_shuffle_multihorizon_folds": real_better_across,
        "real_imu_better_zero_terminal_drift_folds": real_better_zero_drift,
        "imu_supported": imu_supported,
        "full_gru_better_independent_multihorizon_folds": full_better_independent,
        "full_gru_better_independent_drift_folds": full_better_independent_drift,
        "full_gru_better_independent_h8_folds": long_counts["h8"],
        "full_gru_better_independent_tau16_folds": long_counts["tau16"],
        "gru_supported": gru_supported,
        "phase7_primary_mean_backbone": (
            "full_tcn_gru" if imu_supported and gru_supported else "barometer_mlp"
        ),
        "phase7_compare_multiple_backbones": True,
        "seed_count": 1,
        "final_paper_result": False,
    }


def _gain_correlations(sequence: pd.DataFrame) -> pd.DataFrame:
    event = sequence.loc[
        (sequence["metric_family"] == "event")
        & sequence["model"].isin(["barometer_mlp", "full"])
    ]
    pivot = event.pivot(
        index=["fold", "sequence_id"], columns="model", values="rmse_m"
    ).reset_index()
    context_columns = [
        "sequence_duration_s",
        "reference_vertical_range_m",
        "acc_magnitude_mean_mps2",
        "acc_magnitude_std_mps2",
        "gyro_magnitude_mean_rps",
        "gyro_magnitude_std_rps",
        "event_delta_t_mean_s",
        "physical_height_magnitude_mean_m",
        "candidate_stairs_count",
        "candidate_elevator_count",
        "candidate_escalator_count",
    ]
    context = event.drop_duplicates(["fold", "sequence_id"])[
        ["fold", "sequence_id", *context_columns]
    ]
    data = pivot.merge(context, on=["fold", "sequence_id"])
    data["full_gain_over_barometer_rmse_m"] = (
        data["barometer_mlp"] - data["full"]
    )
    rows = []
    for column in context_columns:
        rows.append(
            {
                "variable": column,
                "pearson_correlation": data[
                    [column, "full_gain_over_barometer_rmse_m"]
                ].corr(method="pearson").iloc[0, 1],
                "spearman_correlation": data[
                    [column, "full_gain_over_barometer_rmse_m"]
                ].corr(method="spearman").iloc[0, 1],
                "sequence_count": len(data),
            }
        )
    return pd.DataFrame(rows), data


def _hyperparameter_validation(output_root: Path) -> pd.DataFrame:
    baseline_path = (
        output_root
        / "checkpoints/phase6/screening/full/advio_outer_0/seed_260730/run_summary.json"
    )
    baseline = json.loads(baseline_path.read_text())
    rows = [
        {
            "config": "baseline",
            "best_validation_composite": baseline["best_validation_composite"],
            "epochs": baseline["epochs_completed"],
            "parameters": baseline["parameter_count"],
            "historical_test_prediction_exists": True,
            "test_used_for_config_selection": False,
        }
    ]
    for name in ("compact", "wide", "dropout15"):
        path = (
            output_root
            / "checkpoints/phase6_5"
            / f"validation_{name}/full/advio_outer_0/seed_260730/run_summary.json"
        )
        summary = json.loads(path.read_text())
        if summary.get("test_split_loaded") is not False:
            raise ValueError(f"validation diagnostic loaded test split: {name}")
        rows.append(
            {
                "config": name,
                "best_validation_composite": summary[
                    "best_validation_composite"
                ],
                "epochs": summary["epochs_completed"],
                "parameters": summary["parameter_count"],
                "historical_test_prediction_exists": False,
                "test_used_for_config_selection": False,
            }
        )
    frame = pd.DataFrame(rows)
    baseline_score = float(
        frame.loc[frame["config"] == "baseline", "best_validation_composite"].iloc[0]
    )
    frame["improvement_vs_baseline_percent"] = 100.0 * (
        baseline_score - frame["best_validation_composite"]
    ) / baseline_score
    frame["selection_threshold_percent"] = 5.0
    frame["selected_for_five_fold"] = (
        frame["improvement_vs_baseline_percent"] >= 5.0
    )
    return frame


def _figures(
    metrics: pd.DataFrame,
    sequence: pd.DataFrame,
    gain: pd.DataFrame,
    figure_root: Path,
) -> None:
    figure_root.mkdir(parents=True, exist_ok=True)
    macro = _fold_macro(metrics)
    selected = macro.loc[macro["model"].isin(IMU_ABLATION_MODELS)]
    means = selected.groupby("model")["multi_horizon_rmse_m"].mean().sort_values()
    fig, axis = plt.subplots(figsize=(10, 4))
    axis.bar(means.index, means.values)
    axis.tick_params(axis="x", rotation=40)
    axis.set(ylabel="Macro multi-horizon RMSE (m)")
    fig.tight_layout()
    fig.savefig(figure_root / "imu_ablation_multihorizon_rmse.png", dpi=160)
    plt.close(fig)

    comparison = macro.loc[
        macro["model"].isin(
            ["full", "full_zero_imu", "full_shuffle_within", "full_shuffle_across"]
        )
    ].pivot(index="fold", columns="model", values="multi_horizon_rmse_m")
    comparison.plot(kind="bar", figsize=(10, 5))
    plt.ylabel("Macro multi-horizon RMSE (m)")
    plt.tight_layout()
    plt.savefig(figure_root / "real_zero_shuffled_by_fold.png", dpi=160)
    plt.close()

    for column, filename, label in (
        ("reference_vertical_range_m", "gain_vs_vertical_range.png", "Vertical range (m)"),
        ("sequence_duration_s", "gain_vs_duration.png", "Sequence duration (s)"),
        ("acc_magnitude_std_mps2", "gain_vs_acceleration.png", "Acceleration magnitude std (m/s^2)"),
    ):
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.scatter(gain[column], gain["full_gain_over_barometer_rmse_m"])
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set(xlabel=label, ylabel="Full gain over barometer RMSE (m)")
        fig.tight_layout()
        fig.savefig(figure_root / filename, dpi=160)
        plt.close(fig)

    event = sequence.loc[
        (sequence["metric_family"] == "event")
        & sequence["model"].isin(["fixed_physics", "barometer_mlp", "full"])
    ]
    drift = event.pivot(
        index="sequence_id", columns="model", values="terminal_absolute_error_m"
    )
    drift.plot(kind="bar", figsize=(12, 5))
    plt.ylabel("Terminal absolute error (m)")
    plt.tight_layout()
    plt.savefig(figure_root / "terminal_error_by_sequence.png", dpi=160)
    plt.close()


def main() -> int:
    paths = _paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    metric_root = output_root / "metrics"
    figure_root = output_root / "figures/phase6_5"
    metric_root.mkdir(parents=True, exist_ok=True)
    split = yaml.safe_load((PROJECT_ROOT / "splits/advio_grouped_cv.yaml").read_text())
    folds = list(split["folds"])
    index_root = processed_root / "indexes"
    event_horizons = pd.read_parquet(index_root / "advio_event_horizons.parquet")
    time_horizons = pd.read_parquet(index_root / "advio_time_horizons.parquet")
    predictions = _load_predictions(output_root, folds)
    # A structurally removed IMU branch is exactly the barometer+GRU architecture.
    alias = predictions.loc[predictions["model"] == "barometer_gru"].copy()
    alias["model"] = "full_without_imu"
    alias["experiment"] = alias["experiment"].str.replace(
        "barometer_gru", "full_without_imu", regex=False
    )
    predictions = pd.concat([predictions, alias], ignore_index=True)

    imu_metrics = _metric_frame(
        predictions,
        event_horizons,
        time_horizons,
        IMU_ABLATION_MODELS,
        "imu_causal_utility",
    )
    structure_metrics = _metric_frame(
        predictions,
        event_horizons,
        time_horizons,
        STRUCTURE_MODELS,
        "structure",
    )
    fixed_metrics = _metric_frame(
        predictions,
        event_horizons,
        time_horizons,
        ("fixed_physics",),
        "reference",
    )
    all_metrics = pd.concat(
        [fixed_metrics, imu_metrics, structure_metrics], ignore_index=True
    ).drop_duplicates(["fold", "model", "metric_family", "aggregation", "sequence_id", "horizon"])
    sequence = _sequence_analysis(predictions, all_metrics, processed_root)
    correlations, gain = _gain_correlations(sequence)
    decision = _decision(all_metrics)
    imu_metrics.to_csv(metric_root / "phase6_5_imu_ablation.csv", index=False)
    structure_metrics.to_csv(
        metric_root / "phase6_5_structure_ablation.csv", index=False
    )
    sequence.to_csv(metric_root / "phase6_5_sequence_analysis.csv", index=False)
    correlations.to_csv(
        metric_root / "phase6_5_gain_correlations.csv", index=False
    )
    _hyperparameter_validation(output_root).to_csv(
        metric_root / "phase6_5_hyperparameter_validation.csv", index=False
    )
    (metric_root / "phase6_5_decision.json").write_text(
        json.dumps(decision, indent=2)
    )
    autocorrelation = []
    for experiment, frame in predictions.loc[
        predictions["model"].isin(SEQUENCE_MODELS)
    ].groupby("experiment"):
        autocorrelation.extend(
            residual_autocorrelation_rows(frame, experiment=str(experiment))
        )
    pd.DataFrame(autocorrelation).to_csv(
        metric_root / "phase6_5_residual_autocorrelation.csv", index=False
    )
    _figures(all_metrics, sequence, gain, figure_root)
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

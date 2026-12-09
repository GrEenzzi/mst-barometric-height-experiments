#!/usr/bin/env python3
"""Evaluate frozen-fold Phase 6 learned models and train-only baselines."""

from __future__ import annotations

import argparse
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

from barofusion.evaluation.model_metrics import (
    event_metric_rows,
    horizon_metric_rows,
    horizon_predictions,
    residual_autocorrelation_rows,
)
from barofusion.physics.calibration import fit_scale_only, fit_scale_plus_drift


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="screening")
    parser.add_argument("--seed", type=int, default=260730)
    return parser.parse_args()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def prediction_frame(
    test: pd.DataFrame,
    prediction: np.ndarray,
    *,
    fold_id: str,
    seed: int,
    experiment: str,
) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "fold": fold_id,
            "seed": seed,
            "experiment": experiment,
            "sequence_id": test["sequence_id"].astype(str),
            "event_index": test["baro_event_index"].astype(int),
            "timestamp_s": test["timestamp_s"].astype(float),
            "physical_delta_height": test["physical_delta_height_m"].astype(float),
            "reference_delta_height": test["reference_delta_height_m"].astype(float),
            "target_residual": test["residual_target_m"].astype(float),
            "predicted_residual": prediction
            - test["physical_delta_height_m"].to_numpy(float),
            "final_predicted_delta_height": prediction,
            "delta_t_s": test["delta_t_s"].astype(float),
            "pressure_anomaly_flag": test["pressure_anomaly_flag"].astype(bool),
            "quality_flags": test["source_quality_flags"].astype(str),
        }
    )
    return result.reset_index(drop=True)


def evaluate_one(
    predictions: pd.DataFrame,
    event_horizons: pd.DataFrame,
    time_horizons: pd.DataFrame,
) -> tuple[list[dict[str, object]], pd.DataFrame, pd.DataFrame]:
    experiment = str(predictions["experiment"].iloc[0])
    sequences = set(predictions["sequence_id"].astype(str))
    event_h = event_horizons.loc[event_horizons["sequence_id"].isin(sequences)]
    time_h = time_horizons.loc[time_horizons["sequence_id"].isin(sequences)]
    event_predictions = horizon_predictions(
        predictions,
        event_h,
        horizon_column="event_count",
        horizon_family="event_count_horizon",
    )
    time_predictions = horizon_predictions(
        predictions,
        time_h,
        horizon_column="requested_duration_s",
        horizon_family="time_duration_horizon",
    )
    rows = event_metric_rows(predictions, experiment=experiment)
    rows.extend(
        horizon_metric_rows(
            pd.concat([event_predictions, time_predictions], ignore_index=True),
            experiment=experiment,
        )
    )
    return rows, event_predictions, time_predictions


def attach_improvements(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["fold", "metric_family", "aggregation", "sequence_id", "horizon"]
    reference = metrics.loc[metrics["model"] == "fixed_physics", keys + ["rmse_m"]]
    reference = reference.rename(columns={"rmse_m": "fixed_rmse_m"})
    calibrated = metrics.loc[
        metrics["model"] == "scale_plus_drift", keys + ["rmse_m"]
    ].rename(columns={"rmse_m": "calibrated_rmse_m"})
    result = metrics.merge(reference, on=keys, how="left").merge(
        calibrated, on=keys, how="left"
    )
    result["rmse_improvement_vs_fixed_percent"] = 100.0 * (
        result["fixed_rmse_m"] - result["rmse_m"]
    ) / result["fixed_rmse_m"].replace(0, np.nan)
    result["rmse_improvement_vs_calibrated_percent"] = 100.0 * (
        result["calibrated_rmse_m"] - result["rmse_m"]
    ) / result["calibrated_rmse_m"].replace(0, np.nan)
    return result


def make_figures(
    full_predictions: pd.DataFrame,
    autocorrelation: pd.DataFrame,
    figure_root: Path,
) -> None:
    figure_root.mkdir(parents=True, exist_ok=True)
    corrected = (
        full_predictions["final_predicted_delta_height"]
        - full_predictions["reference_delta_height"]
    )
    plots = [
        ("timestamp_s", "residual_vs_elapsed_time.png", "Elapsed time (s)"),
        (
            "physical_delta_height",
            "residual_vs_physical_height.png",
            "Fixed physical increment (m)",
        ),
        ("delta_t_s", "residual_vs_delta_t.png", "Native delta_t (s)"),
    ]
    for column, name, xlabel in plots:
        fig, axis = plt.subplots(figsize=(7, 4))
        axis.scatter(full_predictions[column], corrected, s=6, alpha=0.35)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set(xlabel=xlabel, ylabel="Corrected event error (m)")
        fig.tight_layout()
        fig.savefig(figure_root / name, dpi=160)
        plt.close(fig)
    by_sequence = full_predictions.assign(corrected=corrected).groupby(
        "sequence_id"
    )["corrected"].agg(["mean", "std"])
    fig, axis = plt.subplots(figsize=(9, 4))
    axis.bar(by_sequence.index, by_sequence["mean"], yerr=by_sequence["std"])
    axis.tick_params(axis="x", rotation=75)
    axis.set(ylabel="Corrected residual mean ± std (m)")
    fig.tight_layout()
    fig.savefig(figure_root / "residual_by_sequence.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    for sequence, frame in full_predictions.groupby("sequence_id"):
        frame = frame.sort_values("event_index")
        drift = np.cumsum(
            frame["final_predicted_delta_height"].to_numpy(float)
            - frame["reference_delta_height"].to_numpy(float)
        )
        axis.plot(frame["timestamp_s"], drift, alpha=0.7, label=sequence)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set(xlabel="Elapsed time (s)", ylabel="Cumulative corrected error (m)")
    fig.tight_layout()
    fig.savefig(figure_root / "cumulative_drift_curves.png", dpi=160)
    plt.close(fig)

    mean_corr = autocorrelation.groupby(["residual_type", "lag"])[
        "correlation"
    ].mean().unstack(0)
    fig, axis = plt.subplots(figsize=(7, 4))
    for column in mean_corr:
        axis.plot(mean_corr.index, mean_corr[column], marker="o", label=column)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set(xlabel="Lag", ylabel="Mean within-sequence correlation")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_root / "residual_autocorrelation.png", dpi=160)
    plt.close(fig)


def screening_decision(metrics: pd.DataFrame) -> dict[str, Any]:
    macro = metrics.loc[metrics["aggregation"] == "macro_sequence"]
    horizons = macro.loc[
        macro["metric_family"].isin(
            ["event_count_horizon", "time_duration_horizon"]
        )
    ]
    pivot = horizons.groupby(["fold", "model"])["rmse_m"].mean().unstack()
    full_better_fixed = pivot["full"] < pivot["fixed_physics"]
    full_better_baro = pivot["full"] < pivot["barometer_mlp"]
    full_better_independent = pivot["full"] < pivot["independent_event"]
    event_macro = macro.loc[
        (macro["metric_family"] == "event")
        & macro["model"].isin(["fixed_physics", "full"])
    ].pivot(index="fold", columns="model", values="mean_absolute_accumulated_drift_m")
    drift_better = event_macro["full"] < event_macro["fixed_physics"]
    repeat = bool(
        full_better_fixed.sum() >= 3
        and drift_better.sum() >= 3
        and full_better_baro.sum() >= 3
        and full_better_independent.sum() >= 3
    )
    return {
        "folds_full_better_fixed_multihorizon": int(full_better_fixed.sum()),
        "folds_full_better_fixed_accumulated_drift": int(drift_better.sum()),
        "folds_full_better_barometer_mlp_multihorizon": int(full_better_baro.sum()),
        "folds_full_better_independent_event_multihorizon": int(
            full_better_independent.sum()
        ),
        "conditional_three_seed_repeat_recommended": repeat,
        "rule": "all four majority-of-five conditions must hold",
    }


def main() -> int:
    args = parse_args()
    paths = machine_paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    index_root = processed_root / "indexes"
    events = pd.read_parquet(index_root / "baro_events.parquet")
    events = events.loc[
        (events["dataset_id"] == "ADVIO")
        & events["event_training_valid"]
        & events["target_available"]
    ].copy()
    event_horizons = pd.read_parquet(index_root / "advio_event_horizons.parquet")
    time_horizons = pd.read_parquet(index_root / "advio_time_horizons.parquet")
    split = yaml.safe_load((PROJECT_ROOT / "splits/advio_grouped_cv.yaml").read_text())
    prediction_root = output_root / "predictions/phase6"
    metric_root = output_root / "metrics"
    figure_root = output_root / "figures/phase6"
    metric_root.mkdir(parents=True, exist_ok=True)
    all_predictions = []
    metric_rows = []
    autocorrelation_rows = []
    calibration_rows = []
    for fold in split["folds"]:
        fold_id = fold["fold_id"]
        train = events.loc[events["sequence_id"].isin(fold["train_groups"])]
        test = events.loc[events["sequence_id"].isin(fold["test_groups"])].copy()
        calibrations = {
            "scale_only": fit_scale_only(
                train["physical_delta_height_m"],
                train["reference_delta_height_m"],
                train_groups=fold["train_groups"],
            ),
            "scale_plus_drift": fit_scale_plus_drift(
                train["physical_delta_height_m"],
                train["reference_delta_height_m"],
                train["delta_t_s"],
                train_groups=fold["train_groups"],
            ),
        }
        baseline_predictions = {
            "fixed_physics": test["physical_delta_height_m"].to_numpy(float),
            "scale_only": calibrations["scale_only"].predict(
                test["physical_delta_height_m"].to_numpy(float),
                test["delta_t_s"].to_numpy(float),
            ),
            "scale_plus_drift": calibrations["scale_plus_drift"].predict(
                test["physical_delta_height_m"].to_numpy(float),
                test["delta_t_s"].to_numpy(float),
            ),
        }
        for name, calibration in calibrations.items():
            calibration_rows.append(
                {"fold": fold_id, "model": name, **calibration.to_dict()}
            )
        for model_name, prediction in baseline_predictions.items():
            experiment = f"{model_name}__{fold_id}__seed_{args.seed}"
            frame = prediction_frame(
                test,
                prediction,
                fold_id=fold_id,
                seed=args.seed,
                experiment=experiment,
            )
            all_predictions.append(frame)
        for variant in (
            "barometer_mlp",
            "independent_event",
            "full",
            "full_no_multihorizon",
        ):
            path = prediction_root / (
                f"{args.stage}__{variant}__{fold_id}__seed_{args.seed}.csv"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            all_predictions.append(pd.read_csv(path))

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(
        prediction_root / f"{args.stage}__all_models_seed_{args.seed}.csv",
        index=False,
    )
    for experiment, frame in predictions.groupby("experiment"):
        rows, _, _ = evaluate_one(frame, event_horizons, time_horizons)
        fold_id = str(frame["fold"].iloc[0])
        model_name = str(experiment).split("__", 1)[0]
        for row in rows:
            row.update(
                {
                    "fold": fold_id,
                    "seed": args.seed,
                    "model": model_name,
                    "seed_count": 1,
                    "final_paper_result": False,
                }
            )
        metric_rows.extend(rows)
        autocorrelation_rows.extend(
            residual_autocorrelation_rows(frame, experiment=str(experiment))
        )
    metrics = attach_improvements(pd.DataFrame(metric_rows))
    metrics.to_csv(metric_root / "phase6_advio_cv.csv", index=False)
    autocorrelation = pd.DataFrame(autocorrelation_rows)
    autocorrelation.to_csv(
        metric_root / "phase6_residual_autocorrelation.csv", index=False
    )
    pd.DataFrame(calibration_rows).to_csv(
        metric_root / "phase6_train_only_calibrations.csv", index=False
    )
    full_predictions = predictions.loc[predictions["experiment"].str.startswith("full__")]
    full_autocorrelation = autocorrelation.loc[
        autocorrelation["experiment"].str.startswith("full__")
    ]
    make_figures(full_predictions, full_autocorrelation, figure_root)
    decision = screening_decision(metrics)
    (metric_root / "phase6_screening_decision.json").write_text(
        json.dumps(decision, indent=2)
    )
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


#!/usr/bin/env python3
"""Fit validation-only variance scales and evaluate Phase 7 predictions."""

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
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.calibration.variance_calibration import (
    VarianceCalibration,
    fit_horizon_scales,
    fit_variance_scale,
)
from barofusion.evaluation.uncertainty_metrics import (
    risk_coverage_curve,
    sparsification_error,
    uncertainty_metric_row,
)
from barofusion.physics.calibration import fit_scale_plus_drift


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="screening")
    parser.add_argument("--strategy", default="frozen_mean")
    parser.add_argument("--seeds", default="260730")
    parser.add_argument("--include-backbones", default="barometer_mlp,independent_event,full,full_zero_imu")
    return parser.parse_args()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prediction_path(
    root: Path,
    *,
    stage: str,
    backbone: str,
    variance_type: str,
    strategy: str,
    fold: str,
    seed: int,
    role: str,
    kind: str,
) -> Path:
    experiment = f"{backbone}__{variance_type}__{strategy}__{fold}__seed_{seed}"
    return root / f"{stage}__{experiment}__{role}_{kind}.csv"


def _metric_rows(
    frame: pd.DataFrame,
    *,
    prediction_column: str,
    target_column: str,
    variance_column: str,
    threshold_m: float,
    common: dict[str, object],
    aggregation_prefix: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    per_sequence = []
    for sequence, group in frame.groupby("sequence_id"):
        error = group[prediction_column].to_numpy(float) - group[target_column].to_numpy(float)
        variance = group[variance_column].to_numpy(float)
        metrics = uncertainty_metric_row(error, variance, high_error_threshold_m=threshold_m)
        metrics["sparsification_error"] = sparsification_error(error, variance)
        metrics["terminal_drift_m"] = float(np.sum(error)) if aggregation_prefix == "event" else np.nan
        metrics["absolute_terminal_drift_m"] = abs(metrics["terminal_drift_m"]) if aggregation_prefix == "event" else np.nan
        row = {**common, "aggregation": f"{aggregation_prefix}_sequence", "sequence_id": str(sequence), **metrics}
        rows.append(row)
        per_sequence.append(metrics)
    micro_error = frame[prediction_column].to_numpy(float) - frame[target_column].to_numpy(float)
    micro_variance = frame[variance_column].to_numpy(float)
    micro = uncertainty_metric_row(micro_error, micro_variance, high_error_threshold_m=threshold_m)
    micro["sparsification_error"] = sparsification_error(micro_error, micro_variance)
    micro["terminal_drift_m"] = float(np.mean([abs(float(item["terminal_drift_m"])) for item in per_sequence])) if aggregation_prefix == "event" else np.nan
    micro["absolute_terminal_drift_m"] = micro["terminal_drift_m"]
    rows.append({**common, "aggregation": f"{aggregation_prefix}_micro", "sequence_id": "ALL", **micro})
    numeric = [key for key, value in per_sequence[0].items() if isinstance(value, (int, float, np.integer, np.floating))] if per_sequence else []
    macro = {}
    for key in numeric:
        values = np.asarray([float(item[key]) for item in per_sequence], dtype=float)
        macro[key] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
    macro["sample_count"] = int(len(per_sequence))
    if aggregation_prefix == "event":
        macro["terminal_drift_m"] = float(
            np.mean([float(item["terminal_drift_m"]) for item in per_sequence])
        )
        macro["absolute_terminal_drift_m"] = float(
            np.mean([float(item["absolute_terminal_drift_m"]) for item in per_sequence])
        )
    rows.append({**common, "aggregation": f"{aggregation_prefix}_macro_sequence", "sequence_id": "ALL", **macro})
    return rows


def _quality_rows(
    frame: pd.DataFrame,
    *,
    variance_column: str,
    threshold_m: float,
    common: dict[str, object],
) -> list[dict[str, object]]:
    delta_cut = float(frame["delta_t_s"].quantile(0.90))
    motion_cut = float(frame["imu_acc_magnitude_mean"].quantile(0.90))
    physical_cut = float(frame["physical_delta_height_m"].abs().quantile(0.90))
    subsets = {
        "normal": ~frame["pressure_anomaly_flag"].astype(bool),
        "pressure_anomaly": frame["pressure_anomaly_flag"].astype(bool),
        "large_delta_t": frame["delta_t_s"] >= delta_cut,
        "low_pressure_quality": frame["quality_flags"].astype(str) != "ok",
        "large_physical_height": frame["physical_delta_height_m"].abs() >= physical_cut,
        "high_imu_motion": frame["imu_acc_magnitude_mean"] >= motion_cut,
        "advio_23": frame["sequence_id"].astype(str).str.contains("23"),
    }
    rows = []
    for name, mask in subsets.items():
        selected = frame.loc[mask]
        if len(selected) < 2:
            continue
        error = selected["predicted_residual_mean_m"].to_numpy(float) - selected["target_residual_m"].to_numpy(float)
        variance = selected[variance_column].to_numpy(float)
        metrics = uncertainty_metric_row(error, variance, high_error_threshold_m=threshold_m)
        metrics["mean_predicted_variance_m2"] = float(np.mean(variance))
        rows.append({**common, "aggregation": "quality_subset", "sequence_id": "ALL", "quality_subset": name, **metrics})
    return rows


def _calibrate_experiment(
    validation_events: pd.DataFrame,
    test_events: pd.DataFrame,
    validation_horizons: pd.DataFrame,
    test_horizons: pd.DataFrame,
    *,
    split_hash: str,
    commit: str,
    validation_sequences: list[str],
) -> tuple[list[dict[str, object]], pd.DataFrame, pd.DataFrame]:
    validation_event_error = validation_events["predicted_residual_mean_m"].to_numpy(float) - validation_events["target_residual_m"].to_numpy(float)
    event_cal = fit_variance_scale(
        validation_event_error,
        validation_events["event_variance_uncalibrated_m2"],
        split_role="validation",
        validation_sequences=validation_sequences,
        split_hash=split_hash,
        fitting_code_commit=commit,
    )
    for frame in (validation_events, test_events):
        frame["event_variance_global_calibrated_m2"] = event_cal.apply(frame["event_variance_uncalibrated_m2"])
    calibration_rows: list[dict[str, object]] = [{"calibration_scope": "event_global", **event_cal.to_dict()}]

    for source in ("independent", "direct"):
        variance_column = f"{source}_variance_uncalibrated_m2"
        records = []
        for row in validation_horizons.itertuples(index=False):
            records.append(
                {
                    "horizon_family": row.horizon_family,
                    "horizon": row.horizon,
                    "error_m": row.predicted_residual_mean_m - row.target_residual_m,
                    "variance_m2": getattr(row, variance_column),
                }
            )
        calibrations = fit_horizon_scales(
            records,
            split_role="validation",
            validation_sequences=validation_sequences,
            split_hash=split_hash,
            fitting_code_commit=commit,
        )
        for (family, horizon), calibration in calibrations.items():
            calibration_rows.append({"calibration_scope": f"{source}_horizon_specific", **calibration.to_dict()})
            for frame in (validation_horizons, test_horizons):
                mask = (frame["horizon_family"] == family) & np.isclose(frame["horizon"], horizon)
                frame.loc[mask, f"{source}_variance_horizon_calibrated_m2"] = calibration.apply(frame.loc[mask, variance_column])
        for frame in (validation_horizons, test_horizons):
            frame[f"{source}_variance_global_calibrated_m2"] = event_cal.apply(frame[variance_column])
    return calibration_rows, test_events, test_horizons


def _make_figures(metrics: pd.DataFrame, risk: pd.DataFrame, events: pd.DataFrame, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    macro = metrics.loc[(metrics["aggregation"] == "event_macro_sequence") & (metrics["variance_scheme"].isin(["uncalibrated", "global_validation_scalar"]))]
    if len(macro):
        macro = (
            macro.groupby(["backbone", "variance_type", "variance_scheme"], as_index=False)[
                "coverage_95"
            ]
            .mean()
            .sort_values(["backbone", "variance_type", "variance_scheme"])
        )
        fig, axis = plt.subplots(figsize=(10, 5))
        labels = macro["backbone"].astype(str) + "\n" + macro["variance_type"].astype(str) + "\n" + macro["variance_scheme"].astype(str)
        axis.bar(np.arange(len(macro)), macro["coverage_95"], color="tab:blue")
        axis.axhline(0.95, color="black", linestyle="--")
        axis.set_xticks(np.arange(len(macro)), labels, rotation=70, ha="right")
        axis.set_ylabel("95% empirical coverage")
        fig.tight_layout()
        fig.savefig(root / "event_coverage95_by_model.png", dpi=160)
        plt.close(fig)
    if len(risk):
        fig, axis = plt.subplots(figsize=(7, 4))
        for backbone, group in risk.groupby("backbone"):
            mean = group.groupby("rejected_fraction")["retained_rmse_m"].mean()
            axis.plot(mean.index, mean.values, marker="o", label=str(backbone))
        axis.set(xlabel="Rejected highest-uncertainty fraction", ylabel="Retained RMSE (m)")
        axis.legend()
        fig.tight_layout()
        fig.savefig(root / "risk_coverage.png", dpi=160)
        plt.close(fig)
    if len(events):
        fig, axis = plt.subplots(figsize=(7, 4))
        error = np.abs(events["predicted_residual_mean_m"] - events["target_residual_m"])
        axis.scatter(np.sqrt(events["event_variance_global_calibrated_m2"]), error, s=5, alpha=0.25)
        axis.set(xlabel="Predicted sigma (m)", ylabel="Absolute event error (m)")
        fig.tight_layout()
        fig.savefig(root / "uncertainty_vs_error.png", dpi=160)
        plt.close(fig)
    horizons = metrics.loc[
        (metrics["aggregation"] == "horizon_macro_sequence")
        & (metrics["backbone"] == "barometer_mlp")
        & (metrics["variance_type"] == "heteroscedastic")
        & metrics["variance_scheme"].isin(
            ["independent_horizon_specific", "direct_horizon_specific"]
        )
    ]
    if len(horizons):
        summary = horizons.groupby(
            ["horizon_family", "horizon", "variance_scheme"], as_index=False
        )["coverage_95"].mean()
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for axis, family in zip(axes, ("event_count", "time_duration"), strict=True):
            selected = summary.loc[summary["horizon_family"] == family]
            for scheme, group in selected.groupby("variance_scheme"):
                axis.plot(group["horizon"], group["coverage_95"], marker="o", label=scheme)
            axis.axhline(0.95, color="black", linestyle="--", linewidth=0.8)
            axis.set(xlabel="Horizon", title=family)
        axes[0].set_ylabel("95% empirical coverage")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(root / "barometer_horizon_coverage.png", dpi=160)
        plt.close(fig)


def _baseline_horizon_frame(
    template: pd.DataFrame,
    event_predictions: pd.DataFrame,
    *,
    event_variance_m2: float,
) -> pd.DataFrame:
    result = template.copy()
    predicted = []
    variance = []
    by_sequence = {
        str(sequence): group.sort_values("event_index")["predicted_residual_mean_m"].to_numpy(float)
        for sequence, group in event_predictions.groupby("sequence_id")
    }
    for row in result.itertuples(index=False):
        start, end = int(row.start_position), int(row.end_position)
        values = by_sequence[str(row.sequence_id)]
        predicted.append(float(values[start:end].sum()))
        variance.append(float(event_variance_m2 * (end - start)))
    result["predicted_residual_mean_m"] = predicted
    result["independent_variance_uncalibrated_m2"] = variance
    return result


def _add_physics_baselines(
    *,
    seed: int,
    fold: dict[str, object],
    events_index: pd.DataFrame,
    validation_template_events: pd.DataFrame,
    test_template_events: pd.DataFrame,
    validation_template_horizons: pd.DataFrame,
    test_template_horizons: pd.DataFrame,
    split_hash: str,
    commit: str,
    metric_rows: list[dict[str, object]],
    calibration_rows: list[dict[str, object]],
) -> None:
    fold_id = str(fold["fold_id"])
    train = events_index.loc[events_index["sequence_id"].isin(fold["train_groups"])]
    physical_calibration = fit_scale_plus_drift(
        train["physical_delta_height_m"],
        train["reference_delta_height_m"],
        train["delta_t_s"],
        train_groups=fold["train_groups"],
    )
    for backbone in ("fixed_physics", "train_only_calibrated_physics"):
        role_frames = {}
        for role, template in (
            ("validation", validation_template_events),
            ("test", test_template_events),
        ):
            frame = template.copy()
            if backbone == "fixed_physics":
                frame["predicted_residual_mean_m"] = 0.0
            else:
                corrected = physical_calibration.predict(
                    frame["physical_delta_height_m"].to_numpy(float),
                    frame["delta_t_s"].to_numpy(float),
                )
                frame["predicted_residual_mean_m"] = corrected - frame["physical_delta_height_m"].to_numpy(float)
            role_frames[role] = frame
        validation_error = role_frames["validation"]["predicted_residual_mean_m"] - role_frames["validation"]["target_residual_m"]
        event_cal = fit_variance_scale(
            validation_error,
            np.full(len(validation_error), 0.01),
            split_role="validation",
            validation_sequences=fold["validation_groups"],
            split_hash=split_hash,
            fitting_code_commit=commit,
        )
        event_variance = float(event_cal.apply(np.array([0.01]))[0])
        experiment = f"{backbone}__{fold_id}__seed_{seed}"
        calibration_rows.append(
            {
                "fold": fold_id,
                "seed": seed,
                "experiment": experiment,
                "backbone": backbone,
                "variance_type": "fixed",
                "strategy": "non_learning",
                "calibration_scope": "event_global",
                **event_cal.to_dict(),
            }
        )
        test = role_frames["test"]
        test["event_variance_m2"] = event_variance
        threshold = float(np.quantile(np.abs(validation_error), 0.90))
        common = {
            "fold": fold_id,
            "seed": seed,
            "seed_count": 1,
            "experiment": experiment,
            "backbone": backbone,
            "variance_type": "fixed",
            "strategy": "non_learning",
            "variance_scheme": "validation_fixed_variance",
            "high_error_threshold_m": threshold,
            "horizon_family": "event",
            "horizon": 1.0,
            "final_paper_result": False,
        }
        metric_rows.extend(
            _metric_rows(
                test,
                prediction_column="predicted_residual_mean_m",
                target_column="target_residual_m",
                variance_column="event_variance_m2",
                threshold_m=threshold,
                common=common,
                aggregation_prefix="event",
            )
        )
        validation_h = _baseline_horizon_frame(
            validation_template_horizons,
            role_frames["validation"],
            event_variance_m2=event_variance,
        )
        test_h = _baseline_horizon_frame(
            test_template_horizons,
            test,
            event_variance_m2=event_variance,
        )
        records = [
            {
                "horizon_family": row.horizon_family,
                "horizon": row.horizon,
                "error_m": row.predicted_residual_mean_m - row.target_residual_m,
                "variance_m2": row.independent_variance_uncalibrated_m2,
            }
            for row in validation_h.itertuples(index=False)
        ]
        horizon_calibrations = fit_horizon_scales(
            records,
            split_role="validation",
            validation_sequences=fold["validation_groups"],
            split_hash=split_hash,
            fitting_code_commit=commit,
        )
        for (family, horizon), calibration in horizon_calibrations.items():
            calibration_rows.append(
                {
                    "fold": fold_id,
                    "seed": seed,
                    "experiment": experiment,
                    "backbone": backbone,
                    "variance_type": "fixed",
                    "strategy": "non_learning",
                    "calibration_scope": "independent_horizon_specific",
                    **calibration.to_dict(),
                }
            )
            mask = (test_h["horizon_family"] == family) & np.isclose(test_h["horizon"], horizon)
            selected = test_h.loc[mask].copy()
            selected["variance_m2"] = calibration.apply(selected["independent_variance_uncalibrated_m2"])
            metric_rows.extend(
                _metric_rows(
                    selected,
                    prediction_column="predicted_residual_mean_m",
                    target_column="target_residual_m",
                    variance_column="variance_m2",
                    threshold_m=threshold * np.sqrt(max(1.0, horizon)),
                    common={**common, "variance_scheme": "independent_horizon_specific", "horizon_family": family, "horizon": horizon},
                    aggregation_prefix="horizon",
                )
            )
def main() -> int:
    args = parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    backbones = [value for value in args.include_backbones.split(",") if value]
    paths = machine_paths()
    output_root = Path(paths["output_root"])
    events_index = pd.read_parquet(
        Path(paths["processed_root"]) / "indexes/baro_events.parquet"
    )
    events_index = events_index.loc[
        (events_index["dataset_id"] == "ADVIO")
        & events_index["event_training_valid"]
        & events_index["target_available"]
    ].copy()
    prediction_root = output_root / "predictions/phase7"
    metric_root = output_root / "metrics"
    figure_root = output_root / "figures/phase7"
    metric_root.mkdir(parents=True, exist_ok=True)
    split_path = PROJECT_ROOT / "splits/advio_grouped_cv.yaml"
    split_hash = sha256_file(split_path)
    split = yaml.safe_load(split_path.read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    metric_rows: list[dict[str, object]] = []
    calibration_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    calibrated_event_frames = []
    for seed in seeds:
        for fold in split["folds"]:
            fold_id = str(fold["fold_id"])
            for backbone in backbones:
                for variance_type in ("fixed", "heteroscedastic"):
                    if backbone == "full_zero_imu" and variance_type == "fixed":
                        continue
                    paths_by_role = {}
                    for role in ("validation", "test"):
                        paths_by_role[(role, "events")] = _prediction_path(prediction_root, stage=args.stage, backbone=backbone, variance_type=variance_type, strategy=args.strategy, fold=fold_id, seed=seed, role=role, kind="events")
                        paths_by_role[(role, "horizons")] = _prediction_path(prediction_root, stage=args.stage, backbone=backbone, variance_type=variance_type, strategy=args.strategy, fold=fold_id, seed=seed, role=role, kind="horizons")
                    if not all(path.is_file() for path in paths_by_role.values()):
                        continue
                    validation_events = pd.read_csv(paths_by_role[("validation", "events")])
                    test_events = pd.read_csv(paths_by_role[("test", "events")])
                    validation_horizons = pd.read_csv(paths_by_role[("validation", "horizons")])
                    test_horizons = pd.read_csv(paths_by_role[("test", "horizons")])
                    new_calibrations, test_events, test_horizons = _calibrate_experiment(
                        validation_events,
                        test_events,
                        validation_horizons,
                        test_horizons,
                        split_hash=split_hash,
                        commit=commit,
                        validation_sequences=list(fold["validation_groups"]),
                    )
                    experiment = str(test_events["experiment"].iloc[0])
                    for row in new_calibrations:
                        row.update({"fold": fold_id, "seed": seed, "experiment": experiment, "backbone": backbone, "variance_type": variance_type, "strategy": args.strategy})
                    calibration_rows.extend(new_calibrations)
                    threshold = float(np.quantile(np.abs(validation_events["predicted_residual_mean_m"] - validation_events["target_residual_m"]), 0.90))
                    common = {"fold": fold_id, "seed": seed, "seed_count": len(seeds), "experiment": experiment, "backbone": backbone, "variance_type": variance_type, "strategy": args.strategy, "high_error_threshold_m": threshold, "horizon_family": "event", "horizon": 1.0, "final_paper_result": False}
                    for scheme, variance_column in (
                        ("uncalibrated", "event_variance_uncalibrated_m2"),
                        ("global_validation_scalar", "event_variance_global_calibrated_m2"),
                    ):
                        scheme_common = {**common, "variance_scheme": scheme}
                        metric_rows.extend(_metric_rows(test_events, prediction_column="predicted_residual_mean_m", target_column="target_residual_m", variance_column=variance_column, threshold_m=threshold, common=scheme_common, aggregation_prefix="event"))
                        if scheme == "global_validation_scalar":
                            metric_rows.extend(_quality_rows(test_events, variance_column=variance_column, threshold_m=threshold, common=scheme_common))
                            for sequence, group in test_events.groupby("sequence_id"):
                                for risk in risk_coverage_curve(group["predicted_residual_mean_m"] - group["target_residual_m"], group[variance_column]):
                                    risk_rows.append({**scheme_common, "sequence_id": sequence, **risk})
                    shuffled = test_events.copy()
                    shuffled["event_variance_shuffled_m2"] = shuffled.groupby("sequence_id")["event_variance_global_calibrated_m2"].transform(lambda values: values.sample(frac=1.0, random_state=seed).to_numpy())
                    metric_rows.extend(_metric_rows(shuffled, prediction_column="predicted_residual_mean_m", target_column="target_residual_m", variance_column="event_variance_shuffled_m2", threshold_m=threshold, common={**common, "variance_scheme": "shuffled_variance_control"}, aggregation_prefix="event"))
                    for family, horizon_group in test_horizons.groupby(["horizon_family", "horizon"]):
                        family_name, horizon = family
                        selected = horizon_group.copy()
                        horizon_common = {**common, "horizon_family": family_name, "horizon": float(horizon)}
                        for scheme, variance_column in (
                            ("independent_uncalibrated", "independent_variance_uncalibrated_m2"),
                            ("independent_global_validation_scalar", "independent_variance_global_calibrated_m2"),
                            ("independent_horizon_specific", "independent_variance_horizon_calibrated_m2"),
                            ("direct_uncalibrated", "direct_variance_uncalibrated_m2"),
                            ("direct_horizon_specific", "direct_variance_horizon_calibrated_m2"),
                        ):
                            metric_rows.extend(_metric_rows(selected, prediction_column="predicted_residual_mean_m", target_column="target_residual_m", variance_column=variance_column, threshold_m=threshold * np.sqrt(max(1.0, float(horizon))), common={**horizon_common, "variance_scheme": scheme}, aggregation_prefix="horizon"))
                    test_events.to_csv(paths_by_role[("test", "events")], index=False)
                    test_horizons.to_csv(paths_by_role[("test", "horizons")], index=False)
                    calibrated_event_frames.append(test_events)
            baseline_paths = {
                (role, kind): _prediction_path(
                    prediction_root,
                    stage=args.stage,
                    backbone="barometer_mlp",
                    variance_type="heteroscedastic",
                    strategy=args.strategy,
                    fold=fold_id,
                    seed=seed,
                    role=role,
                    kind=kind,
                )
                for role in ("validation", "test")
                for kind in ("events", "horizons")
            }
            if all(path.is_file() for path in baseline_paths.values()):
                _add_physics_baselines(
                    seed=seed,
                    fold=fold,
                    events_index=events_index,
                    validation_template_events=pd.read_csv(
                        baseline_paths[("validation", "events")]
                    ),
                    test_template_events=pd.read_csv(
                        baseline_paths[("test", "events")]
                    ),
                    validation_template_horizons=pd.read_csv(
                        baseline_paths[("validation", "horizons")]
                    ),
                    test_template_horizons=pd.read_csv(
                        baseline_paths[("test", "horizons")]
                    ),
                    split_hash=split_hash,
                    commit=commit,
                    metric_rows=metric_rows,
                    calibration_rows=calibration_rows,
                )
    if not metric_rows:
        raise RuntimeError("no complete Phase 7 prediction sets found")
    metrics = pd.DataFrame(metric_rows)
    calibrations = pd.DataFrame(calibration_rows)
    risk = pd.DataFrame(risk_rows)
    metrics.to_csv(metric_root / "phase7_uncertainty_cv.csv", index=False)
    calibrations.to_csv(metric_root / "phase7_calibration.csv", index=False)
    risk.to_csv(metric_root / "phase7_risk_coverage.csv", index=False)
    events = pd.concat(calibrated_event_frames, ignore_index=True)
    _make_figures(metrics, risk, events, figure_root)

    macro = metrics.loc[(metrics["aggregation"] == "event_macro_sequence") & (metrics["variance_scheme"] == "global_validation_scalar") & (metrics["backbone"] != "full_zero_imu")]
    pivot = macro.pivot_table(index=["backbone", "fold", "seed"], columns="variance_type", values=["gaussian_nll", "coverage_95", "high_error_auroc", "rmse_m"])
    gate_rows = []
    for backbone in sorted(set(macro["backbone"])):
        selected = pivot.loc[backbone]
        nll = int((selected[("gaussian_nll", "heteroscedastic")] < selected[("gaussian_nll", "fixed")]).sum())
        coverage = int((abs(selected[("coverage_95", "heteroscedastic")] - 0.95) < abs(selected[("coverage_95", "fixed")] - 0.95)).sum())
        auroc = int((selected[("high_error_auroc", "heteroscedastic")] > selected[("high_error_auroc", "fixed")]).sum())
        rmse_ok = bool((selected[("rmse_m", "heteroscedastic")] <= 1.01 * selected[("rmse_m", "fixed")]).all())
        horizon_macro = metrics.loc[(metrics["aggregation"] == "horizon_macro_sequence") & (metrics["backbone"] == backbone) & (metrics["horizon"].isin([8.0, 16.0]))]
        long_cal = horizon_macro.loc[(horizon_macro["variance_type"] == "heteroscedastic") & (horizon_macro["variance_scheme"] == "independent_horizon_specific")]
        long_ok = bool(len(long_cal) and (long_cal["coverage_95"] >= 0.80).all())
        triggered = bool(nll >= 4 and coverage >= 3 and auroc >= 3 and rmse_ok and long_ok)
        gate_rows.append({"backbone": backbone, "nll_improved_folds": nll, "coverage95_closer_folds": coverage, "auroc_improved_folds": auroc, "mean_rmse_within_1_percent_all_folds": rmse_ok, "long_horizon_no_coverage_collapse": long_ok, "three_seed_gate_triggered": triggered})
    gate = {"preregistered_gate": gate_rows, "run_three_seeds": bool(any(row["three_seed_gate_triggered"] for row in gate_rows)), "five_seed_runs_allowed": False}
    (metric_root / "phase7_three_seed_gate.json").write_text(json.dumps(gate, indent=2))
    print(json.dumps(gate, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

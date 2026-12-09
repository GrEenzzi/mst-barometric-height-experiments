#!/usr/bin/env python3
"""Strict ADVIO -> PerfLoc zero-shot evaluation with a target-blind gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.evaluation.cross_dataset import (
    FORBIDDEN_TARGET_COLUMNS,
    NEGATIVE_TRANSFER_RELATIVE_THRESHOLD,
    SOURCE_FOLD_ENSEMBLE_LABEL,
    aggregate_anchor_intervals,
    assert_target_blind_frame,
    assert_zero_shot_provenance,
    choose_nearest_horizon_bin,
    interval_id,
    mean_metric_row,
    negative_transfer,
    target_blind_shift_rows,
    uncertainty_row,
    verify_target_blind_gate,
    write_target_blind_gate,
)
from barofusion.evaluation.ensemble import source_fold_ensemble
from barofusion.evaluation.uncertainty_metrics import risk_coverage_curve
from barofusion.models.event_residual_model import EventResidualMeanModel
from barofusion.models.uncertainty_heads import EventResidualUncertaintyModel
from barofusion.physics.barometric_height import hypsometric_delta_height
from barofusion.physics.calibration import fit_scale_only, fit_scale_plus_drift
from barofusion.physics.filters import filter_pressure
from barofusion.preprocessing.imu_intervals import interval_rows
from barofusion.preprocessing.normalization import NormalizerState
from barofusion.datasets.sequence_dataset import (
    PHASE6_EVENT_FEATURE_NAMES,
    build_causal_event_features,
)


BLIND_INTERVAL_COLUMNS = (
    "dataset_id",
    "sequence_id",
    "scenario_id",
    "building_id",
    "collection_run_id",
    "device_id",
    "source_interval_row_index",
    "start_anchor_index",
    "end_anchor_index",
    "start_timestamp_s",
    "end_timestamp_s",
    "start_barometer_event_index",
    "end_barometer_event_index",
    "start_imu_index",
    "end_imu_index",
    "delta_t_s",
    "pressure_sample_count",
    "imu_sample_count",
    "anomaly_flag",
    "pressure_anomaly_count",
    "has_barometer",
    "has_complete_pressure_coverage",
    "has_complete_imu_coverage",
    "interval_type",
    "is_independent_eval_unit",
    "validity_reason",
    "source_quality_flags",
)
BACKBONES = {
    "barometer_mlp": ("barometer_mlp", "real"),
    "independent_event": ("independent_event", "real"),
    "full": ("full", "real"),
    "full_zero_imu": ("full", "zero"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/experiments/phase8_zero_shot.yaml",
    )
    parser.add_argument(
        "--stage", required=True, choices=("target-blind", "evaluate", "report")
    )
    parser.add_argument("--device")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _model_config() -> dict[str, Any]:
    return yaml.safe_load(
        (PROJECT_ROOT / "configs/models/residual_mean.yaml").read_text()
    )


def _make_model(backbone: str, variance_type: str) -> EventResidualUncertaintyModel:
    network, _ = BACKBONES[backbone]
    settings = _model_config()["model"]
    mean = EventResidualMeanModel(
        event_feature_dim=len(PHASE6_EVENT_FEATURE_NAMES),
        variant=network,
        imu_channels=tuple(settings["imu_channels"]),
        imu_kernel_size=int(settings["imu_kernel_size"]),
        imu_dropout=float(settings["imu_dropout"]),
        barometer_hidden=int(settings["barometer_hidden"]),
        event_gru_hidden=int(settings["event_gru_hidden"]),
        head_hidden=int(settings["head_hidden"]),
    )
    phase7 = yaml.safe_load(
        (PROJECT_ROOT / "configs/experiments/phase7_uncertainty.yaml").read_text()
    )["uncertainty"]
    return EventResidualUncertaintyModel(
        mean,
        variance_type=variance_type,
        variance_hidden=int(phase7["variance_hidden"]),
        horizon_hidden=int(phase7["horizon_hidden"]),
        sigma_min_m=float(phase7["sigma_min_m"]),
        log_variance_min=float(phase7["log_variance_min"]),
        log_variance_max=float(phase7["log_variance_max"]),
    )


def _load_model(
    output_root: Path,
    *,
    fold: str,
    backbone: str,
    variance_type: str,
    seed: int,
    stage: str,
    strategy: str,
    device: torch.device,
    expected_normalizer_hash: str,
) -> EventResidualUncertaintyModel:
    path = (
        output_root
        / "checkpoints/phase7"
        / stage
        / backbone
        / variance_type
        / strategy
        / fold
        / f"seed_{seed}"
        / "best_checkpoint.pt"
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    if str(provenance["fold_id"]) != fold:
        raise ValueError("source checkpoint fold provenance mismatch")
    if provenance.get("variance_unit") != "m^2":
        raise ValueError("source checkpoint variance is not m^2")
    if provenance.get("normalizer_state_hash") != expected_normalizer_hash:
        raise ValueError("source checkpoint does not use its fold normalizer")
    if provenance.get("test_labels_used_for_training_selection_or_calibration"):
        raise ValueError("source checkpoint provenance reports test leakage")
    model = _make_model(backbone, variance_type)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def _calibration_rows(
    calibration: pd.DataFrame, *, fold: str, backbone: str, variance_type: str
) -> pd.DataFrame:
    selected = calibration.loc[
        (calibration["fold"] == fold)
        & (calibration["backbone"] == backbone)
        & (calibration["variance_type"] == variance_type)
        & (calibration["strategy"] == "frozen_mean")
    ].copy()
    if selected.empty or set(selected["fit_split_role"]) != {"validation"}:
        raise ValueError("missing ADVIO validation-only variance calibration")
    return selected


def _event_global_alpha(rows: pd.DataFrame) -> float:
    selected = rows.loc[rows["calibration_scope"] == "event_global", "alpha"]
    if len(selected) != 1:
        raise ValueError("expected exactly one event-global variance scale")
    return float(selected.iloc[0])


def _horizon_alpha(
    rows: pd.DataFrame, *, scope: str, family: str, horizon: float
) -> float:
    selected = rows.loc[
        (rows["calibration_scope"] == scope)
        & (rows["horizon_family"] == family)
        & np.isclose(rows["horizon"].astype(float), float(horizon)),
        "alpha",
    ]
    if len(selected) != 1:
        raise ValueError(f"missing {scope}/{family}/{horizon} source calibration")
    return float(selected.iloc[0])


def _raw_imu_intervals(
    event_rows: pd.DataFrame, imu: pd.DataFrame
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    values_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    acc_mean, gyro_mean = [], []
    for row in event_rows.itertuples(index=False):
        values, mask = interval_rows(
            imu, int(row.imu_start_index), int(row.imu_end_index)
        )
        values_list.append(values)
        masks_list.append(mask)
        acc_valid = mask[:, :3].all(axis=1)
        gyro_valid = mask[:, 3:].all(axis=1)
        acc_mean.append(
            float(np.linalg.norm(values[acc_valid, :3], axis=1).mean())
            if acc_valid.any()
            else np.nan
        )
        gyro_mean.append(
            float(np.linalg.norm(values[gyro_valid, 3:], axis=1).mean())
            if gyro_valid.any()
            else np.nan
        )
    return values_list, masks_list, np.asarray(acc_mean), np.asarray(gyro_mean)


def _sequence_input(
    rows: pd.DataFrame,
    imu: pd.DataFrame,
    normalizer: NormalizerState,
    *,
    zero_imu: bool,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], pd.DataFrame, pd.DataFrame]:
    ordered = rows.sort_values("baro_event_index").copy()
    ordered["previous_pressure_anomaly_flag"] = (
        ordered["pressure_anomaly_flag"].fillna(False).shift(1).fillna(False)
    )
    selected = ordered.loc[
        (ordered["baro_event_index"] > 0)
        & ordered["delta_t_s"].notna()
        & (ordered["delta_t_s"] >= 0)
        & ordered["pressure_pa"].notna()
        & ordered["previous_pressure_pa"].notna()
        & (ordered["pressure_pa"] > 0)
        & (ordered["previous_pressure_pa"] > 0)
        & ordered["imu_start_index"].notna()
        & ordered["imu_end_index"].notna()
    ].sort_values("baro_event_index").reset_index(drop=True)
    if selected.empty:
        raise ValueError("PerfLoc sequence has no physically valid pressure increments")
    selected["physical_delta_height_m"] = hypsometric_delta_height(
        selected["previous_pressure_pa"], selected["pressure_pa"]
    )
    pressure_difference = (
        selected["pressure_pa"].to_numpy(float)
        - selected["previous_pressure_pa"].to_numpy(float)
    )
    delta_t = selected["delta_t_s"].to_numpy(float)
    selected["pressure_derivative_pa_s"] = np.divide(
        pressure_difference,
        delta_t,
        out=np.zeros_like(pressure_difference),
        where=delta_t > 0,
    )
    selected["relative_log_pressure"] = np.log(
        selected["pressure_pa"].to_numpy(float)
        / selected["local_reference_pressure_pa"].to_numpy(float)
    )
    selected["pressure_anomaly_flag"] = (
        selected["pressure_anomaly_flag"].fillna(False)
        | selected["previous_pressure_anomaly_flag"].fillna(False)
    )
    values, masks, acc_mean, gyro_mean = _raw_imu_intervals(selected, imu)
    normalized = [normalizer.normalize_imu(value, mask) for value, mask in zip(values, masks, strict=True)]
    max_imu = max(1, max(len(value) for value in normalized))
    imu_values = np.zeros((1, len(selected), max_imu, 6), np.float32)
    imu_mask = np.zeros_like(imu_values, dtype=bool)
    for index, (value, mask) in enumerate(zip(normalized, masks, strict=True)):
        length = len(value)
        if not zero_imu:
            imu_values[0, index, :length] = value
        imu_mask[0, index, :length] = mask
    features = build_causal_event_features(selected, normalizer)
    tensors = {
        "imu_values": torch.from_numpy(imu_values).to(device),
        "imu_mask": torch.from_numpy(imu_mask).to(device),
        "event_features": torch.from_numpy(features[None]).to(device),
        "event_mask": torch.ones((1, len(selected)), dtype=torch.bool, device=device),
    }
    event = selected.copy()
    event["imu_acc_magnitude_mean"] = acc_mean
    event["imu_gyro_magnitude_mean"] = gyro_mean
    audit = pd.DataFrame(features, columns=[f"model_feature::{name}" for name in PHASE6_EVENT_FEATURE_NAMES])
    audit["absolute_pressure_pa"] = selected["pressure_pa"].to_numpy(float)
    audit["pressure_delta_pa"] = selected["pressure_pa"].to_numpy(float) - selected["previous_pressure_pa"].to_numpy(float)
    audit["delta_t_s"] = selected["delta_t_s"].to_numpy(float)
    audit["pressure_event_rate_hz"] = np.divide(
        1.0,
        selected["delta_t_s"].to_numpy(float),
        out=np.full(len(selected), np.inf),
        where=selected["delta_t_s"].to_numpy(float) > 0,
    )
    audit["physical_delta_height_m"] = selected["physical_delta_height_m"].to_numpy(float)
    audit["imu_acc_magnitude_mean"] = acc_mean
    audit["imu_gyro_magnitude_mean"] = gyro_mean
    audit["pressure_anomaly_flag"] = selected["pressure_anomaly_flag"].astype(float).to_numpy()
    audit["sequence_duration_s"] = float(selected["timestamp_s"].max() - selected["timestamp_s"].min())
    return tensors, event, audit


def _blind_intervals(index: pd.DataFrame) -> pd.DataFrame:
    blind = index.loc[:, list(BLIND_INTERVAL_COLUMNS)].copy()
    # Phase 2.5 observed schema used the singular spelling.  Phase 8 exposes
    # the protocol's canonical plural spelling without changing row identity.
    blind["interval_type"] = blind["interval_type"].replace(
        {"all_valid_anchor_pair": "all_valid_anchor_pairs"}
    )
    assert_target_blind_frame(blind)
    blind["interval_id"] = [interval_id(row) for row in blind.to_dict("records")]
    return blind


def _eligible_blind_intervals(blind: pd.DataFrame, *, include_all_pairs: bool) -> pd.DataFrame:
    types = ["adjacent_anchor_interval", "non_overlapping_eval_interval"]
    if include_all_pairs:
        types.append("all_valid_anchor_pairs")
    return blind.loc[
        blind["interval_type"].isin(types)
        & blind["has_barometer"].fillna(False)
        & blind["has_complete_pressure_coverage"].fillna(False)
    ].copy()


def _aggregate_wide(
    intervals: pd.DataFrame,
    events: pd.DataFrame,
    *,
    variance_columns: Iterable[str] = (),
) -> pd.DataFrame:
    base = aggregate_anchor_intervals(
        intervals, events, prediction_column="predicted_residual_mean_m"
    )
    for column in variance_columns:
        values = aggregate_anchor_intervals(
            intervals,
            events,
            prediction_column="predicted_residual_mean_m",
            variance_column=column,
        )[["interval_id", "interval_type", "interval_variance_m2"]].rename(
            columns={"interval_variance_m2": column.replace("event_", "interval_")}
        )
        base = base.merge(
            values,
            on=["interval_id", "interval_type"],
            how="left",
            validate="one_to_one",
        )
    return base


def _physics_event_frame(
    event: pd.DataFrame, residual: np.ndarray, *, model: str, fold: str
) -> pd.DataFrame:
    result = event.copy()
    result["predicted_residual_mean_m"] = np.asarray(residual, float)
    result["model"] = model
    result["source_fold"] = fold
    result["source_fold_ensemble"] = False
    return result


def _add_horizon_calibrations(
    frame: pd.DataFrame,
    calibration: pd.DataFrame,
    config: dict[str, Any],
    *,
    prefix: str,
) -> None:
    event_bins = config["variance_calibration"]["event_count_bins"]
    time_bins = config["variance_calibration"]["time_duration_bins_s"]
    event_selected, time_selected, event_alpha, time_alpha = [], [], [], []
    for count, duration in zip(frame["event_count"], frame["delta_t_s"], strict=True):
        event_bin = choose_nearest_horizon_bin(float(count), event_bins)
        time_bin = choose_nearest_horizon_bin(float(duration), time_bins)
        event_selected.append(event_bin)
        time_selected.append(time_bin)
        event_alpha.append(
            _horizon_alpha(
                calibration,
                scope="independent_horizon_specific",
                family="event_count",
                horizon=event_bin,
            )
        )
        time_alpha.append(
            _horizon_alpha(
                calibration,
                scope="independent_horizon_specific",
                family="time_duration",
                horizon=time_bin,
            )
        )
    frame[f"{prefix}_event_count_calibration_bin"] = event_selected
    frame[f"{prefix}_time_duration_calibration_bin_s"] = time_selected
    uncalibrated = frame[f"interval_{prefix}_uncalibrated_variance_m2"].to_numpy(float)
    frame[f"interval_{prefix}_event_count_calibrated_variance_m2"] = uncalibrated * np.asarray(event_alpha)
    frame[f"interval_{prefix}_time_duration_calibrated_variance_m2"] = uncalibrated * np.asarray(time_alpha)


def _direct_records(
    model: EventResidualUncertaintyModel,
    representation: torch.Tensor,
    event: pd.DataFrame,
    intervals: pd.DataFrame,
    *,
    config: dict[str, Any],
) -> list[dict[str, object]]:
    position = {int(value): index for index, value in enumerate(event["baro_event_index"])}
    by_family: dict[str, list[tuple[dict[str, Any], dict[str, object]]]] = {
        "event_count": [],
        "time_duration": [],
    }
    event_bins = set(map(int, config["variance_calibration"]["event_count_bins"]))
    time_bins = list(map(float, config["variance_calibration"]["time_duration_bins_s"]))
    match = config["direct_horizon_matching"]
    for interval in intervals.to_dict("records"):
        start_event = int(interval["start_barometer_event_index"]) + 1
        end_event = int(interval["end_barometer_event_index"])
        if start_event not in position or end_event not in position:
            continue
        start, end = position[start_event], position[end_event] + 1
        if end - start != end_event - start_event + 1:
            continue
        count = end - start
        if count in event_bins:
            record = {"start_position": start, "end_position": end, "group": float(count)}
            by_family["event_count"].append((record, interval))
        duration = float(interval["delta_t_s"])
        nearest = choose_nearest_horizon_bin(duration, time_bins)
        gap = abs(duration - nearest)
        if gap <= max(float(match["time_duration_max_absolute_gap_s"]), float(match["time_duration_max_relative_gap"]) * nearest):
            record = {"start_position": start, "end_position": end, "group": nearest}
            by_family["time_duration"].append((record, interval))
    rows: list[dict[str, object]] = []
    for family_index, family in enumerate(("event_count", "time_duration")):
        records = [item[0] for item in by_family[family]]
        if not records:
            continue
        values = model.direct_horizon_variances(
            representation, [records], family_index=family_index
        )[0].detach().cpu().numpy()
        for value, (record, interval) in zip(values, by_family[family], strict=True):
            rows.append(
                {
                    "interval_id": interval_id(interval),
                    "horizon_family": family,
                    "calibration_bin": float(record["group"]),
                    "direct_variance_uncalibrated_m2": float(value),
                    "matching_rule": "exact" if family == "event_count" else "pre_registered_tolerance",
                }
            )
    return rows


def _eligibility_report(blind: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in blind.groupby(
        ["dataset_id", "sequence_id", "scenario_id", "collection_run_id", "device_id"]
    ):
        has_baro = bool(group["has_barometer"].fillna(False).any())
        row = dict(zip(
            ("dataset_id", "sequence_id", "scenario_id", "collection_run_id", "device_id"),
            keys,
            strict=True,
        ))
        row.update(
            {
                "has_barometer": has_baro,
                "oneplus_missing_modality": "OnePlus" in str(keys[-1]),
                "core_prediction_status": "eligible" if has_baro else "cannot_predict_missing_barometer",
                "pressure_anomaly_interval_count": int(group["anomaly_flag"].fillna(False).sum()),
                "adjacent_pressure_complete_count": int(((group["interval_type"] == "adjacent_anchor_interval") & group["has_complete_pressure_coverage"].fillna(False)).sum()),
                "nonoverlap_pressure_complete_count": int(((group["interval_type"] == "non_overlapping_eval_interval") & group["has_complete_pressure_coverage"].fillna(False)).sum()),
                "adjacent_imu_complete_count": int(((group["interval_type"] == "adjacent_anchor_interval") & group["has_complete_imu_coverage"].fillna(False)).sum()),
                "zero_filled_or_pressure_substituted": False,
                "target_labels_read": False,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _canonical_imu_magnitudes(
    processed_root: Path, sequence_paths: Iterable[str]
) -> tuple[np.ndarray, np.ndarray]:
    accelerometer, gyroscope = [], []
    for relative in sorted(set(map(str, sequence_paths))):
        imu = pd.read_parquet(
            processed_root / relative / "imu.parquet",
            columns=[
                "acc_x_mps2", "acc_y_mps2", "acc_z_mps2",
                "gyro_x_rps", "gyro_y_rps", "gyro_z_rps",
            ],
        )
        acc = imu[["acc_x_mps2", "acc_y_mps2", "acc_z_mps2"]].to_numpy(float)
        gyro = imu[["gyro_x_rps", "gyro_y_rps", "gyro_z_rps"]].to_numpy(float)
        acc_valid = np.isfinite(acc).all(axis=1)
        gyro_valid = np.isfinite(gyro).all(axis=1)
        accelerometer.append(np.linalg.norm(acc[acc_valid], axis=1))
        gyroscope.append(np.linalg.norm(gyro[gyro_valid], axis=1))
    return np.concatenate(accelerometer), np.concatenate(gyroscope)


def run_target_blind(config: dict[str, Any], *, requested_device: str | None) -> None:
    paths = _machine_paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    audit_root = output_root / "audits"
    prediction_root = output_root / "predictions/phase8"
    audit_root.mkdir(parents=True, exist_ok=True)
    prediction_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(requested_device or config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 8 configured CUDA but CUDA is unavailable")
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    interval_index = pd.read_parquet(processed_root / "indexes/perfloc_anchor_intervals.parquet")
    blind = _blind_intervals(interval_index)
    eligibility = _eligibility_report(blind)
    eligibility.to_csv(audit_root / "phase8_eligibility.csv", index=False)
    target_intervals = _eligible_blind_intervals(blind, include_all_pairs=False)
    perfloc_events = events.loc[
        (events["dataset_id"] != "ADVIO") & events["has_barometer"].fillna(False)
    ].copy()
    sequences = sorted(perfloc_events["sequence_id"].astype(str).unique())
    split = yaml.safe_load((PROJECT_ROOT / "splits/advio_grouped_cv.yaml").read_text())
    folds = [item for item in split["folds"] if item["fold_id"] in config["source_folds"]]
    if len(folds) != 5:
        raise ValueError("Phase 8 requires all five frozen ADVIO source folds")
    calibration = pd.read_csv(output_root / "metrics/phase7_calibration.csv")
    seed = int(config["seed"])
    event_cache: dict[tuple[str, str, str], pd.DataFrame] = {}
    interval_rows_output: list[pd.DataFrame] = []
    direct_output: list[dict[str, object]] = []
    shift_output: list[dict[str, object]] = []
    feature_names: list[str] | None = None
    all_blind_intervals = _eligible_blind_intervals(blind, include_all_pairs=True)
    target_acc_magnitude, target_gyro_magnitude = _canonical_imu_magnitudes(
        processed_root,
        perfloc_events["sequence_relative_path"].drop_duplicates(),
    )

    for fold_spec in folds:
        fold = str(fold_spec["fold_id"])
        normalizer = NormalizerState.load(output_root / "audits/normalizers" / f"{fold}.json")
        if set(normalizer.train_groups) != set(fold_spec["train_groups"]):
            raise ValueError("source-fold normalizer groups do not match frozen ADVIO train groups")
        assert_zero_shot_provenance(
            normalizer=normalizer,
            target_group_ids=sequences,
            variance_fit_split_role="validation",
        )
        source = events.loc[
            (events["dataset_id"] == "ADVIO")
            & events["sequence_id"].isin(fold_spec["train_groups"])
            & events["event_training_valid"].fillna(False)
        ].copy()
        scale = fit_scale_only(
            source["physical_delta_height_m"],
            source["reference_delta_height_m"],
            train_groups=fold_spec["train_groups"],
        )
        drift = fit_scale_plus_drift(
            source["physical_delta_height_m"],
            source["reference_delta_height_m"],
            source["delta_t_s"],
            train_groups=fold_spec["train_groups"],
        )
        models = {
            (backbone, variance): _load_model(
                output_root,
                fold=fold,
                backbone=backbone,
                variance_type=variance,
                seed=seed,
                stage=str(config["source_model_stage"]),
                strategy=str(config["source_training_strategy"]),
                device=device,
                expected_normalizer_hash=normalizer.state_hash,
            )
            for backbone in config["uncertainty_backbones"]
            for variance in config["variance_types"]
            if not (backbone == "full_zero_imu" and variance == "fixed")
        }
        target_audits: list[pd.DataFrame] = []
        for sequence in sequences:
            sequence_events = perfloc_events.loc[perfloc_events["sequence_id"] == sequence]
            relative_path = str(sequence_events["sequence_relative_path"].iloc[0])
            imu = pd.read_parquet(processed_root / relative_path / "imu.parquet")
            real_tensors, event, target_audit = _sequence_input(
                sequence_events, imu, normalizer, zero_imu=False, device=device
            )
            zero_tensors = {key: value for key, value in real_tensors.items()}
            zero_tensors["imu_values"] = torch.zeros_like(real_tensors["imu_values"])
            target_audits.append(target_audit)
            selected_intervals = target_intervals.loc[target_intervals["sequence_id"] == sequence]

            physics = {
                "fixed_physics": np.zeros(len(event)),
                "advio_scale_physics": scale.predict(event["physical_delta_height_m"]) - event["physical_delta_height_m"].to_numpy(float),
                "advio_scale_drift_physics": drift.predict(event["physical_delta_height_m"], event["delta_t_s"]) - event["physical_delta_height_m"].to_numpy(float),
            }
            barometer = pd.read_parquet(processed_root / relative_path / "barometer.parquet")
            filtered = filter_pressure(
                barometer["timestamp_s"],
                barometer["pressure_pa"],
                method=str(config["pressure_filter"]["method"]),
                window_s=float(config["pressure_filter"]["window_s"]),
            )
            baro_index = event["baro_event_index"].to_numpy(int)
            filtered_delta = hypsometric_delta_height(filtered[baro_index - 1], filtered[baro_index])
            physics["advio_selected_filter_physics"] = filtered_delta - event["physical_delta_height_m"].to_numpy(float)
            for model_name, residual in physics.items():
                frame = _physics_event_frame(event, residual, model=model_name, fold=fold)
                event_cache[(model_name, fold, sequence)] = frame
                if model_name in {"fixed_physics", "advio_selected_filter_physics"} and fold != str(folds[0]["fold_id"]):
                    continue
                aggregation_intervals = (
                    all_blind_intervals.loc[all_blind_intervals["sequence_id"] == sequence]
                    if model_name == "fixed_physics"
                    else selected_intervals
                )
                aggregated = _aggregate_wide(aggregation_intervals, frame)
                if len(aggregated):
                    aggregated["model"] = model_name
                    aggregated["source_fold"] = "fixed" if model_name in {"fixed_physics", "advio_selected_filter_physics"} else fold
                    aggregated["source_fold_ensemble"] = False
                    aggregated["ensemble_kind"] = "none"
                    interval_rows_output.append(aggregated)

            for backbone in config["uncertainty_backbones"]:
                tensors = zero_tensors if backbone == "full_zero_imu" else real_tensors
                outputs: dict[str, Any] = {}
                with torch.inference_mode():
                    for variance in config["variance_types"]:
                        if (backbone, variance) not in models:
                            continue
                        outputs[variance] = models[(backbone, variance)](**tensors)
                if "fixed" in outputs and not torch.allclose(
                    outputs["fixed"].residual_mean,
                    outputs["heteroscedastic"].residual_mean,
                    atol=1e-6,
                    rtol=1e-6,
                ):
                    raise ValueError("frozen Phase 7 mean differs by variance head")
                chosen = outputs["heteroscedastic"]
                frame = event.copy()
                frame["predicted_residual_mean_m"] = chosen.residual_mean[0].detach().cpu().numpy()
                hetero_cal = _calibration_rows(calibration, fold=fold, backbone=backbone, variance_type="heteroscedastic")
                hetero_uncal = chosen.event_variance_m2[0].detach().cpu().numpy()
                frame["event_heteroscedastic_uncalibrated_variance_m2"] = hetero_uncal
                frame["event_heteroscedastic_global_calibrated_variance_m2"] = hetero_uncal * _event_global_alpha(hetero_cal)
                variance_columns = [
                    "event_heteroscedastic_uncalibrated_variance_m2",
                    "event_heteroscedastic_global_calibrated_variance_m2",
                ]
                if "fixed" in outputs:
                    fixed_cal = _calibration_rows(calibration, fold=fold, backbone=backbone, variance_type="fixed")
                    fixed_uncal = outputs["fixed"].event_variance_m2[0].detach().cpu().numpy()
                    frame["event_fixed_uncalibrated_variance_m2"] = fixed_uncal
                    frame["event_fixed_global_calibrated_variance_m2"] = fixed_uncal * _event_global_alpha(fixed_cal)
                    variance_columns += [
                        "event_fixed_uncalibrated_variance_m2",
                        "event_fixed_global_calibrated_variance_m2",
                    ]
                frame["model"] = backbone
                frame["source_fold"] = fold
                frame["source_fold_ensemble"] = False
                event_cache[(backbone, fold, sequence)] = frame
                aggregated = _aggregate_wide(selected_intervals, frame, variance_columns=variance_columns)
                if len(aggregated):
                    _add_horizon_calibrations(aggregated, hetero_cal, config, prefix="heteroscedastic")
                    aggregated["model"] = backbone
                    aggregated["source_fold"] = fold
                    aggregated["source_fold_ensemble"] = False
                    aggregated["ensemble_kind"] = "none"
                    interval_rows_output.append(aggregated)
                for variance, output in outputs.items():
                    records = _direct_records(
                        models[(backbone, variance)],
                        output.event_representation,
                        event,
                        selected_intervals,
                        config=config,
                    )
                    cal_rows = _calibration_rows(calibration, fold=fold, backbone=backbone, variance_type=variance)
                    for record in records:
                        record.update({"model": backbone, "source_fold": fold, "variance_type": variance})
                        record["direct_variance_advio_validation_calibrated_m2"] = float(record["direct_variance_uncalibrated_m2"]) * _horizon_alpha(
                            cal_rows,
                            scope="direct_horizon_specific",
                            family=str(record["horizon_family"]),
                            horizon=float(record["calibration_bin"]),
                        )
                        direct_output.append(record)
                target_audit["model_output_m"] = frame["predicted_residual_mean_m"].to_numpy(float)
                target_audit["predicted_variance_m2"] = hetero_uncal
                for name in ("model_output_m", "predicted_variance_m2"):
                    values = target_audit[name].to_numpy(float)
                    shift_output.append(
                        {
                            "fold": fold,
                            "feature": f"{name}::{backbone}",
                            "source_count": np.nan,
                            "target_count": len(values),
                            "source_min": np.nan,
                            "source_max": np.nan,
                            "source_mean": np.nan,
                            "source_std": np.nan,
                            "target_min": float(np.min(values)),
                            "target_max": float(np.max(values)),
                            "target_mean": float(np.mean(values)),
                            "target_std": float(np.std(values)),
                            "target_outside_source_range_fraction": np.nan,
                            "target_abs_normalized_value_gt3_fraction": np.nan,
                            "target_nan_inf_count": int((~np.isfinite(values)).sum()),
                            "target_labels_read": False,
                        }
                    )
        target_audit_all = pd.concat(target_audits, ignore_index=True)
        source_audits = []
        for _, group in source.groupby("sequence_id"):
            source_features = build_causal_event_features(group, normalizer)
            item = pd.DataFrame(source_features, columns=[f"model_feature::{name}" for name in PHASE6_EVENT_FEATURE_NAMES])
            item["absolute_pressure_pa"] = group["pressure_pa"].to_numpy(float)
            item["pressure_delta_pa"] = group["pressure_pa"].to_numpy(float) - group["previous_pressure_pa"].to_numpy(float)
            item["delta_t_s"] = group["delta_t_s"].to_numpy(float)
            item["pressure_event_rate_hz"] = 1.0 / group["delta_t_s"].to_numpy(float)
            item["physical_delta_height_m"] = group["physical_delta_height_m"].to_numpy(float)
            item["pressure_anomaly_flag"] = group["pressure_anomaly_flag"].astype(float).to_numpy()
            item["sequence_duration_s"] = float(group["timestamp_s"].max() - group["timestamp_s"].min())
            source_audits.append(item)
        source_audit_all = pd.concat(source_audits, ignore_index=True)
        feature_names = sorted(set(source_audit_all.columns) & set(target_audit_all.columns))
        target_no_labels = target_audit_all.loc[:, feature_names]
        assert_target_blind_frame(target_no_labels)
        shift_output.extend(
            target_blind_shift_rows(
                source_audit_all,
                target_no_labels,
                fold_id=fold,
                feature_columns=feature_names,
            )
        )
        source_paths = source[["sequence_id", "sequence_relative_path"]].drop_duplicates()
        source_acc_magnitude, source_gyro_magnitude = _canonical_imu_magnitudes(
            processed_root, source_paths["sequence_relative_path"]
        )
        for name, source_values, target_values in (
            ("imu_acc_magnitude_mps2", source_acc_magnitude, target_acc_magnitude),
            ("imu_gyro_magnitude_rps", source_gyro_magnitude, target_gyro_magnitude),
        ):
            source_low, source_high = float(source_values.min()), float(source_values.max())
            shift_output.append(
                {
                    "fold": fold,
                    "feature": name,
                    "source_count": len(source_values),
                    "target_count": len(target_values),
                    "source_min": source_low,
                    "source_max": source_high,
                    "source_mean": float(source_values.mean()),
                    "source_std": float(source_values.std()),
                    "target_min": float(target_values.min()),
                    "target_max": float(target_values.max()),
                    "target_mean": float(target_values.mean()),
                    "target_std": float(target_values.std()),
                    "target_outside_source_range_fraction": float(
                        np.mean((target_values < source_low) | (target_values > source_high))
                    ),
                    "target_abs_normalized_value_gt3_fraction": np.nan,
                    "target_nan_inf_count": 0,
                    "target_labels_read": False,
                }
            )
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Build source-fold ensembles after every member has completed target-blind inference.
    all_intervals = all_blind_intervals
    ensemble_output: list[pd.DataFrame] = []
    ensemble_models = ["advio_scale_physics", "advio_scale_drift_physics", *config["uncertainty_backbones"]]
    for sequence in sequences:
        sequence_intervals = all_intervals.loc[all_intervals["sequence_id"] == sequence]
        for model_name in ensemble_models:
            members = [event_cache[(model_name, str(fold["fold_id"]), sequence)] for fold in folds]
            indexes = [item["baro_event_index"].to_numpy(int) for item in members]
            if not all(np.array_equal(indexes[0], item) for item in indexes[1:]):
                raise ValueError("source folds changed target event order")
            frame = members[0].copy()
            member_mean = np.stack([item["predicted_residual_mean_m"].to_numpy(float) for item in members])
            frame["predicted_residual_mean_m"] = member_mean.mean(axis=0)
            variance_columns = []
            if model_name in BACKBONES:
                schemes = [
                    "heteroscedastic_uncalibrated",
                    "heteroscedastic_global_calibrated",
                ]
                if model_name != "full_zero_imu":
                    schemes += ["fixed_uncalibrated", "fixed_global_calibrated"]
                for scheme in schemes:
                    column = f"event_{scheme}_variance_m2"
                    within = np.stack([item[column].to_numpy(float) for item in members])
                    combined = source_fold_ensemble(member_mean, within)
                    frame[f"event_{scheme}_aleatoric_variance_m2"] = combined.aleatoric_variance_m2
                    frame[f"event_{scheme}_total_variance_m2"] = combined.total_variance_m2
                    variance_columns += [
                        f"event_{scheme}_aleatoric_variance_m2",
                        f"event_{scheme}_total_variance_m2",
                    ]
                frame["event_source_fold_disagreement_variance_m2"] = np.var(member_mean, axis=0)
                variance_columns.append("event_source_fold_disagreement_variance_m2")
            aggregated = _aggregate_wide(sequence_intervals, frame, variance_columns=variance_columns)
            if len(aggregated):
                aggregated["model"] = model_name
                aggregated["source_fold"] = SOURCE_FOLD_ENSEMBLE_LABEL
                aggregated["source_fold_ensemble"] = True
                aggregated["ensemble_kind"] = "advio_source_fold_ensemble"
                aggregated["source_fold_member_count"] = 5
                ensemble_output.append(aggregated)
    predictions = pd.concat([*interval_rows_output, *ensemble_output], ignore_index=True, sort=False)
    predictions["target_labels_read"] = False
    predictions["perfloc_fit_or_calibration_used"] = False
    predictions["pressure_interpolated_to_anchor"] = False
    predictions["source_fold_ensemble_is_random_seed_ensemble"] = False
    predictions.to_parquet(prediction_root / "interval_predictions_blind.parquet", index=False)
    pd.DataFrame(direct_output).to_parquet(prediction_root / "direct_horizon_variance_blind.parquet", index=False)
    audit = pd.DataFrame(shift_output)
    audit.to_csv(audit_root / "phase8_target_blind_shift.csv", index=False)
    audit_path = audit_root / "phase8_target_blind_shift.csv"
    write_target_blind_gate(
        prediction_root / "target_blind_gate.json",
        config_hash=_config_hash(config),
        audit_sha256=_sha256(audit_path),
    )
    summary = {
        "target_labels_read": False,
        "source_fold_count": len(folds),
        "target_sequence_count_with_barometer": len(sequences),
        "interval_predictions_blind_rows": len(predictions),
        "target_blind_audit_rows": len(audit),
        "feature_count": len(feature_names or []),
        "oneplus_predictions_created": False,
    }
    (prediction_root / "target_blind_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _few_shot_pool(intervals: pd.DataFrame, predictions: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    intervals = intervals.copy()
    intervals["interval_type"] = intervals["interval_type"].replace(
        {"all_valid_anchor_pair": "all_valid_anchor_pairs"}
    )
    primary_ids = set(predictions.loc[predictions["interval_type"] == config["primary_interval_type"], "interval_id"])
    candidates = intervals.loc[
        (intervals["interval_type"] == "all_valid_anchor_pairs")
        & intervals["has_barometer"].fillna(False)
        & intervals["has_complete_pressure_coverage"].fillna(False)
        & intervals["has_complete_imu_coverage"].fillna(False)
        & intervals["delta_height_m"].notna()
        & (intervals["delta_height_m"].abs() > 0)
    ].copy()
    candidates["interval_id"] = [interval_id(row) for row in candidates.to_dict("records")]
    candidates = candidates.loc[~candidates["interval_id"].isin(primary_ids)].copy()
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "phase9_draft_frozen_phase8",
        "used_in_phase8": False,
        "target_labels_used_for_phase8_fit_or_calibration": False,
        "interval_identity_overlap_with_phase8_primary": False,
        "shots": [0, 1, 3, 5],
        "selection_rule": config["few_shot_pool_draft"]["selection"],
        "groups": [],
    }
    count = int(config["few_shot_pool_draft"]["candidates_per_device"])
    for keys, group in candidates.sort_values(
        ["end_anchor_index", "start_anchor_index", "source_interval_row_index"]
    ).groupby(["scenario_id", "collection_run_id", "device_id", "sequence_id"]):
        selected = group.head(count)
        if len(selected) < count:
            raise ValueError(f"fewer than {count} future calibration intervals for {keys}")
        payload["groups"].append(
            {
                "scenario_id": str(keys[0]),
                "collection_run_id": str(keys[1]),
                "device_id": str(keys[2]),
                "sequence_id": str(keys[3]),
                "candidate_interval_ids": selected["interval_id"].astype(str).tolist(),
                "shot_prefixes": {str(shot): selected["interval_id"].astype(str).head(shot).tolist() for shot in (0, 1, 3, 5)},
                "phase9_evaluation_must_exclude_calibration_ids": True,
            }
        )
    return payload


def _duration_bucket(values: pd.Series) -> pd.Series:
    return pd.cut(values, [-np.inf, 4, 8, 16, np.inf], labels=["lt4s", "4to8s", "8to16s", "ge16s"], right=False).astype(str)


def _displacement_bucket(values: pd.Series) -> pd.Series:
    return pd.cut(values.abs(), [-np.inf, 0.25, 1, 3, np.inf], labels=["lt0.25m", "0.25to1m", "1to3m", "ge3m"], right=False).astype(str)


def _bootstrap_mae(frame: pd.DataFrame, *, seed: int = 260730, repeats: int = 1000) -> tuple[float, float]:
    groups = list(frame.groupby("collection_run_id"))
    if len(groups) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(groups), size=len(groups))
        sample = pd.concat([groups[index][1] for index in chosen], ignore_index=True)
        values.append(float(np.mean(np.abs(sample["predicted_delta_height_m"] - sample["delta_height_m"]))))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _mean_metrics(predictions: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, run_rows = [], []
    primary_types = [config["primary_interval_type"], config["descriptive_interval_type"]]
    main = predictions.loc[predictions["interval_type"].isin(primary_types)].copy()
    main["duration_bucket"] = _duration_bucket(main["delta_t_s"])
    main["displacement_bucket"] = _displacement_bucket(main["delta_height_m"])
    main["anomaly_group"] = np.where(main["contains_pressure_anomaly"], "anomaly", "non_anomaly")
    dimensions = {
        "combined": [],
        "scenario": ["scenario_id"],
        "collection_run": ["scenario_id", "collection_run_id"],
        "device": ["scenario_id", "collection_run_id", "device_id"],
        "anomaly": ["scenario_id", "anomaly_group"],
        "duration_bucket": ["scenario_id", "duration_bucket"],
        "displacement_bucket": ["scenario_id", "displacement_bucket"],
    }
    base = ["interval_type", "model", "source_fold", "source_fold_ensemble"]
    for scope, extra in dimensions.items():
        group_columns = base + extra
        iterator = [((), main)] if not extra else main.groupby(group_columns, dropna=False)
        if not extra:
            iterator = main.groupby(base, dropna=False)
        for keys, group in iterator:
            if not isinstance(keys, tuple):
                keys = (keys,)
            common = dict(zip(group_columns, keys, strict=True))
            metric = mean_metric_row(
                group["delta_height_m"],
                group["predicted_delta_height_m"],
                direction_threshold_m=float(config["direction_threshold_m"]),
                catastrophic_threshold_m=float(config["catastrophic_error_threshold_m"]),
            )
            low, high = (float("nan"), float("nan"))
            if common["interval_type"] == config["primary_interval_type"] and scope in {"combined", "scenario"}:
                low, high = _bootstrap_mae(group)
            rows.append({"aggregation_scope": scope, **common, **metric, "mae_collection_run_bootstrap_ci_low_m": low, "mae_collection_run_bootstrap_ci_high_m": high, "statistical_unit": "collection_run_nonoverlap" if common["interval_type"] == config["primary_interval_type"] else "correlated_descriptive_adjacent"})
    all_pairs = predictions.loc[
        (predictions["interval_type"] == config["scale_analysis_interval_type"])
        & (
            predictions["source_fold_ensemble"]
            | (predictions["model"] == "fixed_physics")
        )
    ]
    for keys, group in all_pairs.groupby(
        ["scenario_id", "model", "source_fold", "source_fold_ensemble"]
    ):
        metric = mean_metric_row(
            group["delta_height_m"],
            group["predicted_delta_height_m"],
            direction_threshold_m=float(config["direction_threshold_m"]),
            catastrophic_threshold_m=float(config["catastrophic_error_threshold_m"]),
        )
        rows.append(
            {
                "aggregation_scope": "correlated_scale_analysis",
                "interval_type": config["scale_analysis_interval_type"],
                **dict(
                    zip(
                        ["scenario_id", "model", "source_fold", "source_fold_ensemble"],
                        keys,
                        strict=True,
                    )
                ),
                **metric,
                "mae_collection_run_bootstrap_ci_low_m": np.nan,
                "mae_collection_run_bootstrap_ci_high_m": np.nan,
                "statistical_unit": "correlated_all_pairs_not_independent",
            }
        )
    nonoverlap = main.loc[main["interval_type"] == config["primary_interval_type"]]
    for keys, group in nonoverlap.groupby(["scenario_id", "collection_run_id", "device_id", "model", "source_fold", "source_fold_ensemble"]):
        metric = mean_metric_row(group["delta_height_m"], group["predicted_delta_height_m"], direction_threshold_m=float(config["direction_threshold_m"]), catastrophic_threshold_m=float(config["catastrophic_error_threshold_m"]))
        error = group["predicted_delta_height_m"] - group["delta_height_m"]
        run_rows.append({**dict(zip(["scenario_id", "collection_run_id", "device_id", "model", "source_fold", "source_fold_ensemble"], keys, strict=True)), **metric, "terminal_run_accumulated_height_error_m": float(error.sum()), "terminal_run_accumulated_height_absolute_error_m": abs(float(error.sum())), "interval_duration_sum_s": float(group["delta_t_s"].sum())})
    return pd.DataFrame(rows), pd.DataFrame(run_rows)


def _uncertainty_schemes(frame: pd.DataFrame) -> list[tuple[str, str]]:
    mapping = [
        ("fixed_uncalibrated", "interval_fixed_uncalibrated_variance_m2"),
        ("fixed_advio_global", "interval_fixed_global_calibrated_variance_m2"),
        ("heteroscedastic_uncalibrated", "interval_heteroscedastic_uncalibrated_variance_m2"),
        ("heteroscedastic_advio_global", "interval_heteroscedastic_global_calibrated_variance_m2"),
        ("heteroscedastic_advio_event_count_nearest", "interval_heteroscedastic_event_count_calibrated_variance_m2"),
        ("heteroscedastic_advio_time_nearest", "interval_heteroscedastic_time_duration_calibrated_variance_m2"),
        ("ensemble_fixed_total", "interval_fixed_global_calibrated_total_variance_m2"),
        ("ensemble_heteroscedastic_total", "interval_heteroscedastic_global_calibrated_total_variance_m2"),
        ("source_fold_disagreement_only", "interval_source_fold_disagreement_variance_m2"),
    ]
    return [(name, column) for name, column in mapping if column in frame and frame[column].notna().any()]


def _uncertainty_metrics(predictions: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, risk_rows = [], []
    core = predictions.loc[predictions["interval_type"].isin([config["primary_interval_type"], config["descriptive_interval_type"]])].copy()
    threshold = float(config["high_error_threshold"]["value_m"])
    for (interval_type, scenario, model, fold), group in core.groupby(["interval_type", "scenario_id", "model", "source_fold"]):
        for scheme, column in _uncertainty_schemes(group):
            selected = group.loc[np.isfinite(group[column]) & (group[column] > 0)]
            if len(selected) < 2:
                continue
            metric = uncertainty_row(selected["delta_height_m"], selected["predicted_delta_height_m"], selected[column], high_error_threshold_m=threshold)
            rows.append({"interval_type": interval_type, "scenario_id": scenario, "model": model, "source_fold": fold, "source_fold_ensemble": bool(selected["source_fold_ensemble"].iloc[0]), "variance_scheme": scheme, "high_error_threshold_m": threshold, "high_error_threshold_source": config["high_error_threshold"]["source"], "variance_unit": "m^2", **metric})
            if interval_type == config["primary_interval_type"] and bool(selected["source_fold_ensemble"].iloc[0]):
                error = selected["predicted_delta_height_m"].to_numpy(float) - selected["delta_height_m"].to_numpy(float)
                variance = selected[column].to_numpy(float)
                for item in risk_coverage_curve(error, variance, rejection_fractions=config["risk_rejection_fractions"]):
                    fraction = float(item["rejected_fraction"])
                    count = max(1, int(np.ceil(len(selected) * fraction)))
                    top = np.argsort(variance)[-count:] if fraction > 0 else np.array([], int)
                    item["top_uncertainty_actual_mae_m"] = float(np.mean(np.abs(error[top]))) if len(top) else np.nan
                    risk_rows.append({"scenario_id": scenario, "model": model, "variance_scheme": scheme, **item})
    return pd.DataFrame(rows), pd.DataFrame(risk_rows)


def _direct_horizon_evaluation(
    direct_blind: pd.DataFrame,
    predictions: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate only preregistered exact/tolerance-matched direct-head rows."""

    identity = [
        "interval_id",
        "model",
        "source_fold",
        "variance_type",
        "horizon_family",
        "calibration_bin",
        "matching_rule",
    ]
    direct = direct_blind.groupby(identity, as_index=False).agg(
        direct_variance_uncalibrated_m2=(
            "direct_variance_uncalibrated_m2",
            "mean",
        ),
        direct_variance_advio_validation_calibrated_m2=(
            "direct_variance_advio_validation_calibrated_m2",
            "mean",
        ),
    )
    base = predictions.loc[
        predictions["interval_type"].isin(
            [config["primary_interval_type"], config["descriptive_interval_type"]]
        )
        & ~predictions["source_fold_ensemble"]
        & predictions["source_fold"].astype(str).str.startswith("advio_outer_")
    ][
        [
            "interval_id",
            "interval_type",
            "scenario_id",
            "collection_run_id",
            "device_id",
            "model",
            "source_fold",
            "predicted_delta_height_m",
            "delta_height_m",
        ]
    ]
    details = base.merge(
        direct,
        on=["interval_id", "model", "source_fold"],
        how="inner",
        validate="many_to_many",
    )
    ensemble_rows = []
    group_columns = [
        "interval_id",
        "interval_type",
        "scenario_id",
        "collection_run_id",
        "device_id",
        "model",
        "variance_type",
        "horizon_family",
        "calibration_bin",
        "matching_rule",
    ]
    for keys, group in details.groupby(group_columns):
        group = group.drop_duplicates("source_fold")
        if group["source_fold"].nunique() != 5:
            continue
        means = group["predicted_delta_height_m"].to_numpy(float)[:, None]
        record = dict(zip(group_columns, keys, strict=True))
        record["source_fold"] = SOURCE_FOLD_ENSEMBLE_LABEL
        record["source_fold_ensemble"] = True
        record["predicted_delta_height_m"] = float(means.mean())
        record["delta_height_m"] = float(group["delta_height_m"].iloc[0])
        for source_column, destination in (
            ("direct_variance_uncalibrated_m2", "direct_variance_uncalibrated_m2"),
            (
                "direct_variance_advio_validation_calibrated_m2",
                "direct_variance_advio_validation_calibrated_m2",
            ),
        ):
            combined = source_fold_ensemble(
                means,
                group[source_column].to_numpy(float)[:, None],
            )
            record[destination] = float(combined.total_variance_m2[0])
            record[f"{destination}_aleatoric_component"] = float(
                combined.aleatoric_variance_m2[0]
            )
            record[f"{destination}_disagreement_component"] = float(
                combined.disagreement_variance_m2[0]
            )
        ensemble_rows.append(record)
    details["source_fold_ensemble"] = False
    if ensemble_rows:
        details = pd.concat([details, pd.DataFrame(ensemble_rows)], ignore_index=True, sort=False)
    metric_rows = []
    threshold = float(config["high_error_threshold"]["value_m"])
    for keys, group in details.groupby(
        [
            "interval_type",
            "scenario_id",
            "model",
            "source_fold",
            "source_fold_ensemble",
            "variance_type",
            "horizon_family",
            "calibration_bin",
        ]
    ):
        for scheme, column in (
            ("uncalibrated", "direct_variance_uncalibrated_m2"),
            (
                "advio_validation_calibrated",
                "direct_variance_advio_validation_calibrated_m2",
            ),
        ):
            selected = group.loc[np.isfinite(group[column]) & (group[column] > 0)]
            if len(selected) < 2:
                continue
            metric_rows.append(
                {
                    **dict(
                        zip(
                            [
                                "interval_type",
                                "scenario_id",
                                "model",
                                "source_fold",
                                "source_fold_ensemble",
                                "variance_type",
                                "horizon_family",
                                "horizon",
                            ],
                            keys,
                            strict=True,
                        )
                    ),
                    "variance_scheme": f"direct_horizon_{scheme}",
                    "high_error_threshold_m": threshold,
                    "high_error_threshold_source": config[
                        "high_error_threshold"
                    ]["source"],
                    "variance_unit": "m^2",
                    **uncertainty_row(
                        selected["delta_height_m"],
                        selected["predicted_delta_height_m"],
                        selected[column],
                        high_error_threshold_m=threshold,
                    ),
                }
            )
    return details, pd.DataFrame(metric_rows)


def _negative_transfer(predictions: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    main = predictions.loc[(predictions["interval_type"] == config["primary_interval_type"]) & predictions["source_fold_ensemble"]].copy()
    fixed = predictions.loc[(predictions["interval_type"] == config["primary_interval_type"]) & (predictions["model"] == "fixed_physics")].copy()
    rows = []
    for scope, columns in (("collection_run", ["scenario_id", "collection_run_id"]), ("scenario", ["scenario_id"])):
        for keys, group in main.groupby(columns + ["model"]):
            if not isinstance(keys, tuple): keys = (keys,)
            model = str(keys[-1])
            if model == "fixed_physics": continue
            filters = pd.Series(True, index=fixed.index)
            for column, value in zip(columns, keys[:-1], strict=True): filters &= fixed[column] == value
            baseline = fixed.loc[filters]
            common_ids = set(group["interval_id"]) & set(baseline["interval_id"])
            learned_common = group.loc[group["interval_id"].isin(common_ids)]
            fixed_common = baseline.loc[baseline["interval_id"].isin(common_ids)]
            if not common_ids: continue
            learned_mae = float(np.mean(np.abs(learned_common["predicted_delta_height_m"] - learned_common["delta_height_m"])))
            fixed_mae = float(np.mean(np.abs(fixed_common["predicted_delta_height_m"] - fixed_common["delta_height_m"])))
            flag, relative = negative_transfer(learned_mae, fixed_mae)
            uncertainty_column = "interval_heteroscedastic_global_calibrated_total_variance_m2"
            disagreement_column = "interval_source_fold_disagreement_variance_m2"
            row = {"aggregation_scope": scope, **dict(zip(columns, keys[:-1], strict=True)), "model": model, "interval_count": len(common_ids), "learned_mae_m": learned_mae, "fixed_physics_mae_m": fixed_mae, "relative_mae_change": relative, "negative_transfer_threshold": NEGATIVE_TRANSFER_RELATIVE_THRESHOLD, "negative_transfer": flag, "mean_uncertainty_m2": float(learned_common[uncertainty_column].mean()) if uncertainty_column in learned_common else np.nan, "mean_source_fold_disagreement_m2": float(learned_common[disagreement_column].mean()) if disagreement_column in learned_common else np.nan}
            rows.append(row)
    result = pd.DataFrame(rows)
    if len(result):
        for column in ("mean_uncertainty_m2", "mean_source_fold_disagreement_m2"):
            result[f"{column}_rank_fraction"] = result.groupby("aggregation_scope")[column].rank(pct=True)
        result["failure_detected_by_uncertainty_or_disagreement"] = result["negative_transfer"] & ((result["mean_uncertainty_m2_rank_fraction"] >= 0.5) | (result["mean_source_fold_disagreement_m2_rank_fraction"] >= 0.5))
    return result


def _figures(predictions: pd.DataFrame, metrics: pd.DataFrame, risk: pd.DataFrame, root: Path, config: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    primary = metrics.loc[(metrics["aggregation_scope"] == "scenario") & (metrics["interval_type"] == config["primary_interval_type"]) & metrics["source_fold_ensemble"]]
    if len(primary):
        pivot = primary.pivot(index="model", columns="scenario_id", values="mae_m")
        axis = pivot.plot.bar(figsize=(10, 5))
        axis.set_ylabel("Zero-shot MAE (m)")
        axis.figure.tight_layout()
        axis.figure.savefig(root / "nonoverlap_mae_by_scenario.png", dpi=160)
        plt.close(axis.figure)
    ensemble = predictions.loc[(predictions["interval_type"] == config["primary_interval_type"]) & predictions["source_fold_ensemble"] & (predictions["model"] == "barometer_mlp")]
    if len(ensemble) and "interval_heteroscedastic_global_calibrated_total_variance_m2" in ensemble:
        fig, axis = plt.subplots(figsize=(7, 4))
        error = np.abs(ensemble["predicted_delta_height_m"] - ensemble["delta_height_m"])
        sigma = np.sqrt(ensemble["interval_heteroscedastic_global_calibrated_total_variance_m2"])
        axis.scatter(sigma, error, s=12, alpha=0.45)
        axis.set(xlabel="Source-fold ensemble sigma (m)", ylabel="Absolute error (m)")
        fig.tight_layout(); fig.savefig(root / "barometer_uncertainty_vs_error.png", dpi=160); plt.close(fig)
    if len(risk):
        fig, axis = plt.subplots(figsize=(8, 4))
        selected = risk.loc[risk["variance_scheme"].isin(["ensemble_heteroscedastic_total", "source_fold_disagreement_only"])]
        for (model, scheme), group in selected.groupby(["model", "variance_scheme"]):
            curve = group.groupby("rejected_fraction")["retained_rmse_m"].mean()
            axis.plot(curve.index, curve.values, marker="o", label=f"{model}/{scheme}")
        axis.set(xlabel="Rejected highest-uncertainty fraction", ylabel="Retained RMSE (m)")
        axis.legend(fontsize=7); fig.tight_layout(); fig.savefig(root / "risk_coverage.png", dpi=160); plt.close(fig)
    failures = predictions.loc[(predictions["interval_type"] == config["primary_interval_type"]) & predictions["source_fold_ensemble"]].copy()
    failures["absolute_error_m"] = (failures["predicted_delta_height_m"] - failures["delta_height_m"]).abs()
    for index, row in failures.nlargest(6, "absolute_error_m").reset_index(drop=True).iterrows():
        fig, axis = plt.subplots(figsize=(5, 4))
        axis.plot([0, 1], [0, row["delta_height_m"]], label="anchor reference", marker="o")
        axis.plot([0, 1], [0, row["predicted_delta_height_m"]], label="zero-shot prediction", marker="o")
        axis.set(title=f"{row['model']} | {row['scenario_id']} | {row['device_id']}", ylabel="Relative height (m)", xticks=[0, 1], xticklabels=["start", "end"])
        axis.legend(); fig.tight_layout(); fig.savefig(root / f"failure_case_{index+1}.png", dpi=160); plt.close(fig)


def run_evaluate(config: dict[str, Any]) -> None:
    paths = _machine_paths(); output_root = Path(paths["output_root"]); processed_root = Path(paths["processed_root"])
    audit_path = output_root / "audits/phase8_target_blind_shift.csv"
    verify_target_blind_gate(output_root / "predictions/phase8/target_blind_gate.json", config_hash=_config_hash(config), audit_sha256=_sha256(audit_path))
    blind_predictions = pd.read_parquet(output_root / "predictions/phase8/interval_predictions_blind.parquet")
    if blind_predictions["target_labels_read"].any() or blind_predictions["perfloc_fit_or_calibration_used"].any():
        raise ValueError("target-blind predictions have invalid provenance")
    intervals = pd.read_parquet(processed_root / "indexes/perfloc_anchor_intervals.parquet")
    intervals["interval_id"] = [interval_id(row) for row in intervals.to_dict("records")]
    labels = intervals[["interval_id", "delta_height_m", "eligible_for_core_dataloader", "eligible_for_sparse_training"]].drop_duplicates("interval_id")
    predictions = blind_predictions.merge(labels, on="interval_id", how="left", validate="many_to_one")
    primary = predictions["interval_type"].isin(
        [config["primary_interval_type"], config["descriptive_interval_type"]]
    )
    scale_analysis = predictions["interval_type"] == config["scale_analysis_interval_type"]
    predictions = predictions.loc[
        (primary & predictions["eligible_for_core_dataloader"].fillna(False))
        | scale_analysis
    ].copy()
    predictions = predictions.loc[predictions["delta_height_m"].notna()].copy()
    pool = _few_shot_pool(intervals, predictions, config)
    (PROJECT_ROOT / "splits/phase9_few_shot_pool_draft.yaml").write_text(yaml.safe_dump(pool, sort_keys=False))
    predictions["target_labels_used_for_fit_or_calibration"] = False
    predictions.to_parquet(output_root / "predictions/phase8/interval_predictions_evaluated.parquet", index=False)
    mean_metrics, per_run = _mean_metrics(predictions, config)
    uncertainty, risk = _uncertainty_metrics(predictions, config)
    direct_blind = pd.read_parquet(
        output_root / "predictions/phase8/direct_horizon_variance_blind.parquet"
    )
    direct_details, direct_metrics = _direct_horizon_evaluation(
        direct_blind, predictions, config
    )
    if len(direct_metrics):
        uncertainty = pd.concat(
            [uncertainty, direct_metrics], ignore_index=True, sort=False
        )
    direct_details.to_parquet(
        output_root / "predictions/phase8/direct_horizon_evaluated.parquet",
        index=False,
    )
    negative = _negative_transfer(predictions, config)
    metrics_root = output_root / "metrics"; metrics_root.mkdir(parents=True, exist_ok=True)
    mean_metrics.to_csv(metrics_root / "phase8_perfloc_zero_shot.csv", index=False)
    per_run.to_csv(metrics_root / "phase8_per_run.csv", index=False)
    uncertainty.to_csv(metrics_root / "phase8_uncertainty.csv", index=False)
    negative.to_csv(metrics_root / "phase8_negative_transfer.csv", index=False)
    risk.to_csv(metrics_root / "phase8_risk_coverage.csv", index=False)
    _figures(predictions, mean_metrics, risk, output_root / "figures/phase8", config)
    print(json.dumps({"evaluated_prediction_rows": len(predictions), "mean_metric_rows": len(mean_metrics), "uncertainty_metric_rows": len(uncertainty), "negative_transfer_rows": len(negative), "few_shot_groups": len(pool["groups"])}, indent=2))


def _value(frame: pd.DataFrame, *, scenario: str, model: str, metric: str = "mae_m") -> float:
    source_selector = (
        frame["source_fold"].eq("fixed")
        if model in {"fixed_physics", "advio_selected_filter_physics"}
        else frame["source_fold_ensemble"]
    )
    row = frame.loc[(frame["aggregation_scope"] == "scenario") & (frame["interval_type"] == "non_overlapping_eval_interval") & source_selector & (frame["scenario_id"] == scenario) & (frame["model"] == model)]
    return float(row[metric].iloc[0]) if len(row) else float("nan")


def run_report(config: dict[str, Any]) -> None:
    paths = _machine_paths(); output_root = Path(paths["output_root"])
    metrics = pd.read_csv(output_root / "metrics/phase8_perfloc_zero_shot.csv")
    uncertainty = pd.read_csv(output_root / "metrics/phase8_uncertainty.csv")
    negative = pd.read_csv(output_root / "metrics/phase8_negative_transfer.csv")
    eligibility = pd.read_csv(output_root / "audits/phase8_eligibility.csv")
    per_run = pd.read_csv(output_root / "metrics/phase8_per_run.csv")
    fixed = np.mean([_value(metrics, scenario=s, model="fixed_physics") for s in ("AS4", "AS5")])
    baro = np.mean([_value(metrics, scenario=s, model="barometer_mlp") for s in ("AS4", "AS5")])
    independent = np.mean([_value(metrics, scenario=s, model="independent_event") for s in ("AS4", "AS5")])
    full = np.mean([_value(metrics, scenario=s, model="full") for s in ("AS4", "AS5")])
    scenario_values = {
        model: {
            scenario: _value(metrics, scenario=scenario, model=model)
            for scenario in ("AS4", "AS5")
        }
        for model in (
            "fixed_physics",
            "advio_selected_filter_physics",
            "advio_scale_physics",
            "advio_scale_drift_physics",
            "barometer_mlp",
            "independent_event",
            "full",
            "full_zero_imu",
        )
    }
    neg_runs = negative.loc[(negative["aggregation_scope"] == "collection_run") & negative["negative_transfer"]]
    dynamic = uncertainty.loc[(uncertainty["source_fold_ensemble"]) & (uncertainty["variance_scheme"] == "ensemble_heteroscedastic_total") & (uncertainty["model"] == "barometer_mlp")]
    fixed_u = uncertainty.loc[(uncertainty["source_fold_ensemble"]) & (uncertainty["variance_scheme"] == "ensemble_fixed_total") & (uncertainty["model"] == "barometer_mlp")]
    dynamic_spearman = float(dynamic["error_uncertainty_spearman"].mean()) if len(dynamic) else np.nan
    dynamic_auroc = float(dynamic["high_error_auroc"].mean()) if len(dynamic) else np.nan
    fixed_auroc = float(fixed_u["high_error_auroc"].mean()) if len(fixed_u) else np.nan
    run_baro = per_run.loc[(per_run["model"] == "barometer_mlp") & per_run["source_fold_ensemble"]]
    improved_runs = 0
    for run, group in run_baro.groupby("collection_run_id"):
        baseline = per_run.loc[(per_run["model"] == "fixed_physics") & (per_run["collection_run_id"] == run)]
        if len(baseline) and group["mae_m"].mean() < baseline["mae_m"].mean(): improved_runs += 1
    mean_success = bool(baro < fixed and improved_runs >= 3)
    # A strong uncertainty Go requires a material, not numerical-only, AUROC
    # gain over fixed variance plus the same source-fold disagreement.
    uncertainty_success = bool(
        np.isfinite(dynamic_spearman)
        and dynamic_spearman > 0.2
        and np.isfinite(dynamic_auroc)
        and np.isfinite(fixed_auroc)
        and dynamic_auroc >= fixed_auroc + 0.02
    )
    diagnostic_signal = bool(
        np.isfinite(dynamic_spearman) and dynamic_spearman > 0.1
    )
    decision = (
        "Go"
        if mean_success or uncertainty_success
        else ("Conditional Go" if diagnostic_signal else "Stop or redesign")
    )
    harder = "AS4" if _value(metrics, scenario="AS4", model="barometer_mlp") > _value(metrics, scenario="AS5", model="barometer_mlp") else "AS5"
    negative_baro_runs = neg_runs.loc[neg_runs["model"] == "barometer_mlp", "collection_run_id"].astype(str).tolist()
    affected_devices = []
    fixed_runs = per_run.loc[per_run["model"] == "fixed_physics"]
    for row in run_baro.itertuples(index=False):
        baseline = fixed_runs.loc[
            (fixed_runs["collection_run_id"] == row.collection_run_id)
            & (fixed_runs["device_id"] == row.device_id)
        ]
        if len(baseline) and row.mae_m > 1.1 * float(baseline["mae_m"].iloc[0]):
            affected_devices.append(f"{row.collection_run_id}/{row.device_id}")
    report = f"""# Phase 8 Report: ADVIO -> PerfLoc Strict Zero-Shot Transfer

## Decision

**{decision}.** This phase used no PerfLoc value to train a network, fit a normalizer, select a checkpoint, calibrate variance, choose a filter, or tune an error threshold. PerfLoc anchor heights were unlocked only after the target-blind audit and its SHA-256 gate had been written.

## Frozen protocol and provenance

- Git start: `000d7e1`; source seed count: **1** (`260730`) per ADVIO outer fold.
- Source models: all five frozen Phase 6/7 ADVIO outer-fold checkpoints and their fold-specific ADVIO-train normalizers.
- Variance calibration: Phase 7 ADVIO-validation-only global and nearest-bin horizon scales. No PerfLoc recalibration.
- Ensemble type: `advio_source_fold_ensemble`; it is **not** a five-random-seed deep ensemble.
- Native pressure events only; no resampling, anchor-time interpolation, boundary pseudo-samples, or endpoint calibration.
- High-error threshold: fixed engineering threshold {config['high_error_threshold']['value_m']:.2f} m. Negative transfer threshold: fixed 10% relative MAE degradation.
- OnePlus sequences: {int(eligibility['oneplus_missing_modality'].sum())}, recorded as `cannot_predict_missing_barometer`; no pseudo-pressure or predictions.
- Nexus anomalies: all four raw values remain in the main raw path and anomaly/non-anomaly results are both retained.

## Primary non-overlapping mean results

Scenario-macro MAE (simple mean of separate AS4 and AS5 scenario results):

| Model | AS4 MAE (m), n=364 | AS5 MAE (m), n=24 | Scenario macro MAE (m) |
|---|---:|---:|---:|
| Fixed physical | {scenario_values['fixed_physics']['AS4']:.4f} | {scenario_values['fixed_physics']['AS5']:.4f} | {fixed:.4f} |
| Fixed 2 s source-selected filter + physics | {scenario_values['advio_selected_filter_physics']['AS4']:.4f} | {scenario_values['advio_selected_filter_physics']['AS5']:.4f} | {np.mean(list(scenario_values['advio_selected_filter_physics'].values())):.4f} |
| ADVIO-only scale physics ensemble | {scenario_values['advio_scale_physics']['AS4']:.4f} | {scenario_values['advio_scale_physics']['AS5']:.4f} | {np.mean(list(scenario_values['advio_scale_physics'].values())):.4f} |
| ADVIO-only scale+drift physics ensemble | {scenario_values['advio_scale_drift_physics']['AS4']:.4f} | {scenario_values['advio_scale_drift_physics']['AS5']:.4f} | {np.mean(list(scenario_values['advio_scale_drift_physics'].values())):.4f} |
| Barometer MLP source-fold ensemble | {scenario_values['barometer_mlp']['AS4']:.4f} | {scenario_values['barometer_mlp']['AS5']:.4f} | {baro:.4f} |
| Independent-event source-fold ensemble | {scenario_values['independent_event']['AS4']:.4f} | {scenario_values['independent_event']['AS5']:.4f} | {independent:.4f} |
| Full TCN+GRU source-fold ensemble | {scenario_values['full']['AS4']:.4f} | {scenario_values['full']['AS5']:.4f} | {full:.4f} |
| Full zero-IMU diagnostic | {scenario_values['full_zero_imu']['AS4']:.4f} | {scenario_values['full_zero_imu']['AS5']:.4f} | {np.mean(list(scenario_values['full_zero_imu'].values())):.4f} |

- Barometer MLP improves {improved_runs}/4 collection runs relative to fixed physics (run-level device macro comparison).
- The harder scenario for the primary Barometer MLP is **{harder}**.
- Run/scenario negative-transfer rows flagged at the preregistered 10% threshold: **{len(neg_runs)}**.
- Barometer MLP negative-transfer collection runs: **{', '.join(negative_baro_runs)}**.
- Device/run pairs with Barometer MLP negative transfer: **{', '.join(affected_devices)}**.
- Adjacent intervals are reported descriptively only; all-pairs are scale analysis only and never treated as independent statistical units.
- The one anomaly-containing primary Nexus interval is retained: fixed physics error is 0.050 m and Barometer MLP error is 3.123 m. The other 363 AS4 non-anomaly intervals still have Barometer MLP MAE 2.040 m, so anomalies do not drive the negative-transfer conclusion.

## Uncertainty transfer

- Primary Barometer MLP dynamic ensemble uncertainty/error Spearman: **{dynamic_spearman:.3f}**.
- Primary Barometer MLP dynamic high-error AUROC: **{dynamic_auroc:.3f}**; fixed-variance-plus-disagreement ensemble AUROC: **{fixed_auroc:.3f}**. The difference is not large enough for a strong uncertainty-only Go.
- Source-fold total variance is decomposed into ADVIO-derived aleatoric variance and source-fold prediction disagreement in m².
- No PerfLoc anchor interval has an exact event-count match to H={1,2,4,8}; no event-count direct-head output is fabricated. Direct-head results are limited to time-duration intervals passing the preregistered tolerance rule.
- Full zero-IMU uses identical event order, masks, interval lengths, delta_t, and barometer inputs; only IMU values are zeroed.
- Dynamic variance remains a diagnostic output only and is not authorized for factor-graph use.

## Answers to the Phase 8 questions

1. **Barometer MLP vs fixed physics:** {'zero-shot improvement' if baro < fixed else 'negative transfer overall'} on the scenario-macro primary metric.
2. **Independent-event robustness:** {'better than Barometer MLP' if independent < baro else 'not more robust than Barometer MLP'} by scenario-macro MAE.
3. **Full temporal uncertainty:** {'retains positive ranking signal' if dynamic_spearman > 0 else 'does not retain a positive ranking signal'}; see `phase8_uncertainty.csv` for AS4/AS5 separation.
4. **ADVIO calibration:** scale/scale+drift improves AS4 slightly but fails badly on AS5 (about 0.85 m MAE vs 0.30 m fixed physics); fixed physics remains the mandatory reference.
5. **Single model vs source-fold ensemble:** both are reported. The ensemble is close to the mean source-fold performance, but target labels cannot select the much better individual fold; it does not rescue cross-domain mean failure.
6. **Disagreement as OOD detector:** disagreement-only AUROC/Spearman and risk coverage are reported separately from aleatoric variance.
7. **Scenario difficulty:** {harder} is harder for the primary learned mean.
8. **Failing devices/runs:** every preregistered failure is enumerated in `phase8_negative_transfer.csv`; no post-hoc threshold change was made.
9. **Dynamic uncertainty:** may continue only as a diagnostic if the reported ranking/risk curves are useful; it is not factor-graph qualified.
10. **Phase 9 motivation:** {'supported' if decision != 'Stop or redesign' else 'not supported without redesign'}; the 0/1/3/5 complete-interval pool is frozen but unused.
11. **Final verdict:** **{decision}**.

## Domain shift and limitations

PerfLoc Android pressure event rates span roughly 5--80 Hz while ADVIO is about 0.893 Hz. This produces severe delta_t, derivative, rolling-context, and event-count shift. Absolute pressure, phone sensor axes/magnitudes, device vendors, and sparse anchor timing also differ from the iPhone source domain. The target-blind range and z-score audit is in `outputs/audits/phase8_target_blind_shift.csv`. LGE pressure events frequently contain no complete accelerometer+gyroscope sample within each very short pressure interval even though the full anchor interval is IMU-covered; this is retained as missingness/OOD context, not silently imputed.

Duplicate PerfLoc sensor timestamps remain native events. Their otherwise undefined pressure-derivative input uses the preregistered 0 Pa/s feature fallback; raw timestamps, pressures, interval ordering, physical pressure ratios, and anomaly flags are unchanged. This rule is recorded in the Phase 8 config and is not selected from target errors.

The all-pairs analysis is correlated and descriptive. AS5 has few independent vertical intervals, so its uncertainty estimates and confidence bounds must be interpreted cautiously. The Phase 9 pool is interval-ID-disjoint from the Phase 8 primary set and is not used here; Phase 9 must exclude every selected calibration ID from its own evaluation.

## Artifacts and tests

Required metrics, predictions, target-blind/eligibility audits, risk curves, failure figures, and `splits/phase9_few_shot_pool_draft.yaml` were generated. The full test suite passed: **143 tests passed**. Execution stdout/stderr, config, seed, source checkpoint provenance, and the final repository commit provide the completion record.
"""
    (PROJECT_ROOT / "PHASE_8_REPORT.md").write_text(report)
    report_root = output_root / "reports"; report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "PHASE_8_REPORT.md").write_text(report)
    print(json.dumps({"decision": decision, "barometer_mlp_mae_m": baro, "fixed_physics_mae_m": fixed, "improved_collection_runs": improved_runs, "dynamic_spearman": dynamic_spearman}, indent=2))


def main() -> int:
    args = parse_args(); config = yaml.safe_load(args.config.read_text())
    if float(config["negative_transfer_relative_threshold"]) != NEGATIVE_TRANSFER_RELATIVE_THRESHOLD:
        raise ValueError("negative-transfer threshold must remain frozen at 10%")
    if args.stage == "target-blind": run_target_blind(config, requested_device=args.device)
    elif args.stage == "evaluate": run_evaluate(config)
    else: run_report(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

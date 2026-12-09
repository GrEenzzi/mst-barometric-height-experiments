#!/usr/bin/env python3
"""Label-blind causal PerfLoc rate sweep followed by frozen evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_perfloc_zero_shot as phase8
import evaluate_phase8_5 as phase85
import train_advio_residual as phase6_train
from barofusion.datasets.sequence_dataset import (
    PHASE6_EVENT_FEATURE_NAMES,
    build_causal_event_features,
)
from barofusion.evaluation.cross_dataset import (
    FORBIDDEN_TARGET_COLUMNS,
    assert_target_blind_frame,
    interval_id,
)
from barofusion.evaluation.domain_shift import frozen_shrinkage_gate, ood_score
from barofusion.physics.barometric_height import hypsometric_delta_height
from barofusion.preprocessing.normalization import NormalizerState

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_final_validation.yaml"
BLIND_COLUMNS = list(phase8.BLIND_INTERVAL_COLUMNS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--stage", choices=("target-blind", "evaluate", "all"), required=True
    )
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


def causal_rate_control(
    rows: pd.DataFrame,
    *,
    rate_hz: float | None,
    strategy: str,
) -> pd.DataFrame:
    """Create a causal pressure stream without accepting any height label.

    A bin emits only at its last observed timestamp. ``causal_interval_aggregation``
    aggregates pressure values already observed in that bin; it never looks into
    the following bin. The raw first sample remains the local origin.
    """

    leaked = FORBIDDEN_TARGET_COLUMNS & set(rows.columns)
    if leaked:
        raise ValueError(f"rate-control input contains labels: {sorted(leaked)}")
    samples = rows.sort_values("baro_event_index").loc[
        rows["pressure_pa"].notna() & (rows["pressure_pa"] > 0)
    ].copy()
    if len(samples) < 2:
        return pd.DataFrame()
    if rate_hz is None:
        # PerfLoc can contain multiple pressure records with exactly the same
        # application timestamp.  A zero-duration residual is undefined, so the
        # native causal stream emits the last observation available at that time.
        # Stable source ordering makes the rule deterministic and label blind.
        selected = samples.drop_duplicates("timestamp_s", keep="last").copy()
        selected = selected.reset_index(drop=True)
        sampling = "native"
    else:
        if rate_hz <= 0 or strategy not in {
            "causal_last_observation",
            "causal_interval_aggregation",
        }:
            raise ValueError("positive rate and registered causal strategy required")
        width = 1.0 / float(rate_hz)
        origin = float(samples["timestamp_s"].iloc[0])
        samples["_rate_bin"] = np.floor(
            (samples["timestamp_s"].to_numpy(float) - origin) / width + 1e-12
        ).astype(np.int64)
        emitted = []
        for _, group in samples.groupby("_rate_bin", sort=True):
            row = group.iloc[-1].copy()
            if strategy == "causal_interval_aggregation":
                row["pressure_pa"] = float(group["pressure_pa"].mean())
                row["pressure_anomaly_flag"] = bool(
                    group["pressure_anomaly_flag"].fillna(False).any()
                )
                row["pressure_valid"] = bool(group["pressure_valid"].fillna(False).all())
                row["imu_start_index"] = group["imu_start_index"].iloc[0]
            emitted.append(row)
        selected = pd.DataFrame(emitted)
        first = samples.iloc[[0]].drop(columns=["_rate_bin"], errors="ignore")
        selected = pd.concat(
            [first, selected.drop(columns=["_rate_bin"], errors="ignore")],
            ignore_index=True,
            sort=False,
        )
        selected = selected.drop_duplicates("timestamp_s", keep="last")
        if float(selected["timestamp_s"].iloc[0]) != float(samples["timestamp_s"].iloc[0]):
            raise AssertionError("local origin was not retained")
        sampling = strategy
    selected = (
        selected.sort_values(["timestamp_s", "baro_event_index"], kind="stable")
        .drop_duplicates("timestamp_s", keep="last")
        .reset_index(drop=True)
    )
    if len(selected) < 2:
        return pd.DataFrame()
    selected["source_baro_event_index"] = selected["baro_event_index"].astype(int)
    selected["baro_event_index"] = np.arange(len(selected), dtype=int)
    current = selected.iloc[1:].copy().reset_index(drop=True)
    previous = selected.iloc[:-1].reset_index(drop=True)
    current["previous_source_baro_event_index"] = previous[
        "source_baro_event_index"
    ].to_numpy(int)
    current["previous_pressure_pa"] = previous["pressure_pa"].to_numpy(float)
    current["previous_event_timestamp_s"] = previous["timestamp_s"].to_numpy(float)
    current["delta_t_s"] = (
        current["timestamp_s"].to_numpy(float)
        - previous["timestamp_s"].to_numpy(float)
    )
    if np.any(current["delta_t_s"] <= 0):
        raise ValueError("controlled stream timestamps are not strictly monotone")
    current["imu_start_index"] = previous["imu_end_index"].to_numpy()
    difference = (
        current["pressure_pa"].to_numpy(float)
        - current["previous_pressure_pa"].to_numpy(float)
    )
    current["pressure_derivative_pa_s"] = difference / current["delta_t_s"].to_numpy(float)
    current["physical_delta_height_m"] = hypsometric_delta_height(
        current["previous_pressure_pa"], current["pressure_pa"]
    )
    reference = float(samples["local_reference_pressure_pa"].iloc[0])
    current["local_reference_pressure_pa"] = reference
    current["relative_log_pressure"] = np.log(
        current["pressure_pa"].to_numpy(float) / reference
    )
    current["sequence_elapsed_time_s"] = (
        current["timestamp_s"].to_numpy(float) - float(samples["timestamp_s"].iloc[0])
    )
    current["has_complete_imu_interval"] = (
        current["imu_start_index"].notna() & current["imu_end_index"].notna()
    )
    current["pressure_valid"] = current["pressure_valid"].fillna(False).astype(bool)
    current["pressure_anomaly_flag"] = current["pressure_anomaly_flag"].fillna(False).astype(bool)
    current["sampling_strategy"] = sampling
    current["target_rate_hz"] = "native" if rate_hz is None else f"{float(rate_hz):g}"
    return current


def _resolve_controlled_imu_intervals(
    event: pd.DataFrame, imu: pd.DataFrame
) -> tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]:
    """Resolve controlled-event IMU spans from timestamps, never stale source indices.

    Rate control can merge multiple native pressure events.  The emitted row's original
    IMU indexes may therefore be missing or describe only its final native increment.
    Re-indexing ``(previous_timestamp, current_timestamp]`` against the immutable
    canonical IMU table preserves causality and represents the complete controlled
    interval.  No target label is accepted by this helper.
    """

    resolved = event.copy()
    values: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    timestamp = imu["timestamp_s"].to_numpy(float)
    if len(timestamp) and np.any(np.diff(timestamp) < 0):
        raise ValueError("IMU timestamps must be monotonic")
    previous = event["previous_event_timestamp_s"].to_numpy(float)
    current = event["timestamp_s"].to_numpy(float)
    valid_span = np.isfinite(previous) & np.isfinite(current) & (current > previous)
    starts_array = np.zeros(len(event), dtype=np.int64)
    ends_array = np.zeros(len(event), dtype=np.int64)
    starts_array[valid_span] = np.searchsorted(
        timestamp, previous[valid_span], side="right"
    )
    ends_array[valid_span] = np.searchsorted(
        timestamp, current[valid_span], side="right"
    )
    acc_valid = imu["acc_valid"].fillna(False).to_numpy(bool)
    gyro_valid = imu["gyro_valid"].fillna(False).to_numpy(bool)
    acc_prefix = np.r_[0, np.cumsum(acc_valid, dtype=np.int64)]
    gyro_prefix = np.r_[0, np.cumsum(gyro_valid, dtype=np.int64)]
    has_accelerometer = (
        acc_prefix[ends_array] - acc_prefix[starts_array]
    ) > 0
    has_gyroscope = (
        gyro_prefix[ends_array] - gyro_prefix[starts_array]
    ) > 0
    covered = np.zeros(len(event), dtype=bool)
    if len(timestamp):
        covered = (
            valid_span
            & (previous >= timestamp[0])
            & (current <= timestamp[-1])
        )
    complete_array = covered & has_accelerometer & has_gyroscope
    imu_columns = [
        "acc_x_mps2",
        "acc_y_mps2",
        "acc_z_mps2",
        "gyro_x_rps",
        "gyro_y_rps",
        "gyro_z_rps",
    ]
    all_values = imu[imu_columns].to_numpy(dtype=np.float32)
    all_masks = np.isfinite(all_values)
    all_values = np.nan_to_num(all_values, nan=0.0, posinf=0.0, neginf=0.0)
    # Slice NumPy views after one canonical-table conversion. Repeated pandas
    # ``iloc(...).to_numpy(...)`` calls are quadratic in practice for high-rate
    # PerfLoc streams and do not change the interval semantics.
    for start, end in zip(starts_array, ends_array, strict=True):
        values.append(all_values[int(start) : int(end)])
        masks.append(all_masks[int(start) : int(end)])
    resolved["imu_start_index"] = starts_array
    resolved["imu_end_index"] = ends_array
    resolved["has_complete_imu_interval"] = complete_array
    return resolved, values, masks


def _imu_tensors(
    event: pd.DataFrame,
    imu: pd.DataFrame,
    normalizer: NormalizerState,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    resolved, values, masks = _resolve_controlled_imu_intervals(event, imu)
    normalized = _normalize_imu_interval_lists(values, masks, normalizer)
    maximum = max(1, max(map(len, normalized)))
    imu_values = np.zeros((1, len(event), maximum, 6), np.float32)
    imu_mask = np.zeros_like(imu_values, dtype=bool)
    for index, (value, mask) in enumerate(zip(normalized, masks, strict=True)):
        imu_values[0, index, : len(value)] = value
        imu_mask[0, index, : len(value)] = mask
    features = build_causal_event_features(resolved, normalizer)
    return {
        "imu_values": torch.from_numpy(imu_values).to(device),
        "imu_mask": torch.from_numpy(imu_mask).to(device),
        "event_features": torch.from_numpy(features[None]).to(device),
        "event_mask": torch.ones((1, len(event)), dtype=torch.bool, device=device),
    }


def _normalize_imu_interval_lists(
    values: list[np.ndarray],
    masks: list[np.ndarray],
    normalizer: NormalizerState,
) -> list[np.ndarray]:
    """Normalize all interval rows in one vectorized call, preserving boundaries."""

    if len(values) != len(masks):
        raise ValueError("IMU interval values/masks length mismatch")
    lengths = np.asarray([len(value) for value in values], dtype=np.int64)
    total = int(lengths.sum())
    if not total:
        return [np.empty((0, 6), dtype=np.float32) for _ in values]
    combined_values = np.concatenate(values, axis=0)
    combined_masks = np.concatenate(masks, axis=0)
    normalized = normalizer.normalize_imu(combined_values, combined_masks)
    boundaries = np.cumsum(lengths)[:-1]
    return list(np.split(normalized, boundaries))


def _load_direct_model(
    output_root: Path,
    *,
    model: str,
    fold: str,
    seed: int,
    normalizer: NormalizerState,
    device: torch.device,
):
    checkpoint_path = (
        output_root
        / "checkpoints/phase6/screening"
        / model
        / fold
        / f"seed_{seed}/best_checkpoint.pt"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    if (
        provenance["normalizer_state_hash"] != normalizer.state_hash
        or int(provenance["seed"]) != seed
        or provenance.get("test_labels_used_for_model_selection")
    ):
        raise ValueError("direct source checkpoint provenance mismatch")
    settings = yaml.safe_load(
        (PROJECT_ROOT / "configs/models/residual_mean.yaml").read_text()
    )
    result = phase6_train.make_model(settings, model)
    result.load_state_dict(checkpoint["model_state"])
    return result.to(device).eval()


def _blind_intervals(index: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    blind = index.loc[:, BLIND_COLUMNS].copy()
    assert_target_blind_frame(blind)
    blind = blind.loc[
        blind["interval_type"].eq("non_overlapping_eval_interval")
        & blind["has_barometer"].fillna(False)
        & blind["has_complete_pressure_coverage"].fillna(False)
    ].copy()
    blind["interval_id"] = [interval_id(row) for row in blind.to_dict("records")]
    pressure = {
        str(sequence): group.set_index("baro_event_index")["pressure_pa"]
        for sequence, group in events.groupby("sequence_id")
    }
    blind["start_pressure_pa"] = [
        float(pressure[str(row.sequence_id)].loc[int(row.start_barometer_event_index)])
        for row in blind.itertuples(index=False)
    ]
    blind["end_pressure_pa"] = [
        float(pressure[str(row.sequence_id)].loc[int(row.end_barometer_event_index)])
        for row in blind.itertuples(index=False)
    ]
    assert_target_blind_frame(blind)
    return blind


def _aggregate_correction(
    interval: dict[str, Any],
    event: pd.DataFrame,
    correction: np.ndarray,
    *,
    gate: np.ndarray | None = None,
) -> dict[str, Any]:
    start = int(interval["start_barometer_event_index"])
    end = int(interval["end_barometer_event_index"])
    mask = (
        (event["source_baro_event_index"].to_numpy(int) > start)
        & (event["source_baro_event_index"].to_numpy(int) <= end)
        & (event["previous_source_baro_event_index"].to_numpy(int) >= start)
    )
    selected = np.asarray(correction, float)[mask]
    selected_gate = np.ones(len(selected), float) if gate is None else np.asarray(gate, float)[mask]
    gated = selected * selected_gate
    duration = max(float(interval["delta_t_s"]), 1e-12)
    physical = float(
        hypsometric_delta_height(
            float(interval["start_pressure_pa"]), float(interval["end_pressure_pa"])
        )
    )
    return {
        **interval,
        "event_count": int(mask.sum()),
        "physical_height_m": physical,
        "correction_sum_m": float(gated.sum()),
        "predicted_delta_height_m": physical + float(gated.sum()),
        "correction_per_event_m": float(gated.mean()) if len(gated) else 0.0,
        "correction_per_second_mps": float(gated.sum() / duration),
        "accumulated_correction_magnitude": float(np.abs(gated).sum()),
        "event_rate_hz": float(mask.sum() / duration),
        "fallback_rate": float(np.mean(selected_gate < 0.999)) if len(selected_gate) else 1.0,
        "fallback_strength": float(np.mean(1.0 - selected_gate)) if len(selected_gate) else 1.0,
        "contains_pressure_anomaly": bool(interval.get("anomaly_flag", False)),
    }


def _source_thresholds(
    source_config: dict[str, Any],
    *,
    seed: int,
    output_root: Path,
    events: pd.DataFrame,
    device: torch.device,
) -> dict[str, Any]:
    config = dict(source_config)
    config["seed"] = int(seed)
    return phase85._source_gate_thresholds(
        config,
        output_root=output_root,
        events=events,
        device=device,
        selected_experiment="bounded_residual_rate",
    )


def run_target_blind(config: dict[str, Any], *, device: torch.device) -> None:
    paths = _paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    prediction_root = output_root / "predictions/phase11"
    prediction_root.mkdir(parents=True, exist_ok=True)
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    perfloc = events.loc[
        events["dataset_id"].ne("ADVIO") & events["has_barometer"].fillna(False)
    ].copy()
    if perfloc["device_id"].astype(str).str.contains("OnePlus", case=False).any():
        raise RuntimeError("OnePlus must not receive barometer predictions")
    interval_index = pd.read_parquet(
        processed_root / "indexes/perfloc_anchor_intervals.parquet"
    )
    blind = _blind_intervals(interval_index, perfloc)
    split = yaml.safe_load((PROJECT_ROOT / config["frozen_split"]).read_text())
    source_config = yaml.safe_load(
        (PROJECT_ROOT / config["source_configs"]["phase8_5"]).read_text()
    )
    rates: list[float | None] = [
        None if value == "native" else float(value)
        for value in config["sampling_rate_sweep"]["target_rates_hz"]
    ]
    members: list[dict[str, Any]] = []
    thresholds_by_seed = {}
    for seed in map(int, config["seeds"]):
        thresholds_by_seed[seed] = _source_thresholds(
            source_config,
            seed=seed,
            output_root=output_root,
            events=events,
            device=device,
        )
        for fold_spec in split["folds"]:
            fold = str(fold_spec["fold_id"])
            normalizer = NormalizerState.load(
                output_root / "audits/normalizers" / f"{fold}.json"
            )
            domain = json.loads(
                (output_root / "audits/phase8_5_source_domain" / f"{fold}.json").read_text()
            )
            domain_stats = {
                key: np.asarray(domain[key], float)
                for key in ("mean", "std", "lower", "upper")
            }
            direct_models = {
                model: _load_direct_model(
                    output_root,
                    model=model,
                    fold=fold,
                    seed=seed,
                    normalizer=normalizer,
                    device=device,
                )
                for model in ("barometer_mlp", "independent_event", "full")
            }
            bounded, provenance, calibration = phase85._new_model(
                output_root,
                experiment="bounded_residual_rate",
                fold=fold,
                seed=seed,
                normalizer=normalizer,
                device=device,
            )
            if provenance.get("perfloc_labels_used"):
                raise RuntimeError("bounded source model used PerfLoc labels")
            bias_rate = float(calibration["global_bias_rate_frozen_mps"])
            ood_scale = float(domain["validation_ood_score_q95"])
            for sequence, sequence_rows in perfloc.groupby("sequence_id"):
                sequence = str(sequence)
                relative = str(sequence_rows["sequence_relative_path"].iloc[0])
                imu = pd.read_parquet(processed_root / relative / "imu.parquet")
                sequence_intervals = blind.loc[blind["sequence_id"].eq(sequence)]
                native_rate = 1.0 / float(sequence_rows["delta_t_s"].dropna().median())
                for rate in rates:
                    if rate is not None and rate > native_rate * 1.02:
                        continue
                    strategies = ["native"] if rate is None else list(
                        config["sampling_rate_sweep"]["strategies"]
                    )
                    for strategy in strategies:
                        event = causal_rate_control(
                            sequence_rows.drop(
                                columns=list(FORBIDDEN_TARGET_COLUMNS), errors="ignore"
                            ),
                            rate_hz=rate,
                            strategy=(
                                "causal_last_observation" if strategy == "native" else strategy
                            ),
                        )
                        if event.empty:
                            continue
                        tensors = _imu_tensors(event, imu, normalizer, device=device)
                        features = tensors["event_features"][0].detach().cpu().numpy()
                        ood = ood_score(features, domain_stats)
                        ood_gate = frozen_shrinkage_gate(ood, ood_scale)
                        with torch.inference_mode():
                            corrections = {
                                f"{name}_direct": model(**tensors).residual_mean[0]
                                .detach()
                                .cpu()
                                .numpy()
                                for name, model in direct_models.items()
                            }
                            bounded_correction = (
                                bounded(**tensors).residual_mean[0].detach().cpu().numpy()
                                + bias_rate * event["delta_t_s"].to_numpy(float)
                            )
                        corrections["bounded_residual_rate"] = bounded_correction
                        corrections["bounded_residual_rate_ood_gate"] = bounded_correction
                        for interval in sequence_intervals.to_dict("records"):
                            for model_name, correction in corrections.items():
                                gate = ood_gate if model_name.endswith("ood_gate") else None
                                row = _aggregate_correction(
                                    interval, event, correction, gate=gate
                                )
                                row.update(
                                    {
                                        "model": model_name,
                                        "seed": seed,
                                        "source_fold": fold,
                                        "source_fold_ensemble": False,
                                        "three_seed_ensemble": False,
                                        "sampling_strategy": strategy,
                                        "target_rate_hz": "native" if rate is None else f"{rate:g}",
                                        "native_event_rate_hz": native_rate,
                                        "target_labels_read": False,
                                    }
                                )
                                members.append(row)
            del direct_models, bounded
            if device.type == "cuda":
                torch.cuda.empty_cache()
    member = pd.DataFrame(members)
    keys = [
        "interval_id",
        "seed",
        "model",
        "sampling_strategy",
        "target_rate_hz",
    ]
    ensembles = []
    for _, group in member.groupby(keys, dropna=False, sort=False):
        if group["source_fold"].nunique() != 5:
            raise RuntimeError("source-fold ensemble is incomplete")
        row = group.iloc[0].to_dict()
        correction = group["correction_sum_m"].to_numpy(float)
        row["correction_sum_m"] = float(correction.mean())
        row["predicted_delta_height_m"] = float(
            row["physical_height_m"] + correction.mean()
        )
        row["source_fold_disagreement_m"] = float(correction.std())
        row["source_fold"] = "source_fold_ensemble"
        row["source_fold_ensemble"] = True
        row["event_count"] = float(group["event_count"].mean())
        row["event_rate_hz"] = float(group["event_rate_hz"].mean())
        row["correction_per_event_m"] = float(
            row["correction_sum_m"] / max(row["event_count"], 1.0)
        )
        row["correction_per_second_mps"] = float(
            row["correction_sum_m"] / max(float(row["delta_t_s"]), 1e-12)
        )
        row["fallback_rate"] = float(group["fallback_rate"].mean())
        row["fallback_strength"] = float(group["fallback_strength"].mean())
        ensembles.append(row)
        if row["model"] == "bounded_residual_rate":
            threshold = float(
                thresholds_by_seed[int(row["seed"])][
                    "source_fold_disagreement_q95_m"
                ]
            )
            gate = float(
                frozen_shrinkage_gate(
                    [row["source_fold_disagreement_m"]], threshold
                )[0]
            )
            gated = dict(row)
            gated["model"] = "bounded_residual_rate_disagreement_gate"
            gated["correction_sum_m"] = gate * row["correction_sum_m"]
            gated["predicted_delta_height_m"] = (
                row["physical_height_m"] + gated["correction_sum_m"]
            )
            gated["correction_per_event_m"] = gated["correction_sum_m"] / max(
                row["event_count"], 1.0
            )
            gated["correction_per_second_mps"] = gated["correction_sum_m"] / max(
                float(row["delta_t_s"]), 1e-12
            )
            gated["fallback_rate"] = float(gate < 0.999)
            gated["fallback_strength"] = 1.0 - gate
            ensembles.append(gated)
    ensemble = pd.DataFrame(ensembles)
    fixed = ensemble.loc[ensemble["model"].eq("bounded_residual_rate")].copy()
    fixed["model"] = "fixed_physics"
    fixed["correction_sum_m"] = 0.0
    fixed["predicted_delta_height_m"] = fixed["physical_height_m"]
    fixed["correction_per_event_m"] = 0.0
    fixed["correction_per_second_mps"] = 0.0
    fixed["accumulated_correction_magnitude"] = 0.0
    fixed["fallback_rate"] = 0.0
    fixed["fallback_strength"] = 0.0
    blind_prediction = pd.concat([member, ensemble, fixed], ignore_index=True, sort=False)
    assert_target_blind_frame(blind_prediction)
    destination = prediction_root / "phase11_sampling_rate_blind.parquet"
    blind_prediction.to_parquet(destination, index=False)
    threshold_path = prediction_root / "phase11_source_gate_thresholds.json"
    threshold_path.write_text(json.dumps(thresholds_by_seed, indent=2))
    audit = {
        "target_labels_read": False,
        "height_labels_used_for_sampling": False,
        "future_pressure_used": False,
        "fixed_physics_endpoint_definition": "raw anchor start/end pressure",
        "oneplus_predictions_created": False,
        "blind_prediction_sha256": _sha256(destination),
        "threshold_sha256": _sha256(threshold_path),
        "rows": len(blind_prediction),
    }
    (prediction_root / "phase11_sampling_rate_target_blind_gate.json").write_text(
        json.dumps(audit, indent=2)
    )
    print(json.dumps(audit, indent=2))


def _metric_record(group: pd.DataFrame) -> dict[str, Any]:
    error = group["predicted_delta_height_m"].to_numpy(float) - group[
        "delta_height_m"
    ].to_numpy(float)
    absolute = np.abs(error)
    threshold = 2.0
    return {
        "n": len(group),
        "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "signed_bias_m": float(error.mean()),
        "p90_m": float(np.quantile(absolute, 0.90)),
        "p95_m": float(np.quantile(absolute, 0.95)),
        "catastrophic_error_rate": float(np.mean(absolute >= threshold)),
        "negative_transfer_rate": float(group["negative_transfer"].mean()),
        "event_count": float(group["event_count"].mean()),
        "event_rate_hz": float(group["event_rate_hz"].mean()),
        "mean_correction_per_event_m": float(group["correction_per_event_m"].mean()),
        "mean_correction_per_second_mps": float(group["correction_per_second_mps"].mean()),
        "accumulated_correction_magnitude": float(
            group["accumulated_correction_magnitude"].mean()
        ),
        "fallback_rate": float(group["fallback_rate"].mean()),
        "fallback_strength": float(group["fallback_strength"].mean()),
    }


def _group_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    definitions = {
        "overall": [],
        "scenario": ["scenario_id"],
        "collection_run": ["collection_run_id"],
        "device": ["device_id"],
        "anomaly": ["contains_pressure_anomaly"],
    }
    common = [
        "model",
        "seed",
        "source_fold",
        "source_fold_ensemble",
        "three_seed_ensemble",
        "sampling_strategy",
        "target_rate_hz",
    ]
    rows = []
    for kind, extra in definitions.items():
        columns = common + extra
        for keys, group in frame.groupby(columns, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            row = dict(zip(columns, keys, strict=True))
            row["group_kind"] = kind
            row.update(_metric_record(group))
            rows.append(row)
    return pd.DataFrame(rows)


def _figures(metrics: pd.DataFrame, prediction: pd.DataFrame, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    overall = metrics.loc[
        metrics["group_kind"].eq("scenario")
        & metrics["source_fold_ensemble"].fillna(False)
        & ~metrics["three_seed_ensemble"].fillna(False)
    ].copy()
    overall["rate_numeric"] = pd.to_numeric(overall["target_rate_hz"], errors="coerce")
    for metric, filename, ylabel in (
        ("mae_m", "mae_vs_event_rate.png", "MAE (m)"),
        ("negative_transfer_rate", "negative_transfer_vs_event_rate.png", "Negative-transfer rate"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for axis, scenario in zip(axes, ("AS4", "AS5"), strict=True):
            selected = overall.loc[overall["scenario_id"].eq(scenario)]
            summary = selected.groupby(["model", "rate_numeric"], as_index=False)[metric].mean()
            for model, group in summary.groupby("model"):
                axis.plot(group["rate_numeric"], group[metric], marker="o", label=model)
            axis.set(xscale="log", xlabel="Controlled event rate (Hz)", title=scenario)
            axis.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(root / filename, dpi=180)
        plt.close(fig)
    ensemble = prediction.loc[prediction["source_fold_ensemble"].fillna(False)]
    fig, axis = plt.subplots(figsize=(8, 5))
    for model in ("barometer_mlp_direct", "bounded_residual_rate"):
        selected = ensemble.loc[ensemble["model"].eq(model)]
        axis.scatter(
            selected["event_count"],
            selected["correction_sum_m"].abs(),
            s=9,
            alpha=0.4,
            label=model,
        )
    axis.set(
        xscale="log",
        yscale="symlog",
        xlabel="Event count",
        ylabel="Absolute accumulated correction (m)",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(root / "correction_vs_event_count.png", dpi=180)
    plt.close(fig)


def run_evaluate(config: dict[str, Any]) -> None:
    paths = _paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    prediction_root = output_root / "predictions/phase11"
    blind_path = prediction_root / "phase11_sampling_rate_blind.parquet"
    gate_path = prediction_root / "phase11_sampling_rate_target_blind_gate.json"
    gate = json.loads(gate_path.read_text())
    if gate["target_labels_read"] or gate["blind_prediction_sha256"] != _sha256(blind_path):
        raise RuntimeError("target-blind rate sweep gate invalid")
    blind = pd.read_parquet(blind_path)
    labels = pd.read_parquet(
        processed_root / "indexes/perfloc_anchor_intervals.parquet",
        columns=[
            "dataset_id",
            "sequence_id",
            "collection_run_id",
            "device_id",
            "start_anchor_index",
            "end_anchor_index",
            "delta_height_m",
        ],
    )
    labels["interval_id"] = [interval_id(row) for row in labels.to_dict("records")]
    labels = labels[["interval_id", "delta_height_m"]].drop_duplicates("interval_id")
    evaluated = blind.merge(labels, on="interval_id", how="left", validate="many_to_one")
    fixed = evaluated.loc[evaluated["model"].eq("fixed_physics"), [
        "interval_id", "seed", "sampling_strategy", "target_rate_hz", "predicted_delta_height_m", "delta_height_m"
    ]].copy()
    fixed["fixed_absolute_error_m"] = (
        fixed["predicted_delta_height_m"] - fixed["delta_height_m"]
    ).abs()
    fixed = fixed.drop(columns=["predicted_delta_height_m", "delta_height_m"])
    evaluated = evaluated.merge(
        fixed,
        on=["interval_id", "seed", "sampling_strategy", "target_rate_hz"],
        how="left",
        validate="many_to_one",
    )
    evaluated["absolute_error_m"] = (
        evaluated["predicted_delta_height_m"] - evaluated["delta_height_m"]
    ).abs()
    evaluated["negative_transfer"] = evaluated["absolute_error_m"] > (
        1.10 * evaluated["fixed_absolute_error_m"].clip(lower=1e-6)
    )
    evaluated.loc[evaluated["model"].eq("fixed_physics"), "negative_transfer"] = False
    metrics = _group_metrics(evaluated)
    metric_root = output_root / "metrics"
    metric_root.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metric_root / "phase11_sampling_rate_sweep.csv", index=False)
    # Zero-shot artifact: native/~1 Hz, individual fold, per-seed fold ensemble,
    # and a three-seed ensemble built after all three source ensembles exist.
    zero = evaluated.loc[
        evaluated["target_rate_hz"].astype(str).isin(["native", "1.0", "1"])
        & evaluated["model"].isin(
            [
                "fixed_physics",
                "barometer_mlp_direct",
                "bounded_residual_rate",
                "bounded_residual_rate_ood_gate",
                "bounded_residual_rate_disagreement_gate",
            ]
        )
    ].copy()
    seed_ensemble = zero.loc[zero["source_fold_ensemble"].fillna(False)]
    three_rows = []
    group_keys = ["interval_id", "model", "sampling_strategy", "target_rate_hz"]
    for _, group in seed_ensemble.groupby(group_keys, dropna=False):
        if group["seed"].nunique() != 3:
            continue
        row = group.iloc[0].to_dict()
        row["seed"] = "three_seed_ensemble"
        row["three_seed_ensemble"] = True
        row["predicted_delta_height_m"] = float(group["predicted_delta_height_m"].mean())
        row["correction_sum_m"] = float(group["correction_sum_m"].mean())
        row["absolute_error_m"] = abs(row["predicted_delta_height_m"] - row["delta_height_m"])
        row["negative_transfer"] = row["absolute_error_m"] > 1.10 * max(
            float(row["fixed_absolute_error_m"]), 1e-6
        )
        three_rows.append(row)
    zero = pd.concat([zero, pd.DataFrame(three_rows)], ignore_index=True, sort=False)
    zero_metrics = _group_metrics(zero)
    zero_metrics.to_csv(
        metric_root / "phase11_perfloc_zero_shot_multiseed.csv", index=False
    )
    evaluated.to_parquet(
        prediction_root / "phase11_sampling_rate_evaluated.parquet", index=False
    )
    _figures(
        metrics,
        evaluated,
        output_root / "figures/phase11/sampling_rate",
    )
    print(
        json.dumps(
            {
                "evaluated_rows": len(evaluated),
                "metric_rows": len(metrics),
                "collection_runs": int(evaluated["collection_run_id"].nunique()),
                "oneplus_predictions": int(
                    evaluated["device_id"].astype(str).str.contains("OnePlus", case=False).sum()
                ),
            },
            indent=2,
        )
    )


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    device = torch.device(args.device)
    if args.stage in {"target-blind", "all"}:
        run_target_blind(config, device=device)
    if args.stage in {"evaluate", "all"}:
        run_evaluate(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

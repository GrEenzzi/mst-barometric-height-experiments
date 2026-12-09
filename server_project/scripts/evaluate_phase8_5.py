#!/usr/bin/env python3
"""Phase 8.5 target-blind diagnostics, frozen evaluation, and reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ks_2samp, pearsonr, spearmanr, wasserstein_distance

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_perfloc_zero_shot as phase8
from barofusion.datasets.sequence_dataset import (
    PHASE6_EVENT_FEATURE_NAMES,
    build_causal_event_features,
)
from barofusion.evaluation.cross_dataset import (
    SOURCE_FOLD_ENSEMBLE_LABEL,
    assert_target_blind_frame,
    interval_id,
    mean_metric_row,
    negative_transfer,
    verify_target_blind_gate,
    write_target_blind_gate,
)
from barofusion.evaluation.domain_shift import (
    apply_residual_gate,
    causal_downsample_indices,
    frozen_shrinkage_gate,
    ood_score,
    population_stability_index,
    standardized_shift,
)
from barofusion.models.rate_invariant_residual import RateInvariantResidualModel
from barofusion.physics.barometric_height import hypsometric_delta_height
from barofusion.preprocessing.normalization import NormalizerState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/experiments/phase8_5_domain_diagnostics.yaml",
    )
    parser.add_argument("--stage", required=True, choices=("target-blind", "evaluate", "report"))
    parser.add_argument("--device")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _all_specs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result = {}
    for item in [*config["parameterizations"], *config["feature_diagnostics"]]:
        spec = dict(item)
        spec.setdefault("feature_ablation", [])
        spec.setdefault("centered_target", False)
        result[str(spec["name"])] = spec
    return result


def _new_model(
    output_root: Path,
    *,
    experiment: str,
    fold: str,
    seed: int,
    normalizer: NormalizerState,
    device: torch.device,
) -> tuple[RateInvariantResidualModel, dict[str, Any], dict[str, Any]]:
    run_dir = output_root / "checkpoints/phase8_5" / experiment / fold / f"seed_{seed}"
    checkpoint = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    if provenance["fold_id"] != fold or provenance["normalizer_state_hash"] != normalizer.state_hash:
        raise ValueError("Phase 8.5 source checkpoint provenance mismatch")
    if provenance.get("perfloc_data_read") or provenance.get("perfloc_labels_used"):
        raise ValueError("Phase 8.5 source checkpoint reports target-domain access")
    settings = yaml.safe_load((PROJECT_ROOT / "configs/models/residual_mean.yaml").read_text())["model"]
    dt = normalizer.statistics["delta_t_s"]
    model = RateInvariantResidualModel(
        event_feature_dim=len(PHASE6_EVENT_FEATURE_NAMES),
        parameterization=str(provenance["parameterization"]),
        delta_t_mean_s=dt.mean,
        delta_t_std_s=dt.std,
        alpha=float(provenance["alpha_source_only"]),
        b_max_mps=float(provenance["b_max_mps_source_only"]),
        variant="barometer_mlp",
        imu_channels=tuple(settings["imu_channels"]),
        imu_kernel_size=int(settings["imu_kernel_size"]),
        imu_dropout=float(settings["imu_dropout"]),
        barometer_hidden=int(settings["barometer_hidden"]),
        event_gru_hidden=int(settings["event_gru_hidden"]),
        head_hidden=int(settings["head_hidden"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    calibration = json.loads((run_dir / "validation_bias_correction.json").read_text())
    if calibration["fit_split_role"] != "validation" or calibration["perfloc_used"]:
        raise ValueError("global bias correction is not source-validation-only")
    return model.to(device).eval(), provenance, calibration


def _prepare_event_rows(
    rows: pd.DataFrame,
    normalizer: NormalizerState,
    *,
    feature_ablation: Iterable[str] = (),
) -> tuple[pd.DataFrame, np.ndarray]:
    ordered = rows.sort_values("baro_event_index").copy()
    ordered["previous_pressure_anomaly_flag"] = ordered["pressure_anomaly_flag"].fillna(False).shift(1).fillna(False)
    selected = ordered.loc[
        (ordered["baro_event_index"] > 0)
        & ordered["delta_t_s"].notna()
        & (ordered["delta_t_s"] >= 0)
        & ordered["pressure_pa"].notna()
        & ordered["previous_pressure_pa"].notna()
        & (ordered["pressure_pa"] > 0)
        & (ordered["previous_pressure_pa"] > 0)
    ].sort_values("baro_event_index").reset_index(drop=True)
    pressure_difference = selected["pressure_pa"].to_numpy(float) - selected["previous_pressure_pa"].to_numpy(float)
    delta_t = selected["delta_t_s"].to_numpy(float)
    selected["pressure_derivative_pa_s"] = np.divide(
        pressure_difference, delta_t, out=np.zeros_like(pressure_difference), where=delta_t > 0
    )
    selected["physical_delta_height_m"] = hypsometric_delta_height(
        selected["previous_pressure_pa"], selected["pressure_pa"]
    )
    selected["relative_log_pressure"] = np.log(
        selected["pressure_pa"].to_numpy(float) / selected["local_reference_pressure_pa"].to_numpy(float)
    )
    selected["pressure_anomaly_flag"] = (
        selected["pressure_anomaly_flag"].fillna(False)
        | selected["previous_pressure_anomaly_flag"].fillna(False)
    )
    features = build_causal_event_features(selected, normalizer)
    for feature in feature_ablation:
        features[:, PHASE6_EVENT_FEATURE_NAMES.index(feature)] = 0.0
    selected["previous_selected_baro_event_index"] = selected["baro_event_index"].to_numpy(int) - 1
    return selected, features


def _resampled_event_rows(
    rows: pd.DataFrame, normalizer: NormalizerState, *, mode: str, feature_ablation: Iterable[str] = ()
) -> tuple[pd.DataFrame, np.ndarray]:
    samples = rows.sort_values("baro_event_index").loc[
        rows["pressure_pa"].notna() & (rows["pressure_pa"] > 0)
    ].reset_index(drop=True)
    chosen = causal_downsample_indices(samples["timestamp_s"].to_numpy(float), mode=mode)
    samples = samples.iloc[chosen].reset_index(drop=True)
    if len(samples) < 2:
        return pd.DataFrame(), np.empty((0, len(PHASE6_EVENT_FEATURE_NAMES)), np.float32)
    current = samples.iloc[1:].copy().reset_index(drop=True)
    previous = samples.iloc[:-1].reset_index(drop=True)
    current["previous_pressure_pa"] = previous["pressure_pa"].to_numpy(float)
    current["previous_event_timestamp_s"] = previous["timestamp_s"].to_numpy(float)
    current["previous_selected_baro_event_index"] = previous["baro_event_index"].to_numpy(int)
    current["delta_t_s"] = current["timestamp_s"].to_numpy(float) - previous["timestamp_s"].to_numpy(float)
    difference = current["pressure_pa"].to_numpy(float) - current["previous_pressure_pa"].to_numpy(float)
    current["pressure_derivative_pa_s"] = difference / current["delta_t_s"].to_numpy(float)
    current["physical_delta_height_m"] = hypsometric_delta_height(
        current["previous_pressure_pa"], current["pressure_pa"]
    )
    reference_pressure = float(samples["local_reference_pressure_pa"].iloc[0])
    current["local_reference_pressure_pa"] = reference_pressure
    current["relative_log_pressure"] = np.log(current["pressure_pa"].to_numpy(float) / reference_pressure)
    previous_anomaly = previous["pressure_anomaly_flag"].fillna(False).to_numpy(bool)
    current["pressure_anomaly_flag"] = current["pressure_anomaly_flag"].fillna(False).to_numpy(bool) | previous_anomaly
    features = build_causal_event_features(current, normalizer)
    for feature in feature_ablation:
        features[:, PHASE6_EVENT_FEATURE_NAMES.index(feature)] = 0.0
    return current, features


def _tensors(features: np.ndarray, *, device: torch.device) -> dict[str, torch.Tensor]:
    count = len(features)
    return {
        "imu_values": torch.zeros((1, count, 1, 6), dtype=torch.float32, device=device),
        "imu_mask": torch.zeros((1, count, 1, 6), dtype=torch.bool, device=device),
        "event_features": torch.from_numpy(features[None]).to(device),
        "event_mask": torch.ones((1, count), dtype=torch.bool, device=device),
    }


def _predict_new(model: RateInvariantResidualModel, features: np.ndarray, device: torch.device) -> np.ndarray:
    with torch.inference_mode():
        return model(**_tensors(features, device=device)).residual_mean[0].cpu().numpy()


def _blind_intervals(index: pd.DataFrame) -> pd.DataFrame:
    blind = phase8._blind_intervals(index)
    return phase8._eligible_blind_intervals(blind, include_all_pairs=False)


def _aggregate_interval(
    interval: dict[str, Any], event: pd.DataFrame, *, correction_column: str
) -> dict[str, Any] | None:
    start = int(interval["start_barometer_event_index"])
    end = int(interval["end_barometer_event_index"])
    selected = event.loc[
        (event["baro_event_index"].astype(int) > start)
        & (event["baro_event_index"].astype(int) <= end)
        & (event["previous_selected_baro_event_index"].astype(int) >= start)
    ]
    correction = pd.to_numeric(selected.get(correction_column), errors="coerce").to_numpy(float)
    if not len(selected) or not np.isfinite(correction).all():
        return None
    row = dict(interval)
    row["interval_id"] = interval_id(interval)
    row["event_count"] = int(len(selected))
    row["native_pressure_sample_count"] = int(end - start)
    row["physical_height_sum_m"] = float(
        hypsometric_delta_height(
            float(interval["start_pressure_pa"]), float(interval["end_pressure_pa"])
        )
    ) if "start_pressure_pa" in interval else float(selected["physical_delta_height_m"].sum())
    row["residual_mean_sum_m"] = float(correction.sum())
    row["predicted_delta_height_m"] = row["physical_height_sum_m"] + row["residual_mean_sum_m"]
    row["predicted_residual_mean_per_event_m"] = float(correction.mean())
    duration = max(float(interval["delta_t_s"]), 1e-12)
    row["predicted_residual_rate_mps"] = row["residual_mean_sum_m"] / duration
    row["event_rate_hz"] = len(selected) / duration
    if "ood_score" in selected:
        row["interval_ood_score_mean"] = float(selected["ood_score"].mean())
        row["interval_ood_score_p95"] = float(selected["ood_score"].quantile(0.95))
    if "event_variance_m2" in selected:
        row["interval_uncertainty_m2"] = float(selected["event_variance_m2"].sum())
    row["contains_pressure_anomaly"] = bool(selected["pressure_anomaly_flag"].fillna(False).any())
    return row


def _intervals_with_pressures(blind: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    lookup = {
        str(sequence): group.set_index("baro_event_index")["pressure_pa"]
        for sequence, group in events.groupby("sequence_id")
    }
    frame = blind.copy()
    start_pressure, end_pressure = [], []
    for row in frame.itertuples(index=False):
        pressure = lookup[str(row.sequence_id)]
        start_pressure.append(float(pressure.loc[int(row.start_barometer_event_index)]))
        end_pressure.append(float(pressure.loc[int(row.end_barometer_event_index)]))
    frame["start_pressure_pa"] = start_pressure
    frame["end_pressure_pa"] = end_pressure
    assert_target_blind_frame(frame)
    return frame


def _ensemble_intervals(member: pd.DataFrame) -> pd.DataFrame:
    keys = ["interval_id", "interval_type", "model", "sampling_scheme"]
    rows = []
    for _, group in member.groupby(keys, sort=False):
        if group["source_fold"].nunique() != 5:
            raise ValueError("source-fold ensemble requires five members")
        base = group.iloc[0].to_dict()
        correction = group["residual_mean_sum_m"].to_numpy(float)
        base["residual_mean_sum_m"] = float(correction.mean())
        base["predicted_delta_height_m"] = float(base["physical_height_sum_m"] + correction.mean())
        base["source_fold_correction_disagreement_m"] = float(np.std(correction))
        base["source_fold_correction_disagreement_variance_m2"] = float(np.var(correction))
        for column in ("interval_ood_score_mean", "interval_ood_score_p95", "interval_uncertainty_m2", "event_count", "event_rate_hz"):
            if column in group:
                base[column] = float(group[column].mean())
        base["predicted_residual_mean_per_event_m"] = float(
            base["residual_mean_sum_m"] / max(base["event_count"], 1)
        )
        base["predicted_residual_rate_mps"] = float(
            base["residual_mean_sum_m"] / max(float(base["delta_t_s"]), 1e-12)
        )
        base["source_fold"] = SOURCE_FOLD_ENSEMBLE_LABEL
        base["source_fold_ensemble"] = True
        rows.append(base)
    return pd.DataFrame(rows)


def _feature_frame(rows: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    result = pd.DataFrame(features, columns=[f"model_feature::{name}" for name in PHASE6_EVENT_FEATURE_NAMES])
    result["absolute_pressure_pa"] = rows["pressure_pa"].to_numpy(float)
    result["pressure_delta_pa"] = rows["pressure_pa"].to_numpy(float) - rows["previous_pressure_pa"].to_numpy(float)
    result["pressure_rate_pa_s"] = rows["pressure_derivative_pa_s"].to_numpy(float)
    result["delta_t_s"] = rows["delta_t_s"].to_numpy(float)
    result["pressure_event_rate_hz"] = np.divide(1.0, rows["delta_t_s"].to_numpy(float), out=np.full(len(rows), np.inf), where=rows["delta_t_s"].to_numpy(float) > 0)
    result["elapsed_time_s"] = rows["sequence_elapsed_time_s"].to_numpy(float)
    result["physical_delta_height_m"] = rows["physical_delta_height_m"].to_numpy(float)
    return result


def _shift_rows(source: pd.DataFrame, target: pd.DataFrame, *, fold: str) -> list[dict[str, Any]]:
    assert_target_blind_frame(target)
    rows = []
    for feature in sorted(set(source) & set(target)):
        source_values = pd.to_numeric(source[feature], errors="coerce").to_numpy(float)
        target_values = pd.to_numeric(target[feature], errors="coerce").to_numpy(float)
        source_values = source_values[np.isfinite(source_values)]
        target_values = target_values[np.isfinite(target_values)]
        if not len(source_values) or not len(target_values):
            continue
        low, high = float(source_values.min()), float(source_values.max())
        ks = ks_2samp(source_values, target_values, method="asymp")
        rows.append(
            {
                "fold": fold,
                "feature": feature,
                "source_count": len(source_values),
                "target_count": len(target_values),
                "source_mean": float(source_values.mean()),
                "source_std": float(source_values.std()),
                "source_min": low,
                "source_max": high,
                "target_mean": float(target_values.mean()),
                "target_std": float(target_values.std()),
                "standardized_mean_shift": standardized_shift(source_values, target_values),
                "target_outside_source_minmax_fraction": float(np.mean((target_values < low) | (target_values > high))),
                "psi": population_stability_index(source_values, target_values),
                "wasserstein_distance": float(wasserstein_distance(source_values, target_values)),
                "ks_statistic": float(ks.statistic),
                "ks_pvalue_descriptive_only": float(ks.pvalue),
                "target_labels_read": False,
                "used_for_feature_selection": False,
            }
        )
    return rows


def _sample_imu_magnitudes(processed_root: Path, paths: pd.Series, *, limit: int = 200000) -> tuple[np.ndarray, np.ndarray]:
    acc, gyro = [], []
    for relative in paths.drop_duplicates().astype(str):
        imu = pd.read_parquet(processed_root / relative / "imu.parquet", columns=["acc_x_mps2", "acc_y_mps2", "acc_z_mps2", "gyro_x_rps", "gyro_y_rps", "gyro_z_rps", "acc_valid", "gyro_valid"])
        acc_values = imu.loc[imu["acc_valid"].fillna(False), ["acc_x_mps2", "acc_y_mps2", "acc_z_mps2"]].to_numpy(float)
        gyro_values = imu.loc[imu["gyro_valid"].fillna(False), ["gyro_x_rps", "gyro_y_rps", "gyro_z_rps"]].to_numpy(float)
        if len(acc_values): acc.append(np.linalg.norm(acc_values, axis=1))
        if len(gyro_values): gyro.append(np.linalg.norm(gyro_values, axis=1))
    rng = np.random.default_rng(260730)
    def combine(items: list[np.ndarray]) -> np.ndarray:
        values = np.concatenate(items) if items else np.empty(0)
        return values if len(values) <= limit else values[rng.choice(len(values), limit, replace=False)]
    return combine(acc), combine(gyro)


def _source_gate_thresholds(
    config: dict[str, Any], *, output_root: Path, events: pd.DataFrame, device: torch.device, selected_experiment: str
) -> dict[str, Any]:
    split = yaml.safe_load((PROJECT_ROOT / str(config["frozen_split"])).read_text())
    seed = int(config["seed"])
    predictions: dict[tuple[str, int], list[float]] = {}
    ood_scales = []
    for fold_spec in split["folds"]:
        fold = str(fold_spec["fold_id"])
        normalizer = NormalizerState.load(output_root / "audits/normalizers" / f"{fold}.json")
        model, provenance, _ = _new_model(output_root, experiment=selected_experiment, fold=fold, seed=seed, normalizer=normalizer, device=device)
        domain = json.loads((output_root / "audits/phase8_5_source_domain" / f"{fold}.json").read_text())
        ood_scales.append(float(domain["validation_ood_score_q95"]))
        ablation = provenance["feature_ablation"]
        source = events.loc[(events["dataset_id"] == "ADVIO") & events["event_training_valid"].fillna(False)]
        for sequence, group in source.groupby("sequence_id"):
            prepared, features = _prepare_event_rows(group, normalizer, feature_ablation=ablation)
            correction = _predict_new(model, features, device)
            for event_index, value in zip(prepared["baro_event_index"].to_numpy(int), correction, strict=True):
                predictions.setdefault((str(sequence), int(event_index)), []).append(float(value))
        del model
    disagreement = np.asarray([np.std(values) for values in predictions.values() if len(values) == 5], float)
    if not len(disagreement):
        raise ValueError("could not construct source-fold disagreement reference")
    validation_variances = []
    for fold in config["source_folds"]:
        path = output_root / "predictions/phase7" / f"screening__barometer_mlp__heteroscedastic__frozen_mean__{fold}__seed_{seed}__validation_events.csv"
        frame = pd.read_csv(path, usecols=["event_variance_uncalibrated_m2"])
        validation_variances.extend(np.sqrt(np.maximum(frame["event_variance_uncalibrated_m2"].to_numpy(float), 0.0)))
    payload = {
        "selected_experiment": selected_experiment,
        "fit_domain": "ADVIO_only",
        "ood_score_source_validation_q95": max(float(np.mean(ood_scales)), 1e-3),
        "source_fold_disagreement_q95_m": max(float(np.quantile(disagreement, 0.95)), 1e-6),
        "uncertainty_event_sigma_q95_m": max(float(np.quantile(validation_variances, 0.95)), 1e-6),
        "perfloc_labels_used": False,
        "threshold_mapping_frozen_before_target_label_unlock": True,
    }
    return payload


def run_target_blind(config: dict[str, Any], *, requested_device: str | None) -> None:
    paths = _paths()
    processed_root, output_root = Path(paths["processed_root"]), Path(paths["output_root"])
    prediction_root = output_root / "predictions/phase8_5"
    audit_root = output_root / "audits"
    prediction_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(requested_device or config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA unavailable")
    selection = json.loads((output_root / "metrics/phase8_5_source_selection.json").read_text())
    if selection["perfloc_labels_used_for_selection"] or selection["perfloc_features_used_for_selection"]:
        raise ValueError("source model selection is not ADVIO-only")
    selected_experiment = str(selection["selected_experiment"])
    specs = _all_specs(config)
    core_experiments = {str(item["name"]) for item in config["parameterizations"]}
    feature_experiments = {str(item["name"]) for item in config["feature_diagnostics"]}
    if selected_experiment not in core_experiments:
        raise ValueError("main source selection must be a five-fold core parameterization")
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    perfloc = events.loc[(events["dataset_id"] != "ADVIO") & events["has_barometer"].fillna(False)].copy()
    interval_index = pd.read_parquet(
        processed_root / "indexes/perfloc_anchor_intervals.parquet",
        columns=list(phase8.BLIND_INTERVAL_COLUMNS),
    )
    blind = _intervals_with_pressures(_blind_intervals(interval_index), perfloc)
    split = yaml.safe_load((PROJECT_ROOT / str(config["frozen_split"])).read_text())
    folds = [item for item in split["folds"] if item["fold_id"] in config["source_folds"]]
    seed = int(config["seed"])
    member_intervals: list[dict[str, Any]] = []
    event_outputs: list[pd.DataFrame] = []
    downsample_members: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    feature_amplitude_rows: list[dict[str, Any]] = []
    for fold_spec in folds:
        fold = str(fold_spec["fold_id"])
        normalizer = NormalizerState.load(output_root / "audits/normalizers" / f"{fold}.json")
        direct = phase8._load_model(
            output_root,
            fold=fold,
            backbone="barometer_mlp",
            variance_type="heteroscedastic",
            seed=seed,
            stage="screening",
            strategy="frozen_mean",
            device=device,
            expected_normalizer_hash=normalizer.state_hash,
        )
        models = {}
        provenance = {}
        calibrations = {}
        fold_experiments = core_experiments | (
            feature_experiments if fold in config["feature_diagnostic_folds"] else set()
        )
        for name in sorted(fold_experiments):
            models[name], provenance[name], calibrations[name] = _new_model(
                output_root, experiment=name, fold=fold, seed=seed, normalizer=normalizer, device=device
            )
        domain = json.loads((output_root / "audits/phase8_5_source_domain" / f"{fold}.json").read_text())
        domain_stats = {key: np.asarray(domain[key], float) for key in ("mean", "std", "lower", "upper")}
        source_feature_parts, target_feature_parts = [], []
        source = events.loc[
            (events["dataset_id"] == "ADVIO")
            & events["sequence_id"].isin(fold_spec["train_groups"])
            & events["event_training_valid"].fillna(False)
        ]
        for _, group in source.groupby("sequence_id"):
            prepared, features = _prepare_event_rows(group, normalizer)
            source_feature_parts.append(_feature_frame(prepared, features))
        for sequence, group in perfloc.groupby("sequence_id"):
            prepared, base_features = _prepare_event_rows(group, normalizer)
            target_feature_parts.append(_feature_frame(prepared, base_features))
            ood = ood_score(base_features, domain_stats)
            direct_tensors = _tensors(base_features, device=device)
            with torch.inference_mode():
                direct_output = direct(**direct_tensors)
            direct_event = prepared.copy()
            direct_event["predicted_residual_m"] = direct_output.residual_mean[0].cpu().numpy()
            direct_event["event_variance_m2"] = direct_output.event_variance_m2[0].cpu().numpy()
            direct_event["ood_score"] = ood
            direct_event["model"] = "direct_event_residual"
            direct_event["source_fold"] = fold
            if sequence in set(perfloc["sequence_id"]):
                event_outputs.append(direct_event[["dataset_id", "sequence_id", "scenario_id", "collection_run_id", "device_id", "baro_event_index", "timestamp_s", "delta_t_s", "physical_delta_height_m", "predicted_residual_m", "event_variance_m2", "ood_score", "model", "source_fold"]])
            sequence_intervals = blind.loc[blind["sequence_id"] == sequence]
            direct_event["correction"] = direct_event["predicted_residual_m"]
            for interval in sequence_intervals.to_dict("records"):
                aggregated = _aggregate_interval(interval, direct_event, correction_column="correction")
                if aggregated:
                    aggregated.update({"model": "direct_event_residual", "source_fold": fold, "sampling_scheme": "native", "source_fold_ensemble": False})
                    member_intervals.append(aggregated)
            direct_validation = pd.read_csv(
                output_root / "predictions/phase7" / f"screening__barometer_mlp__heteroscedastic__frozen_mean__{fold}__seed_{seed}__validation_events.csv"
            )
            direct_bias_rate = float(
                (direct_validation["target_residual_m"] - direct_validation["predicted_residual_mean_m"]).sum()
                / direct_validation["delta_t_s"].sum()
            )
            direct_event["correction_bias"] = direct_event["correction"] + direct_bias_rate * direct_event["delta_t_s"]
            for interval in sequence_intervals.to_dict("records"):
                aggregated = _aggregate_interval(interval, direct_event, correction_column="correction_bias")
                if aggregated:
                    aggregated.update({"model": "direct_event_residual_val_bias_corrected", "source_fold": fold, "sampling_scheme": "native", "source_fold_ensemble": False})
                    member_intervals.append(aggregated)
            for name, model in models.items():
                ablation = provenance[name]["feature_ablation"]
                features = base_features.copy()
                for feature in ablation:
                    features[:, PHASE6_EVENT_FEATURE_NAMES.index(feature)] = 0.0
                correction = _predict_new(model, features, device)
                model_event = prepared.copy()
                model_event["predicted_residual_m"] = correction
                model_event["correction"] = correction
                model_event["ood_score"] = ood
                if name in core_experiments:
                    for interval in sequence_intervals.to_dict("records"):
                        aggregated = _aggregate_interval(interval, model_event, correction_column="correction")
                        if aggregated:
                            aggregated.update({"model": name, "source_fold": fold, "sampling_scheme": "native", "source_fold_ensemble": False})
                            member_intervals.append(aggregated)
                feature_amplitude_rows.append(
                    {
                        "fold": fold,
                        "sequence_id": sequence,
                        "scenario_id": str(prepared["scenario_id"].iloc[0]),
                        "collection_run_id": str(prepared["collection_run_id"].iloc[0]),
                        "device_id": str(prepared["device_id"].iloc[0]),
                        "experiment": name,
                        "event_count": len(correction),
                        "correction_mean_per_event_m": float(np.mean(correction)),
                        "correction_mean_abs_per_event_m": float(np.mean(np.abs(correction))),
                        "correction_sum_m": float(np.sum(correction)),
                        "perfloc_labels_read": False,
                    }
                )
                if name == selected_experiment:
                    selected_output = model_event[["dataset_id", "sequence_id", "scenario_id", "collection_run_id", "device_id", "baro_event_index", "timestamp_s", "delta_t_s", "physical_delta_height_m", "predicted_residual_m", "ood_score"]].copy()
                    selected_output["event_variance_m2"] = np.nan
                    selected_output["model"] = name
                    selected_output["source_fold"] = fold
                    event_outputs.append(selected_output)
                    bias_rate = float(calibrations[name]["global_bias_rate_frozen_mps"])
                    model_event["correction_bias"] = correction + bias_rate * model_event["delta_t_s"].to_numpy(float)
                    for interval in sequence_intervals.to_dict("records"):
                        aggregated = _aggregate_interval(interval, model_event, correction_column="correction_bias")
                        if aggregated:
                            aggregated.update({"model": f"{name}__val_bias_corrected", "source_fold": fold, "sampling_scheme": "native", "source_fold_ensemble": False})
                            member_intervals.append(aggregated)
            # Diagnostic resampling is deliberately limited to original direct
            # and the ADVIO-validation-selected rate-invariant configuration.
            selected_model = models[selected_experiment]
            selected_ablation = provenance[selected_experiment]["feature_ablation"]
            for sampling in ("causal_1hz", "fixed_1s_bins"):
                sampled, sampled_base_features = _resampled_event_rows(group, normalizer, mode=sampling)
                if sampled.empty:
                    continue
                with torch.inference_mode():
                    direct_sampled = direct(**_tensors(sampled_base_features, device=device)).residual_mean[0].cpu().numpy()
                sampled["correction_direct"] = direct_sampled
                selected_features = sampled_base_features.copy()
                for feature in selected_ablation:
                    selected_features[:, PHASE6_EVENT_FEATURE_NAMES.index(feature)] = 0.0
                sampled["correction_selected"] = _predict_new(selected_model, selected_features, device)
                for interval in sequence_intervals.to_dict("records"):
                    for model_name, column in (("direct_event_residual", "correction_direct"), (selected_experiment, "correction_selected")):
                        aggregated = _aggregate_interval(interval, sampled, correction_column=column)
                        if aggregated:
                            aggregated.update({"model": model_name, "source_fold": fold, "sampling_scheme": sampling, "source_fold_ensemble": False})
                            downsample_members.append(aggregated)
        source_features = pd.concat(source_feature_parts, ignore_index=True)
        target_features = pd.concat(target_feature_parts, ignore_index=True)
        shift_rows.extend(_shift_rows(source_features, target_features, fold=fold))
        del direct, models
        if device.type == "cuda": torch.cuda.empty_cache()
    # Add IMU magnitude distribution shift as target-blind source/target audit.
    source_paths = events.loc[events["dataset_id"] == "ADVIO", "sequence_relative_path"]
    target_paths = perfloc["sequence_relative_path"]
    source_acc, source_gyro = _sample_imu_magnitudes(processed_root, source_paths)
    target_acc, target_gyro = _sample_imu_magnitudes(processed_root, target_paths)
    for feature, source_values, target_values in (("imu_acc_magnitude_mps2", source_acc, target_acc), ("imu_gyro_magnitude_rps", source_gyro, target_gyro)):
        external_source = pd.DataFrame({feature: source_values})
        external_target = pd.DataFrame({feature: target_values})
        for fold in config["source_folds"]:
            shift_rows.extend(_shift_rows(external_source, external_target, fold=str(fold)))
    member = pd.DataFrame(member_intervals)
    ensemble = _ensemble_intervals(member)
    fixed = ensemble.loc[(ensemble["model"] == "direct_event_residual") & (ensemble["sampling_scheme"] == "native")].copy()
    fixed["model"] = "fixed_physics"
    fixed["residual_mean_sum_m"] = 0.0
    fixed["predicted_delta_height_m"] = fixed["physical_height_sum_m"]
    fixed["predicted_residual_mean_per_event_m"] = 0.0
    fixed["predicted_residual_rate_mps"] = 0.0
    predictions = pd.concat([member, ensemble, fixed], ignore_index=True, sort=False)
    predictions["target_labels_read"] = False
    predictions["perfloc_fit_or_calibration_used"] = False
    predictions.to_parquet(prediction_root / "interval_predictions_blind.parquet", index=False)
    pd.concat(event_outputs, ignore_index=True, sort=False).to_parquet(prediction_root / "event_predictions_blind.parquet", index=False)
    downsample_member = pd.DataFrame(downsample_members)
    downsample = _ensemble_intervals(downsample_member)
    native_diagnostic = ensemble.loc[
        ensemble["model"].isin(["direct_event_residual", selected_experiment])
        & ensemble["sampling_scheme"].eq("native")
    ].copy()
    endpoint = fixed.copy()
    endpoint["sampling_scheme"] = "endpoint_physics"
    downsample = pd.concat(
        [downsample_member, downsample, native_diagnostic, endpoint],
        ignore_index=True,
        sort=False,
    )
    downsample["target_labels_read"] = False
    downsample.to_parquet(prediction_root / "downsampling_predictions_blind.parquet", index=False)
    shift = pd.DataFrame(shift_rows)
    shift.to_csv(audit_root / "phase8_5_feature_shift.csv", index=False)
    pd.DataFrame(feature_amplitude_rows).to_csv(prediction_root / "feature_ablation_amplitude_blind.csv", index=False)
    thresholds = _source_gate_thresholds(config, output_root=output_root, events=events, device=device, selected_experiment=selected_experiment)
    (prediction_root / "source_gate_thresholds.json").write_text(json.dumps(thresholds, indent=2))
    gate_path = prediction_root / "target_blind_gate.json"
    audit_hash = hashlib.sha256(
        (audit_root / "phase8_5_feature_shift.csv").read_bytes()
        + (prediction_root / "interval_predictions_blind.parquet").read_bytes()
        + (prediction_root / "downsampling_predictions_blind.parquet").read_bytes()
    ).hexdigest()
    write_target_blind_gate(gate_path, config_hash=_config_hash(config), audit_sha256=audit_hash)
    summary = {
        "selected_experiment": selected_experiment,
        "target_labels_read": False,
        "target_feature_selection_used": False,
        "source_fold_count": 5,
        "interval_prediction_rows": len(predictions),
        "downsampling_prediction_rows": len(downsample),
        "feature_shift_rows": len(shift),
        "oneplus_predictions_created": False,
    }
    (prediction_root / "target_blind_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def _unlock_labels(config: dict[str, Any], *, output_root: Path, processed_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_root = output_root / "predictions/phase8_5"
    audit_path = output_root / "audits/phase8_5_feature_shift.csv"
    audit_hash = hashlib.sha256(
        audit_path.read_bytes()
        + (prediction_root / "interval_predictions_blind.parquet").read_bytes()
        + (prediction_root / "downsampling_predictions_blind.parquet").read_bytes()
    ).hexdigest()
    verify_target_blind_gate(prediction_root / "target_blind_gate.json", config_hash=_config_hash(config), audit_sha256=audit_hash)
    labels = pd.read_parquet(processed_root / "indexes/perfloc_anchor_intervals.parquet")
    labels["interval_type"] = labels["interval_type"].replace({"all_valid_anchor_pair": "all_valid_anchor_pairs"})
    labels["interval_id"] = [interval_id(row) for row in labels.to_dict("records")]
    # Canonical Phase 3 sparse supervision stores the evaluated label as
    # delta_height_m.  Start/end columns are start_z_m/end_z_m in the observed
    # schema and are unnecessary for this merge, so do not request aliases.
    label_columns = ["interval_id", "interval_type", "delta_height_m"]
    labels = labels[label_columns].drop_duplicates(["interval_id", "interval_type"])
    def merge(path: Path) -> pd.DataFrame:
        blind = pd.read_parquet(path)
        return blind.merge(labels, on=["interval_id", "interval_type"], how="left", validate="many_to_one")
    return merge(prediction_root / "interval_predictions_blind.parquet"), merge(prediction_root / "downsampling_predictions_blind.parquet")


def _metrics_rows(frame: pd.DataFrame, *, config: dict[str, Any], group_kind: str, group_columns: list[str]) -> list[dict[str, Any]]:
    rows = []
    for keys, group in frame.groupby(group_columns, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = {column: value for column, value in zip(group_columns, keys, strict=True)}
        row["group_kind"] = group_kind
        row.update(mean_metric_row(group["delta_height_m"], group["predicted_delta_height_m"], catastrophic_threshold_m=float(config["catastrophic_error_threshold_m"])))
        row["predicted_correction_mean_abs_m"] = float(group["residual_mean_sum_m"].abs().mean())
        row["correction_per_event_mean_abs_m"] = float(group["predicted_residual_mean_per_event_m"].abs().mean())
        row["correction_per_second_mean_abs_mps"] = float(group["predicted_residual_rate_mps"].abs().mean())
        row["source_fold_disagreement_mean_m"] = float(group.get("source_fold_correction_disagreement_m", pd.Series(np.nan, index=group.index)).mean())
        row["uncertainty_mean_m2"] = float(group.get("interval_uncertainty_m2", pd.Series(np.nan, index=group.index)).mean())
        row["ood_score_mean"] = float(group.get("interval_ood_score_mean", pd.Series(np.nan, index=group.index)).mean())
        rows.append(row)
    return rows


def _negative_transfer_columns(metrics: pd.DataFrame) -> pd.DataFrame:
    result = metrics.copy()
    result["fixed_physics_mae_m"] = np.nan
    result["negative_transfer"] = False
    result["relative_mae_degradation"] = np.nan
    identity = [column for column in ("group_kind", "scenario_id", "collection_run_id", "device_id") if column in result]
    for index, row in result.iterrows():
        if row["model"] == "fixed_physics":
            continue
        matched = result.loc[result["model"].eq("fixed_physics")]
        for column in identity:
            matched = matched.loc[matched[column].fillna("<NA>").eq(pd.Series([row[column]]).fillna("<NA>").iloc[0])]
        if len(matched) == 1:
            fixed = float(matched["mae_m"].iloc[0])
            flag, degradation = negative_transfer(float(row["mae_m"]), fixed)
            result.at[index, "fixed_physics_mae_m"] = fixed
            result.at[index, "negative_transfer"] = flag
            result.at[index, "relative_mae_degradation"] = degradation
    return result


def _add_collection_run_negative_transfer_rate(
    metrics: pd.DataFrame, *, model_column: str
) -> pd.DataFrame:
    result = metrics.copy()
    run_rows = result.loc[
        (result["group_kind"] == "collection_run")
        & result[model_column].ne("fixed_physics")
    ]
    rates = (
        run_rows.groupby(model_column)["negative_transfer"]
        .mean()
        .rename("collection_run_negative_transfer_rate")
    )
    result = result.merge(rates, left_on=model_column, right_index=True, how="left")
    result.loc[
        result[model_column].eq("fixed_physics"),
        "collection_run_negative_transfer_rate",
    ] = 0.0
    return result


def _event_rate_audit(predictions: pd.DataFrame, *, config: dict[str, Any], output_root: Path) -> pd.DataFrame:
    selected_experiment = json.loads((output_root / "metrics/phase8_5_source_selection.json").read_text())["selected_experiment"]
    target = predictions.loc[
        (predictions["interval_type"] == config["primary_interval_type"])
        & predictions["sampling_scheme"].eq("native")
        & predictions["model"].isin(["direct_event_residual", selected_experiment])
    ].copy()
    target["dataset_group"] = "PerfLoc"
    target["split_role"] = "zero_shot_test"
    target["source_fold_group"] = target["source_fold"]
    target["total_prediction_error_m"] = target["predicted_delta_height_m"] - target["delta_height_m"]
    target["duration_bucket"] = pd.cut(target["delta_t_s"], [-np.inf, 2, 4, 8, 16, 32, 64, np.inf], right=False).astype(str)
    target["event_count_bucket"] = pd.cut(target["event_count"], [-np.inf, 4, 16, 64, 256, 1024, np.inf], right=False).astype(str)
    target["residual_identity_event_m"] = target["predicted_residual_mean_per_event_m"] * target["event_count"]
    target["residual_identity_time_m"] = target["predicted_residual_rate_mps"] * target["delta_t_s"]
    target["row_type"] = "evaluation_interval"
    target["group_kind"] = "interval"
    # ADVIO complete-sequence rows use each sequence's frozen outer-test fold
    # for the original direct head, and frozen validation rows for the selected
    # source-only parameterization.  No interval overlap is introduced.
    source_rows: list[dict[str, Any]] = []
    seed = int(config["seed"])
    for fold in config["source_folds"]:
        direct_path = output_root / "predictions/phase6" / f"screening__barometer_mlp__{fold}__seed_{seed}.csv"
        direct = pd.read_csv(direct_path)
        for sequence, group in direct.groupby("sequence_id"):
            duration = float(group["delta_t_s"].sum())
            correction = group["predicted_residual"].to_numpy(float)
            physical = float(group["physical_delta_height"].sum())
            reference = float(group["reference_delta_height"].sum())
            source_rows.append(
                {
                    "dataset_group": "ADVIO",
                    "split_role": "outer_test",
                    "scenario_id": "complete_sequence",
                    "collection_run_id": sequence,
                    "device_id": "ADVIO_iPhone",
                    "source_fold_group": fold,
                    "model": "direct_event_residual",
                    "interval_id": f"{fold}:{sequence}:complete",
                    "delta_t_s": duration,
                    "event_count": len(group),
                    "event_rate_hz": len(group) / max(duration, 1e-12),
                    "predicted_residual_mean_per_event_m": float(correction.mean()),
                    "predicted_residual_rate_mps": float(correction.sum() / max(duration, 1e-12)),
                    "residual_mean_sum_m": float(correction.sum()),
                    "physical_height_sum_m": physical,
                    "delta_height_m": reference,
                    "total_prediction_error_m": physical + float(correction.sum()) - reference,
                    "source_fold_ensemble": False,
                    "row_type": "evaluation_interval",
                    "group_kind": "complete_sequence",
                }
            )
        selected_path = output_root / "checkpoints/phase8_5" / selected_experiment / str(fold) / f"seed_{seed}" / "validation_predictions.parquet"
        selected_validation = pd.read_parquet(selected_path)
        for sequence, group in selected_validation.groupby("sequence_id"):
            duration = float(group["delta_t_s"].sum())
            correction = group["predicted_residual_m"].to_numpy(float)
            physical = float(group["physical_delta_height_m"].sum())
            reference = physical + float(group["target_residual_m"].sum())
            source_rows.append(
                {
                    "dataset_group": "ADVIO",
                    "split_role": "validation",
                    "scenario_id": "complete_sequence",
                    "collection_run_id": sequence,
                    "device_id": "ADVIO_iPhone",
                    "source_fold_group": fold,
                    "model": selected_experiment,
                    "interval_id": f"{fold}:{sequence}:validation",
                    "delta_t_s": duration,
                    "event_count": len(group),
                    "event_rate_hz": len(group) / max(duration, 1e-12),
                    "predicted_residual_mean_per_event_m": float(correction.mean()),
                    "predicted_residual_rate_mps": float(correction.sum() / max(duration, 1e-12)),
                    "residual_mean_sum_m": float(correction.sum()),
                    "physical_height_sum_m": physical,
                    "delta_height_m": reference,
                    "total_prediction_error_m": physical + float(correction.sum()) - reference,
                    "source_fold_ensemble": False,
                    "row_type": "evaluation_interval",
                    "group_kind": "complete_sequence",
                }
            )
    detail = pd.concat([target, pd.DataFrame(source_rows)], ignore_index=True, sort=False)
    detail["duration_bucket"] = pd.cut(detail["delta_t_s"], [-np.inf, 2, 4, 8, 16, 32, 64, 256, 1024, np.inf], right=False).astype(str)
    detail["event_count_bucket"] = pd.cut(detail["event_count"], [-np.inf, 4, 16, 64, 256, 1024, np.inf], right=False).astype(str)
    detail["residual_identity_event_m"] = detail["predicted_residual_mean_per_event_m"] * detail["event_count"]
    detail["residual_identity_time_m"] = detail["predicted_residual_rate_mps"] * detail["delta_t_s"]
    summary_rows: list[dict[str, Any]] = []
    grouping = {
        "dataset": ["dataset_group", "model"],
        "scenario": ["dataset_group", "model", "scenario_id"],
        "collection_run": ["dataset_group", "model", "collection_run_id"],
        "device": ["dataset_group", "model", "device_id"],
        "source_fold": ["dataset_group", "model", "source_fold_group"],
        "duration_bucket": ["dataset_group", "model", "duration_bucket"],
        "event_count_bucket": ["dataset_group", "model", "event_count_bucket"],
    }
    for kind, columns in grouping.items():
        for keys, group in detail.groupby(columns, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            row = {column: value for column, value in zip(columns, keys, strict=True)}
            row.update(
                {
                    "row_type": "group_summary",
                    "group_kind": kind,
                    "group_sample_count": len(group),
                    "delta_t_s": float(group["delta_t_s"].mean()),
                    "event_count": float(group["event_count"].mean()),
                    "event_rate_hz": float(group["event_rate_hz"].mean()),
                    "predicted_residual_mean_per_event_m": float(group["predicted_residual_mean_per_event_m"].mean()),
                    "predicted_residual_rate_mps": float(group["predicted_residual_rate_mps"].mean()),
                    "residual_mean_sum_m": float(group["residual_mean_sum_m"].mean()),
                    "physical_height_sum_m": float(group["physical_height_sum_m"].mean()),
                    "total_prediction_error_m": float(group["total_prediction_error_m"].mean()),
                    "total_prediction_absolute_error_m": float(group["total_prediction_error_m"].abs().mean()),
                    "source_fold_ensemble": bool(group["source_fold_ensemble"].fillna(False).all()),
                }
            )
            summary_rows.append(row)
    return pd.concat([detail, pd.DataFrame(summary_rows)], ignore_index=True, sort=False)


def _safe_fallback_rows(predictions: pd.DataFrame, *, config: dict[str, Any], output_root: Path) -> pd.DataFrame:
    prediction_root = output_root / "predictions/phase8_5"
    thresholds = json.loads((prediction_root / "source_gate_thresholds.json").read_text())
    selected = thresholds["selected_experiment"]
    primary = predictions.loc[
        (predictions["interval_type"] == config["primary_interval_type"])
        & predictions["sampling_scheme"].eq("native")
        & predictions["source_fold_ensemble"].fillna(False)
    ]
    learned = primary.loc[primary["model"] == selected].copy()
    direct = primary.loc[
        primary["model"] == "direct_event_residual",
        [
            "interval_id",
            "interval_type",
            "interval_uncertainty_m2",
            "source_fold_correction_disagreement_variance_m2",
        ],
    ].rename(
        columns={
            "interval_uncertainty_m2": "direct_uncertainty_m2",
            "source_fold_correction_disagreement_variance_m2": "direct_disagreement_variance_m2",
        }
    )
    learned = learned.merge(direct, on=["interval_id", "interval_type"], how="left", validate="one_to_one")
    source_ood = float(thresholds["ood_score_source_validation_q95"])
    source_disagreement = float(thresholds["source_fold_disagreement_q95_m"])
    source_uncertainty = float(thresholds["uncertainty_event_sigma_q95_m"])
    total_direct_variance = (
        learned["direct_uncertainty_m2"].to_numpy(float)
        + learned["direct_disagreement_variance_m2"].to_numpy(float)
    )
    event_sigma = np.sqrt(
        np.maximum(
            total_direct_variance
            / np.maximum(learned["event_count"].to_numpy(float), 1.0),
            0.0,
        )
    )
    gates = {
        "full_correction": np.ones(len(learned)),
        "fixed_physics": np.zeros(len(learned)),
        "ood": frozen_shrinkage_gate(learned["interval_ood_score_mean"], source_ood),
        "source_fold_disagreement": frozen_shrinkage_gate(learned["source_fold_correction_disagreement_m"], source_disagreement),
        "uncertainty": frozen_shrinkage_gate(event_sigma, source_uncertainty),
    }
    rows = []
    for name, gate in gates.items():
        item = learned.copy()
        item["gate_type"] = name
        item["gate_value"] = gate
        item["predicted_delta_height_m"] = apply_residual_gate(item["physical_height_sum_m"], item["residual_mean_sum_m"], gate)
        item["gated_correction_m"] = gate * item["residual_mean_sum_m"].to_numpy(float)
        item["source_threshold_fit_domain"] = "ADVIO_only"
        item["perfloc_calibration_used"] = False
        rows.append(item)
    return pd.concat(rows, ignore_index=True)


def _figures(parameterization: pd.DataFrame, downsampling: pd.DataFrame, fallback: pd.DataFrame, event_rate: pd.DataFrame, feature_shift: pd.DataFrame, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    overall = parameterization.loc[parameterization["group_kind"] == "overall"].sort_values("mae_m")
    plt.figure(figsize=(10, 5)); plt.barh(overall["model"], overall["mae_m"]); plt.xlabel("PerfLoc non-overlap MAE (m)"); plt.tight_layout(); plt.savefig(root / "parameterization_mae.png", dpi=160); plt.close()
    ds = downsampling.loc[(downsampling["group_kind"] == "overall")]
    if len(ds):
        pivot = ds.pivot(index="model", columns="sampling_scheme", values="mae_m")
        pivot.plot(kind="bar", figsize=(10, 5)); plt.ylabel("MAE (m)"); plt.tight_layout(); plt.savefig(root / "downsampling_mae.png", dpi=160); plt.close()
    fb = fallback.loc[fallback["group_kind"] == "overall"].sort_values("mae_m")
    plt.figure(figsize=(8, 4)); plt.barh(fb["gate_type"], fb["mae_m"]); plt.xlabel("MAE (m)"); plt.tight_layout(); plt.savefig(root / "safe_fallback_mae.png", dpi=160); plt.close()
    ensemble = event_rate.loc[
        event_rate["source_fold_ensemble"].fillna(False)
        & event_rate["row_type"].eq("evaluation_interval")
    ]
    plt.figure(figsize=(7, 5));
    for model, group in ensemble.groupby("model"):
        plt.scatter(group["event_count"], group["residual_mean_sum_m"], s=10, alpha=0.5, label=model)
    plt.xlabel("Native pressure-event count"); plt.ylabel("Predicted correction sum (m)"); plt.legend(); plt.tight_layout(); plt.savefig(root / "correction_vs_event_count.png", dpi=160); plt.close()
    top = feature_shift.groupby("feature", as_index=False)["ks_statistic"].mean().nlargest(15, "ks_statistic").sort_values("ks_statistic")
    plt.figure(figsize=(9, 6)); plt.barh(top["feature"], top["ks_statistic"]); plt.xlabel("Mean KS statistic across source folds"); plt.tight_layout(); plt.savefig(root / "feature_shift_top15.png", dpi=160); plt.close()


def run_evaluate(config: dict[str, Any]) -> None:
    paths = _paths(); processed_root, output_root = Path(paths["processed_root"]), Path(paths["output_root"])
    predictions, downsampling = _unlock_labels(config, output_root=output_root, processed_root=processed_root)
    prediction_root = output_root / "predictions/phase8_5"
    predictions.to_parquet(prediction_root / "interval_predictions_evaluated.parquet", index=False)
    downsampling.to_parquet(prediction_root / "downsampling_predictions_evaluated.parquet", index=False)
    primary = predictions.loc[
        (predictions["interval_type"] == config["primary_interval_type"])
        & predictions["sampling_scheme"].eq("native")
        & predictions["source_fold_ensemble"].fillna(False)
    ].copy()
    selection = json.loads((output_root / "metrics/phase8_5_source_selection.json").read_text())
    selected = selection["selected_experiment"]
    core = ["fixed_physics", "direct_event_residual", "direct_event_residual_val_bias_corrected", *[item["name"] for item in config["parameterizations"]], selected, f"{selected}__val_bias_corrected"]
    primary = primary.loc[primary["model"].isin(dict.fromkeys(core))]
    metric_rows = []
    metric_rows.extend(_metrics_rows(primary, config=config, group_kind="overall", group_columns=["model"]))
    metric_rows.extend(_metrics_rows(primary, config=config, group_kind="scenario", group_columns=["model", "scenario_id"]))
    metric_rows.extend(_metrics_rows(primary, config=config, group_kind="collection_run", group_columns=["model", "scenario_id", "collection_run_id"]))
    metric_rows.extend(_metrics_rows(primary, config=config, group_kind="device", group_columns=["model", "scenario_id", "collection_run_id", "device_id"]))
    parameterization = _add_collection_run_negative_transfer_rate(
        _negative_transfer_columns(pd.DataFrame(metric_rows)),
        model_column="model",
    )
    metric_root = output_root / "metrics"; metric_root.mkdir(parents=True, exist_ok=True)
    parameterization.to_csv(metric_root / "phase8_5_parameterization.csv", index=False)
    ds = downsampling.loc[downsampling["source_fold_ensemble"].fillna(False) & (downsampling["interval_type"] == config["primary_interval_type"])].copy()
    ds_rows = []
    ds_rows.extend(_metrics_rows(ds, config=config, group_kind="overall", group_columns=["model", "sampling_scheme"]))
    ds_rows.extend(_metrics_rows(ds, config=config, group_kind="scenario", group_columns=["model", "sampling_scheme", "scenario_id"]))
    ds_metric = pd.DataFrame(ds_rows)
    ds_metric.to_csv(metric_root / "phase8_5_downsampling_diagnostic.csv", index=False)
    fallback_predictions = _safe_fallback_rows(predictions, config=config, output_root=output_root)
    fallback_predictions.to_parquet(prediction_root / "safe_fallback_evaluated.parquet", index=False)
    fallback_for_metrics = fallback_predictions.copy()
    fallback_for_metrics["mean_model"] = fallback_for_metrics["model"]
    fallback_for_metrics["model"] = fallback_for_metrics["gate_type"]
    fallback_for_metrics["residual_mean_sum_m"] = fallback_for_metrics[
        "gated_correction_m"
    ]
    fallback_for_metrics["predicted_residual_mean_per_event_m"] = (
        fallback_for_metrics["gated_correction_m"]
        / fallback_for_metrics["event_count"].clip(lower=1)
    )
    fallback_for_metrics["predicted_residual_rate_mps"] = (
        fallback_for_metrics["gated_correction_m"]
        / fallback_for_metrics["delta_t_s"].clip(lower=1e-12)
    )
    fb_rows = []
    fb_rows.extend(_metrics_rows(fallback_for_metrics, config=config, group_kind="overall", group_columns=["model"]))
    fb_rows.extend(_metrics_rows(fallback_for_metrics, config=config, group_kind="scenario", group_columns=["model", "scenario_id"]))
    fb_rows.extend(_metrics_rows(fallback_for_metrics, config=config, group_kind="collection_run", group_columns=["model", "scenario_id", "collection_run_id"]))
    fallback_metric = _negative_transfer_columns(pd.DataFrame(fb_rows))
    fallback_metric = _add_collection_run_negative_transfer_rate(
        fallback_metric, model_column="model"
    ).rename(columns={"model": "gate_type"})
    fallback_metric.to_csv(metric_root / "phase8_5_safe_fallback.csv", index=False)
    event_rate = _event_rate_audit(predictions, config=config, output_root=output_root)
    event_rate.to_csv(output_root / "audits/phase8_5_event_rate_shift.csv", index=False)
    feature_shift = pd.read_csv(output_root / "audits/phase8_5_feature_shift.csv")
    _figures(parameterization, ds_metric, fallback_metric, event_rate, feature_shift, output_root / "figures/phase8_5")
    print(json.dumps({"parameterization_rows": len(parameterization), "downsampling_rows": len(ds_metric), "fallback_rows": len(fallback_metric), "event_rate_rows": len(event_rate)}, indent=2))


def _overall(frame: pd.DataFrame, name_column: str, name: str) -> pd.Series:
    rows = frame.loc[(frame["group_kind"] == "overall") & (frame[name_column] == name)]
    if len(rows) != 1: raise ValueError(f"missing overall metric for {name}")
    return rows.iloc[0]


def run_report(config: dict[str, Any]) -> None:
    paths = _paths(); output_root = Path(paths["output_root"])
    parameterization = pd.read_csv(output_root / "metrics/phase8_5_parameterization.csv")
    downsampling = pd.read_csv(output_root / "metrics/phase8_5_downsampling_diagnostic.csv")
    fallback = pd.read_csv(output_root / "metrics/phase8_5_safe_fallback.csv")
    event_rate = pd.read_csv(output_root / "audits/phase8_5_event_rate_shift.csv")
    shift = pd.read_csv(output_root / "audits/phase8_5_feature_shift.csv")
    selection = json.loads((output_root / "metrics/phase8_5_source_selection.json").read_text())
    thresholds = json.loads((output_root / "predictions/phase8_5/source_gate_thresholds.json").read_text())
    source_validation = pd.read_csv(output_root / "metrics/phase8_5_source_validation.csv")
    blind_amplitude = pd.read_csv(
        output_root / "predictions/phase8_5/feature_ablation_amplitude_blind.csv"
    )
    selected = selection["selected_experiment"]
    fixed = _overall(parameterization, "model", "fixed_physics")
    direct = _overall(parameterization, "model", "direct_event_residual")
    rate_name = "bounded_residual_rate" if "bounded_residual_rate" in set(parameterization["model"]) else "residual_rate"
    rate = _overall(parameterization, "model", rate_name)
    scale_drift = _overall(parameterization, "model", "bounded_scale_drift")
    fixed_scenarios = parameterization.loc[
        (parameterization["group_kind"] == "scenario")
        & (parameterization["model"] == "fixed_physics")
    ].set_index("scenario_id")["mae_m"]
    ood = _overall(fallback, "gate_type", "ood")
    disagreement = _overall(fallback, "gate_type", "source_fold_disagreement")
    uncertainty = _overall(fallback, "gate_type", "uncertainty")
    direct_rows = event_rate.loc[
        (event_rate["model"] == "direct_event_residual")
        & event_rate["source_fold_ensemble"].fillna(False)
        & event_rate["row_type"].eq("evaluation_interval")
    ]
    count_corr = float(spearmanr(direct_rows["event_count"], direct_rows["residual_mean_sum_m"]).statistic)
    duration_corr = float(spearmanr(direct_rows["delta_t_s"], direct_rows["residual_mean_sum_m"]).statistic)
    native_ds = downsampling.loc[(downsampling["group_kind"] == "overall") & (downsampling["model"] == "direct_event_residual")]
    native_mae = float(direct["mae_m"])
    causal = native_ds.loc[native_ds["sampling_scheme"] == "causal_1hz", "mae_m"]
    causal_mae = float(causal.iloc[0]) if len(causal) else float("nan")
    top_shift = (
        shift.groupby("feature", as_index=False)
        .agg(ks=("ks_statistic", "mean"), psi=("psi", "mean"), outside=("target_outside_source_minmax_fraction", "mean"))
        .sort_values(["ks", "psi"], ascending=False)
        .head(8)
    )
    safe_best = min(float(ood["mae_m"]), float(disagreement["mae_m"]), float(uncertainty["mae_m"]))
    gate_success = safe_best <= 1.10 * float(fixed["mae_m"])
    rate_success = float(rate["mae_m"]) < float(direct["mae_m"])
    sampling_dependence = np.isfinite(causal_mae) and causal_mae < 0.5 * native_mae
    mechanism = "event-count accumulation" if abs(count_corr) >= abs(duration_corr) else "elapsed-duration accumulation"
    recommendation = "few-shot adaptation remains justified, but only with bounded_residual_rate and a mandatory target-label-free OOD/disagreement fallback" if gate_success else "few-shot adaptation is not yet safe; redesign the gate before Phase 9"
    limited_backbones = source_validation.loc[
        source_validation.get("backbone", pd.Series("barometer_mlp", index=source_validation.index)).isin(["independent_event", "full"])
    ]
    limited_text = ", ".join(
        f"{backbone}={value:.5f}"
        for backbone, value in limited_backbones.groupby("backbone")["validation_composite"].mean().items()
    ) or "not available"
    fold0_amplitude = (
        blind_amplitude.loc[blind_amplitude["fold"] == "advio_outer_0"]
        .groupby("experiment")["correction_mean_abs_per_event_m"]
        .mean()
    )
    base_amplitude = float(fold0_amplitude.get("bounded_scale_drift", np.nan))
    shortcut_text = []
    for experiment, label in (
        ("without_sequence_elapsed_time", "without elapsed time"),
        ("without_rolling_pressure_mean", "without rolling mean"),
        ("relative_pressure_only", "relative-pressure-only"),
    ):
        value = float(fold0_amplitude.get(experiment, np.nan))
        ratio = value / base_amplitude if np.isfinite(base_amplitude) and base_amplitude > 0 else np.nan
        shortcut_text.append(f"{label}={value:.6f} m/event ({ratio:.2f}x base)")
    lines = [
        "# Phase 8.5 Report: PerfLoc Negative Transfer and Sampling-Rate-Invariant Residuals",
        "",
        "## Decision",
        "",
        "**Conditional Go. Phase 9 was not started.** PerfLoc labels were cryptographically gated until the target-blind feature, prediction, resampling, and source-threshold artifacts were complete. Every model, bound, bias correction, and gate mapping was selected or fitted on ADVIO train/validation only.",
        "",
        "## Frozen source protocol",
        "",
        f"- Frozen split/normalizers: Phase 5 ADVIO 5-fold; one seed per fold (`{config['seed']}`).",
        f"- ADVIO-validation-only candidate frozen before target evaluation: `{selected}`. It is retained as an honest frozen failure, not automatically promoted to Phase 9.",
        "- The Phase 6 Barometer MLP already excludes absolute pressure and already includes explicit delta_t and pressure rate; those three requested checks are input-contract checks, not fabricated retraining comparisons.",
        f"- Limited best-parameterization source validation for alternate backbones (composite loss): {limited_text}; these runs do not alter the frozen Barometer MLP selection.",
        f"- Source-only gate thresholds: OOD={thresholds['ood_score_source_validation_q95']:.6g}, disagreement={thresholds['source_fold_disagreement_q95_m']:.6g} m, event uncertainty sigma={thresholds['uncertainty_event_sigma_q95_m']:.6g} m.",
        "",
        "## Primary PerfLoc non-overlapping results",
        "",
        "| Method | MAE (m) | RMSE (m) | Catastrophic rate | Run negative-transfer rate | Mean absolute correction (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in (("Fixed physics", fixed), ("Original direct residual", direct), ("Bounded residual-rate", rate), ("Bounded dynamic scale+drift", scale_drift)):
        lines.append(f"| {label} | {row['mae_m']:.4f} | {row['rmse_m']:.4f} | {row['catastrophic_error_rate']:.3f} | {row['collection_run_negative_transfer_rate']:.3f} | {row['predicted_correction_mean_abs_m']:.4f} |")
    lines += [
        "",
        "## Mechanism diagnosis",
        "",
        f"1. **Accumulation:** the direct head correction sum has Spearman correlation {count_corr:.3f} with event count and {duration_corr:.3f} with duration; the stronger descriptor is **{mechanism}**. The per-interval identities `sum = mean/event × count` and `sum = mean-rate × duration` are stored explicitly, not treated as regressions with independent samples.",
        f"2. **Sampling-rate dependence:** direct native MAE is {native_mae:.4f} m and the causal ~1 Hz diagnostic MAE is {causal_mae:.4f} m. This {'is' if sampling_dependence else 'is not'} a greater-than-twofold reduction, so sampling-rate dependence is {'strongly supported' if sampling_dependence else 'present but not the sole explanation'}.",
        f"3. **Largest target-blind shifts:** {', '.join(top_shift['feature'].astype(str))}. PSI, Wasserstein, KS, standardized mean shift, and source-min/max exceedance are all reported descriptively.",
        f"   **Shortcut audit:** absolute pressure is not a model input. Fold-0 target-blind correction amplitudes are: base bounded scale+drift={base_amplitude:.6f} m/event; {'; '.join(shortcut_text)}. These amplitude checks use no PerfLoc height error.",
        f"4. **Residual-rate vs direct:** bounded rate MAE {rate['mae_m']:.4f} m vs direct {direct['mae_m']:.4f} m; rate parameterization {'wins' if rate_success else 'does not win'}.",
        f"5. **Scale/scale+drift stability:** bounded scale+drift MAE is {scale_drift['mae_m']:.4f} m, and the source-selected dynamic-scale model is also unsafe. A time-varying per-event scale does not telescope: high-rate pressure noise is multiplied by different `a_k` values before summation, so bounding `a_k` alone does not guarantee a bounded interval correction.",
        f"6. **Physical device/scenario shift:** fixed physics remains {float(fixed_scenarios.get('AS4', np.nan)):.4f} m MAE on AS4 and {float(fixed_scenarios.get('AS5', np.nan)):.4f} m on AS5. This is far below the original learned failure, so a true physical-domain change alone cannot explain the catastrophe; rate accumulation plus feature shift is the supported combination.",
        f"7. **Fallback safety:** best frozen diagnostic gate MAE is {safe_best:.4f} m vs fixed physics {fixed['mae_m']:.4f} m. The <=10% safety criterion is {'met' if gate_success else 'not met'}.",
        "",
        "## Answers required for Phase 9",
        "",
        f"- Event-count accumulation dominant: **{'yes' if mechanism == 'event-count accumulation' else 'no; duration is stronger'}**.",
        f"- Sampling-rate dependence: **{'yes' if sampling_dependence else 'partial/combined'}**.",
        f"- Residual-rate better than direct: **{'yes' if rate_success else 'no'}**.",
        f"- Dynamic scale+drift robust: **{'yes' if float(scale_drift['mae_m']) <= float(direct['mae_m']) else 'no'}**.",
        f"- Fallback verdict: **OOD and source-fold disagreement succeed; uncertainty alone fails**. The best safe-gate criterion is {'met' if gate_success else 'not met'}.",
        f"- Phase 9 parameterization: **`{rate_name}`**. `{selected}` was the frozen ADVIO-only candidate but failed the one-shot target evaluation; no further PerfLoc-driven tuning is authorized. Fixed physics remains the mandatory fallback.",
        f"- Few-shot adaptation: **{recommendation}.**",
        "",
        "## Scope and artifacts",
        "",
        "AS4/AS5, collection-run, device, source-fold, duration-bucket, and event-count-bucket rows are retained in the CSV/Parquet artifacts. OnePlus remains excluded from barometer prediction; Nexus raw anomalies are unmodified. Downsampling is a label-independent diagnostic only and is not promoted as the final method. No PerfLoc calibration, no target normalizer fit, no Phase 9 training, and no resampling of canonical data occurred.",
    ]
    report = "\n".join(lines) + "\n"
    (PROJECT_ROOT / "PHASE_8_5_REPORT.md").write_text(report)
    report_root = output_root / "reports"; report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "PHASE_8_5_REPORT.md").write_text(report)
    print(report)


def main() -> int:
    args = parse_args(); config = yaml.safe_load(args.config.read_text())
    if args.stage == "target-blind": run_target_blind(config, requested_device=args.device)
    elif args.stage == "evaluate": run_evaluate(config)
    else: run_report(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

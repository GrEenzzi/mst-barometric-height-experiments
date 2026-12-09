#!/usr/bin/env python3
"""Run Phase 10A ADVIO-only native-event height factor fusion."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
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

import evaluate_phase8_5 as phase8_5
from barofusion.evaluation.fusion_metrics import fusion_metric_row
from barofusion.fusion.height_factor_graph import (
    build_height_system,
    interpolate_vio_at_events,
    sanitize_variance,
)
from barofusion.fusion.robust_solver import (
    SingularHeightSystemError,
    solve_height_system,
)
from barofusion.preprocessing.normalization import NormalizerState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs/experiments/phase10a_advio_fusion.yaml",
    )
    parser.add_argument("--device")
    return parser.parse_args()


def _paths() -> tuple[Path, Path]:
    paths = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    return Path(paths["processed_root"]), Path(paths["output_root"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_signature(processed_root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = total = 0
    for dataset in ("advio", "perfloc"):
        for path in sorted(item for item in (processed_root / dataset).rglob("*") if item.is_file()):
            relative = path.relative_to(processed_root).as_posix()
            checksum = _sha256(path)
            size = path.stat().st_size
            digest.update(f"{relative}\t{size}\t{checksum}\n".encode())
            count += 1; total += size
    return {"file_count": count, "total_bytes": total, "sha256": digest.hexdigest()}


def _load_phase7(
    config: dict[str, Any], *, output_root: Path, fold: str, backbone: str,
    variance: str, role: str, label_access: bool,
) -> pd.DataFrame:
    path = output_root / str(config["phase7_prediction_template"]).format(
        backbone=backbone, variance=variance, fold=fold, role=role
    ).removeprefix("outputs/")
    blind_columns = [
        "fold", "sequence_id", "event_index", "timestamp_s", "delta_t_s",
        "physical_delta_height_m", "predicted_residual_mean_m",
        "event_variance_uncalibrated_m2", "event_variance_global_calibrated_m2",
        "pressure_anomaly_flag",
    ]
    available = set(pd.read_csv(path, nrows=0).columns)
    columns = [column for column in blind_columns if column in available]
    columns += (["reference_delta_height_m", "target_residual_m"] if label_access else [])
    frame = pd.read_csv(path, usecols=columns)
    if role == "test" and label_access:
        raise ValueError("outer-test prediction loader must remain reference-blind")
    return frame


def _longest_consecutive(frame: pd.DataFrame, valid: np.ndarray) -> pd.DataFrame:
    eligible = frame.loc[valid].sort_values("baro_event_index").copy()
    if eligible.empty:
        return eligible
    index = eligible["baro_event_index"].to_numpy(int)
    breaks = np.flatnonzero(np.diff(index) != 1) + 1
    pieces = np.split(np.arange(len(eligible)), breaks)
    longest = max(pieces, key=len)
    return eligible.iloc[longest].copy()


def _sequence_inputs(
    events: pd.DataFrame,
    *,
    processed_root: Path,
    sequence: str,
    maximum_gap_s: float,
    ignore_tracking_flag: bool,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    frame = events.loc[events["sequence_id"].astype(str) == sequence].sort_values("baro_event_index").copy()
    if frame.empty:
        raise ValueError(f"missing canonical event sequence: {sequence}")
    sequence_root = processed_root / str(frame["sequence_relative_path"].iloc[0])
    vio = pd.read_parquet(
        sequence_root / "vio.parquet",
        columns=["timestamp_s", "z_m", "tracking_valid"],
    ).sort_values("timestamp_s")
    tracking = np.ones(len(vio), dtype=bool) if ignore_tracking_flag else vio["tracking_valid"].fillna(False).to_numpy(bool)
    interpolation = interpolate_vio_at_events(
        frame["timestamp_s"], vio["timestamp_s"], vio["z_m"], tracking,
        maximum_gap_s=maximum_gap_s,
    )
    pressure_valid = frame["pressure_valid"].fillna(False).to_numpy(bool)
    selected = _longest_consecutive(frame, interpolation.valid & pressure_valid)
    if len(selected) < 3:
        raise ValueError(f"fewer than three contiguous VIO-aligned barometer events: {sequence}")
    positions = frame.index.get_indexer(selected.index)
    vio_height = interpolation.height_m[positions]
    gaps = interpolation.interpolation_gap_s[positions]
    blind = {
        "timestamp_s": selected["timestamp_s"].to_numpy(float),
        "event_index": selected["baro_event_index"].to_numpy(int),
        "vio_height_m": vio_height,
        "vio_delta_m": np.diff(vio_height),
        "physical_delta_m": selected["physical_delta_height_m"].to_numpy(float)[1:],
        "pressure_anomaly": selected["pressure_anomaly_flag"].fillna(False).to_numpy(bool)[1:],
        "interpolation_gap_s": gaps,
    }
    evaluation = {
        "reference_height_m": selected["reference_height_at_event_m"].to_numpy(float),
    }
    audit = {
        "source_event_count": len(frame),
        "selected_event_count": len(selected),
        "dropped_event_count": len(frame) - len(selected),
        "interpolation_gap_median_s": float(np.median(gaps)),
        "interpolation_gap_max_s": float(np.max(gaps)),
        "tracking_flag_ignored_for_stress": bool(ignore_tracking_flag),
    }
    return selected, blind, evaluation, audit


def _validation_vio_variance(
    events: pd.DataFrame, *, processed_root: Path, sequences: list[str], maximum_gap_s: float
) -> tuple[float, int]:
    errors: list[float] = []
    for sequence in sequences:
        try:
            selected, data, evaluation, _ = _sequence_inputs(
                events, processed_root=processed_root, sequence=sequence,
                maximum_gap_s=maximum_gap_s, ignore_tracking_flag=False,
            )
        except ValueError:
            # A validation sequence with globally invalid ARKit tracking (the
            # known advio-23 case) cannot calibrate a VIO covariance.
            continue
        reference = evaluation["reference_height_m"]
        errors.extend((data["vio_delta_m"] - np.diff(reference)).tolist())
    values = np.asarray(errors, float)
    if not len(values):
        raise ValueError("no tracking-valid validation VIO increments")
    return float(np.mean(np.square(values))), int(len(values))


def _validation_mean_variance(frame: pd.DataFrame) -> tuple[float, int]:
    predicted = frame["physical_delta_height_m"].to_numpy(float) + frame["predicted_residual_mean_m"].to_numpy(float)
    error = predicted - frame["reference_delta_height_m"].to_numpy(float)
    return float(np.mean(np.square(error))), int(len(error))


def _bounded_rate_predictions(
    config: dict[str, Any], *, events: pd.DataFrame, output_root: Path,
    split: dict[str, Any], device: torch.device,
) -> tuple[dict[str, pd.DataFrame], dict[str, tuple[float, int]]]:
    predictions: dict[str, pd.DataFrame] = {}
    validation_variance: dict[str, tuple[float, int]] = {}
    for fold_spec in split["folds"]:
        fold = str(fold_spec["fold_id"])
        normalizer = NormalizerState.load(output_root / "audits/normalizers" / f"{fold}.json")
        model, provenance, calibration = phase8_5._new_model(
            output_root, experiment="bounded_residual_rate", fold=fold,
            seed=int(config.get("source_seed", 260730)),
            normalizer=normalizer, device=device,
        )
        if provenance["parameterization"] != "bounded_residual_rate":
            raise ValueError("bounded-rate provenance mismatch")
        bias_rate = float(calibration["global_bias_rate_frozen_mps"])
        rows: list[pd.DataFrame] = []
        for sequence in fold_spec["test_groups"]:
            source = events.loc[events["sequence_id"].astype(str) == str(sequence)]
            prepared, features = phase8_5._prepare_event_rows(source, normalizer)
            residual = phase8_5._predict_new(model, features, device)
            packed = prepared[["sequence_id", "baro_event_index", "delta_t_s"]].copy()
            packed["predicted_residual_mean_m"] = residual + bias_rate * packed["delta_t_s"].to_numpy(float)
            rows.append(packed)
        predictions[fold] = pd.concat(rows, ignore_index=True)
        checkpoint_root = output_root / str(config["phase8_5_checkpoint_template"]).format(fold=fold).removeprefix("outputs/")
        validation = pd.read_parquet(
            checkpoint_root / "validation_predictions.parquet",
            columns=["target_residual_m", "predicted_residual_val_bias_corrected_m"],
        )
        error = validation["predicted_residual_val_bias_corrected_m"].to_numpy(float) - validation["target_residual_m"].to_numpy(float)
        validation_variance[fold] = (float(np.mean(np.square(error))), int(len(error)))
        del model
    return predictions, validation_variance


def _phase12c_factorial_predictions(
    config: dict[str, Any], *, output_root: Path, split: dict[str, Any]
) -> tuple[
    dict[str, dict[str, pd.DataFrame]],
    dict[str, dict[str, tuple[float, int]]],
]:
    """Load Phase 12C means and validation-only static variances."""

    conditions = list(map(str, config.get("phase12c_factorial_means", [])))
    if not conditions:
        return {}, {}
    seed = int(config["source_seed"])
    predictions: dict[str, dict[str, pd.DataFrame]] = {}
    validation_variance: dict[str, dict[str, tuple[float, int]]] = {}
    for condition in conditions:
        predictions[condition] = {}
        validation_variance[condition] = {}
        for fold_spec in split["folds"]:
            fold = str(fold_spec["fold_id"])
            checkpoint_root = (
                output_root
                / "phase12c/checkpoints"
                / condition
                / "native"
                / fold
                / f"seed_{seed}"
            )
            validation = pd.read_parquet(
                checkpoint_root / "validation_predictions.parquet",
                columns=["target_residual_m", "predicted_residual_m"],
            )
            error = (
                validation["predicted_residual_m"].to_numpy(float)
                - validation["target_residual_m"].to_numpy(float)
            )
            validation_variance[condition][fold] = (
                float(np.mean(np.square(error))),
                int(len(error)),
            )
            prediction_path = (
                output_root
                / "phase12c/predictions/factorial_events"
                / f"{condition}__native__native__{fold}__seed_{seed}.parquet"
            )
            prediction = pd.read_parquet(
                prediction_path,
                columns=[
                    "sequence_id",
                    "event_index",
                    "learned_correction_m",
                ],
            ).rename(
                columns={"learned_correction_m": "predicted_residual_mean_m"}
            )
            predictions[condition][fold] = prediction
    return predictions, validation_variance


def _prediction_lookup(frame: pd.DataFrame, sequence: str) -> pd.DataFrame:
    result = frame.loc[frame["sequence_id"].astype(str) == sequence].copy()
    if result.empty:
        raise ValueError(f"missing out-of-fold predictions for {sequence}")
    result = result.set_index("event_index")
    if not result.index.is_unique:
        raise ValueError(f"duplicate event predictions for {sequence}")
    return result


def _method_inputs(
    method: dict[str, Any], *, data: dict[str, np.ndarray],
    mlp: pd.DataFrame, full: pd.DataFrame, bounded: pd.DataFrame,
    calibration: dict[str, Any], safety: dict[str, float], fixed: dict[str, float],
    seed: int, factorial: dict[str, pd.DataFrame] | None = None,
) -> tuple[np.ndarray | None, Any | None, np.ndarray, np.ndarray, str]:
    mean = str(method["mean"])
    covariance = str(method["covariance"])
    event_index = data["event_index"][1:]
    physical = data["physical_delta_m"]
    if mean == "none":
        return None, None, np.full(len(physical), calibration["vio_variance_m2"]), np.ones(len(physical), bool), ""
    if mean == "fixed_physics":
        delta = physical
        prediction = None
        static = calibration["physics_static_variance_m2"]
    elif mean == "barometer_mlp":
        prediction = mlp.loc[event_index]
        delta = physical + prediction["predicted_residual_mean_m"].to_numpy(float)
        static = calibration["mlp_static_variance_m2"]
    elif mean == "full_tcn_gru":
        prediction = full.loc[event_index]
        delta = physical + prediction["predicted_residual_mean_m"].to_numpy(float)
        static = calibration["full_static_variance_m2"]
    elif mean == "bounded_residual_rate":
        prediction = bounded.loc[event_index]
        delta = physical + prediction["predicted_residual_mean_m"].to_numpy(float)
        static = calibration["bounded_static_variance_m2"]
    elif factorial is not None and mean in factorial:
        prediction = factorial[mean].loc[event_index]
        delta = physical + prediction["predicted_residual_mean_m"].to_numpy(float)
        static = calibration[f"{mean}_static_variance_m2"]
    else:
        raise ValueError(f"unknown mean: {mean}")
    if covariance == "fixed":
        raw = np.full(len(delta), fixed["barometer_variance_m2"])
    elif covariance == "validation_static":
        raw = np.full(len(delta), static)
    elif covariance == "dynamic_raw":
        if prediction is None or mean not in {"barometer_mlp", "full_tcn_gru"}:
            raise ValueError("dynamic variance requires a probabilistic learned mean")
        raw = prediction["event_variance_uncalibrated_m2"].to_numpy(float)
    elif covariance in {"dynamic_validation_calibrated", "dynamic_validation_calibrated_shuffled"}:
        if prediction is None or mean not in {"barometer_mlp", "full_tcn_gru"}:
            raise ValueError("calibrated dynamic variance requires a probabilistic learned mean")
        raw = prediction["event_variance_global_calibrated_m2"].to_numpy(float)
        if covariance.endswith("shuffled"):
            raw = raw[np.random.default_rng(seed).permutation(len(raw))]
    elif covariance == "validation_dynamic_constant_mean":
        prefix = "mlp" if mean == "barometer_mlp" else "full"
        raw = np.full(len(delta), calibration[f"{prefix}_validation_dynamic_mean_m2"])
    else:
        raise ValueError(f"unknown covariance: {covariance}")
    variance = sanitize_variance(
        raw, floor_m2=safety["floor_m2"], ceiling_m2=safety["ceiling_m2"],
        anomaly_mask=data["pressure_anomaly"], anomaly_floor_m2=safety["anomaly_floor_m2"],
    )
    valid = ~data["pressure_anomaly"] if method.get("anomaly_policy", "include") == "exclude" else np.ones(len(delta), bool)
    vio_variance = np.full(
        len(delta),
        fixed["vio_variance_m2"] if covariance == "fixed" else calibration["vio_variance_m2"],
    )
    return delta, variance, vio_variance, valid, covariance


def _factor_rows(
    *, fold: str, sequence: str, method_name: str, system: Any, solution: Any,
    main_eligible: bool, stress_test: bool,
) -> list[dict[str, Any]]:
    rows = []
    for index in range(system.design.shape[0]):
        rows.append({
            "fold": fold, "sequence_id": sequence, "method": method_name,
            "main_eligible": main_eligible, "stress_test": stress_test,
            "factor_type": str(system.factor_type[index]),
            "event_index": int(system.event_index[index]),
            "residual_m": float(solution.residual_m[index]),
            "normalized_residual": float(solution.normalized_residual[index]),
            "base_variance_m2": float(system.variance[index]),
            "robust_weight": float(solution.robust_weight[index]),
            "final_information_weight": float(solution.final_information_weight[index]),
        })
    return rows


def run(config: dict[str, Any], requested_device: str | None) -> None:
    processed_root, output_root = _paths()
    before = _canonical_signature(processed_root)
    phase5 = json.loads((output_root / "audits/phase5_canonical_source_integrity.json").read_text())["after"]
    if before != phase5:
        raise RuntimeError("canonical processed data do not match Phase 5 baseline")
    split = yaml.safe_load((PROJECT_ROOT / str(config["frozen_split"])).read_text())
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    events = events.loc[events["dataset_id"] == "ADVIO"].copy()
    device = torch.device(requested_device or config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA is unavailable")
    bounded_predictions, bounded_validation = _bounded_rate_predictions(
        config, events=events, output_root=output_root, split=split, device=device
    )
    factorial_predictions, factorial_validation = _phase12c_factorial_predictions(
        config, output_root=output_root, split=split
    )
    artifact_namespace = str(config.get("artifact_namespace", "phase10a"))
    metric_prefix = str(config.get("metric_prefix", "phase10a"))
    artifact_base = output_root / str(config.get("artifact_output_root", ""))
    prediction_root = artifact_base / "predictions" / artifact_namespace
    metric_root = artifact_base / "metrics"
    audit_root = artifact_base / "audits"
    figure_root = artifact_base / "figures" / artifact_namespace
    log_root = artifact_base / "logs" / artifact_namespace
    for path in (prediction_root, metric_root, audit_root, figure_root, log_root):
        path.mkdir(parents=True, exist_ok=True)
    (log_root / "config_snapshot.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    all_metrics: list[dict[str, Any]] = []
    all_factors: list[dict[str, Any]] = []
    all_solver_trace: list[dict[str, Any]] = []
    covariance_audit: dict[str, Any] = {"folds": {}, "test_reference_used_for_fit": False}
    phase7_calibration = pd.read_csv(output_root / "metrics/phase7_calibration.csv")
    test_frames: dict[str, dict[str, pd.DataFrame]] = {}
    for fold_spec in split["folds"]:
        fold = str(fold_spec["fold_id"])
        validation_groups = list(map(str, fold_spec["validation_groups"]))
        test_groups = list(map(str, fold_spec["test_groups"]))
        if set(validation_groups) & set(test_groups):
            raise ValueError("sequence crossed validation/test boundary")
        mlp_validation = _load_phase7(
            config, output_root=output_root, fold=fold, backbone="barometer_mlp",
            variance="heteroscedastic", role="validation", label_access=True,
        )
        full_variance_type = str(config.get("full_variance_type", "fixed"))
        full_validation = _load_phase7(
            config, output_root=output_root, fold=fold, backbone="full",
            variance=full_variance_type, role="validation", label_access=True,
        )
        mlp_test = _load_phase7(
            config, output_root=output_root, fold=fold, backbone="barometer_mlp",
            variance="heteroscedastic", role="test", label_access=False,
        )
        full_test = _load_phase7(
            config, output_root=output_root, fold=fold, backbone="full",
            variance=full_variance_type, role="test", label_access=False,
        )
        def dynamic_alpha(backbone: str) -> float:
            row = phase7_calibration.loc[
                (phase7_calibration["fold"].astype(str) == fold)
                & (phase7_calibration["backbone"] == backbone)
                & (phase7_calibration["variance_type"] == "heteroscedastic")
                & (phase7_calibration["strategy"] == "frozen_mean")
                & (phase7_calibration["calibration_scope"] == "event_global")
                & (phase7_calibration["seed"].astype(int) == int(config.get("source_seed", 260730)))
            ]
            if len(row) != 1 or row.iloc[0]["fit_split_role"] != "validation":
                raise ValueError(
                    f"missing unique validation-only Phase 7 event calibration for {fold}/{backbone}"
                )
            return float(row.iloc[0]["alpha"])

        mlp_dynamic_alpha = dynamic_alpha("barometer_mlp")
        mlp_validation["event_variance_global_calibrated_m2"] = (
            mlp_validation["event_variance_uncalibrated_m2"].to_numpy(float) * mlp_dynamic_alpha
        )
        full_dynamic_alpha = None
        if full_variance_type == "heteroscedastic":
            full_dynamic_alpha = dynamic_alpha("full")
            full_validation["event_variance_global_calibrated_m2"] = (
                full_validation["event_variance_uncalibrated_m2"].to_numpy(float)
                * full_dynamic_alpha
            )
        physics_validation = events.loc[
            events["sequence_id"].isin(validation_groups) & events["event_training_valid"].fillna(False)
        ]
        physics_error = (
            physics_validation["physical_delta_height_m"].to_numpy(float)
            - physics_validation["reference_delta_height_m"].to_numpy(float)
        )
        vio_variance, vio_count = _validation_vio_variance(
            events, processed_root=processed_root, sequences=validation_groups,
            maximum_gap_s=float(config["data"]["maximum_vio_interpolation_gap_s"]),
        )
        mlp_variance, mlp_count = _validation_mean_variance(mlp_validation)
        full_variance, full_count = _validation_mean_variance(full_validation)
        calibration = {
            "fit_groups": validation_groups,
            "outer_test_groups_excluded": test_groups,
            "vio_variance_m2": vio_variance,
            "vio_fit_event_count": vio_count,
            "physics_static_variance_m2": float(np.mean(np.square(physics_error))),
            "physics_fit_event_count": int(len(physics_error)),
            "mlp_static_variance_m2": mlp_variance,
            "mlp_fit_event_count": mlp_count,
            "full_static_variance_m2": full_variance,
            "full_fit_event_count": full_count,
            "bounded_static_variance_m2": bounded_validation[fold][0],
            "bounded_fit_event_count": bounded_validation[fold][1],
            "mlp_validation_dynamic_mean_m2": float(mlp_validation["event_variance_global_calibrated_m2"].mean()),
            "full_validation_dynamic_mean_m2": (
                float(full_validation["event_variance_global_calibrated_m2"].mean())
                if full_dynamic_alpha is not None else float("nan")
            ),
            "phase7_dynamic_variance_alpha": mlp_dynamic_alpha,
            "phase7_full_dynamic_variance_alpha": full_dynamic_alpha,
            "phase7_dynamic_variance_alpha_source": "outputs/metrics/phase7_calibration.csv:event_global:validation",
            "reference_access_role": "validation_only",
        }
        for condition, fold_values in factorial_validation.items():
            calibration[f"{condition}_static_variance_m2"] = fold_values[fold][0]
            calibration[f"{condition}_fit_event_count"] = fold_values[fold][1]
        covariance_audit["folds"][fold] = calibration
        test_frames[fold] = {"mlp": mlp_test, "full": full_test, "bounded": bounded_predictions[fold]}
        for sequence in test_groups:
            stress = sequence in config["data"]["stress_test_sequences"]
            main_eligible = sequence not in config["data"]["main_excluded_sequences"]
            try:
                selected, data, evaluation, alignment = _sequence_inputs(
                    events, processed_root=processed_root, sequence=sequence,
                    maximum_gap_s=float(config["data"]["maximum_vio_interpolation_gap_s"]),
                    ignore_tracking_flag=stress,
                )
            except ValueError as error:
                all_metrics.append({
                    "fold": fold, "sequence_id": sequence, "method": "alignment_failure",
                    "main_eligible": False, "stress_test": stress, "failure_rate": 1.0,
                    "failure_reason": str(error),
                })
                continue
            mlp = _prediction_lookup(mlp_test, sequence)
            full = _prediction_lookup(full_test, sequence)
            bounded = _prediction_lookup(bounded_predictions[fold].rename(columns={"baro_event_index": "event_index"}), sequence)
            factorial = {
                condition: _prediction_lookup(
                    fold_predictions[fold], sequence
                )
                for condition, fold_predictions in factorial_predictions.items()
            }
            for method in config["methods"]:
                method_name = str(method["name"])
                baro_delta, variance, vio_variance_array, baro_valid, covariance_name = _method_inputs(
                    method, data=data, mlp=mlp, full=full,
                    bounded=bounded, calibration=calibration,
                    safety={key: float(value) for key, value in config["variance_safety"].items()},
                    fixed={key: float(value) for key, value in config["fixed_covariance"].items()},
                    seed=int(config["seed"]) + int(sequence.split("-")[-1]),
                    factorial=factorial,
                )
                system = build_height_system(
                    data["vio_delta_m"], vio_variance_array,
                    initial_height_m=float(data["vio_height_m"][0]),
                    initial_variance_m2=float(config["solver"]["initial_variance_m2"]),
                    barometer_delta_m=baro_delta,
                    barometer_variance_m2=None if variance is None else variance.clipped_variance,
                    barometer_valid=None if variance is None else baro_valid,
                )
                try:
                    solution = solve_height_system(
                        system, robust=bool(method["robust"]),
                        huber_delta=float(config["solver"]["huber_delta"]),
                        maximum_iterations=int(config["solver"]["maximum_iterations"]),
                        tolerance=float(config["solver"]["tolerance"]),
                    )
                except SingularHeightSystemError as error:
                    all_metrics.append({
                        "fold": fold, "sequence_id": sequence, "method": method_name,
                        "main_eligible": main_eligible, "stress_test": stress,
                        "failure_rate": 1.0, "failure_reason": str(error),
                    })
                    continue
                row = fusion_metric_row(
                    data["timestamp_s"], solution.height_m,
                    evaluation["reference_height_m"],
                )
                vio_mask = system.factor_type == "vio"
                baro_mask = system.factor_type == "barometer"
                row.update({
                    "fold": fold, "sequence_id": sequence, "method": method_name,
                    "mean_model": method["mean"], "covariance_model": covariance_name,
                    "robust": bool(method["robust"]), "anomaly_policy": method.get("anomaly_policy", "include"),
                    "main_method": bool(method["main"]), "main_eligible": main_eligible,
                    "stress_test": stress,
                    "failure_rate": 0.0 if solution.converged else 1.0,
                    "failure_reason": "" if solution.converged else "robust_irls_nonconvergence",
                    "solver_converged": solution.converged, "solver_iterations": solution.iterations,
                    "optimization_residual_rms_m": float(np.sqrt(np.mean(np.square(solution.residual_m)))),
                    "barometer_normalized_residual_rms": float(np.sqrt(np.mean(np.square(solution.normalized_residual[baro_mask])))) if baro_mask.any() else float("nan"),
                    "vio_normalized_residual_rms": float(np.sqrt(np.mean(np.square(solution.normalized_residual[vio_mask])))),
                    "barometer_factor_count": int(baro_mask.sum()), "vio_factor_count": int(vio_mask.sum()),
                    "variance_clipping_rate": float(variance.clipped.mean()) if variance is not None else 0.0,
                    "variance_floor_rate": float(np.mean(variance.clipping_reason == "variance_floor")) if variance is not None else 0.0,
                    "variance_ceiling_rate": float(np.mean(variance.clipping_reason == "variance_ceiling")) if variance is not None else 0.0,
                    "anomaly_event_count": int(data["pressure_anomaly"].sum()),
                    **alignment,
                })
                all_metrics.append(row)
                if bool(config.get("record_solver_trace", False)):
                    for trace_iteration, (solution_change, weight_change) in enumerate(
                        zip(
                            solution.solution_change_history_m,
                            solution.robust_weight_change_history,
                            strict=True,
                        ),
                        start=1,
                    ):
                        all_solver_trace.append(
                            {
                                "fold": fold,
                                "sequence_id": sequence,
                                "method": method_name,
                                "iteration": trace_iteration,
                                "maximum_solution_change_m": solution_change,
                                "maximum_robust_weight_change": weight_change,
                                "converged": solution.converged,
                                "terminal_iteration": solution.iterations,
                            }
                        )
                all_factors.extend(_factor_rows(
                    fold=fold, sequence=sequence, method_name=method_name,
                    system=system, solution=solution, main_eligible=main_eligible,
                    stress_test=stress,
                ))
                prediction = pd.DataFrame({
                    "fold": fold, "sequence_id": sequence, "method": method_name,
                    "event_index": data["event_index"], "timestamp_s": data["timestamp_s"],
                    "vio_height_m": data["vio_height_m"], "fused_height_m": solution.height_m,
                    "reference_height_m_evaluation_only": evaluation["reference_height_m"],
                    "vio_interpolation_gap_s": data["interpolation_gap_s"],
                })
                if variance is not None:
                    prediction["barometer_delta_mean_m"] = np.r_[np.nan, baro_delta]
                    prediction["barometer_raw_variance_m2"] = np.r_[np.nan, variance.raw_variance]
                    prediction["barometer_calibrated_variance_m2"] = np.r_[np.nan, variance.calibrated_variance]
                    prediction["barometer_clipped_variance_m2"] = np.r_[np.nan, variance.clipped_variance]
                    prediction["barometer_variance_clipped"] = np.r_[False, variance.clipped]
                    prediction["barometer_variance_clipping_reason"] = np.concatenate(
                        [np.asarray([""], dtype=object), variance.clipping_reason]
                    )
                    information = np.full(len(prediction), np.nan)
                    baro_rows = np.flatnonzero(baro_mask)
                    information[system.event_index[baro_rows]] = solution.final_information_weight[baro_rows]
                    prediction["barometer_final_information_weight"] = information
                target = prediction_root / fold
                target.mkdir(parents=True, exist_ok=True)
                prediction.to_parquet(target / f"{sequence}__{method_name}.parquet", index=False)
    metrics = pd.DataFrame(all_metrics)
    factors = pd.DataFrame(all_factors)
    metrics.to_csv(metric_root / f"{metric_prefix}_sequence_metrics.csv", index=False)
    factors.to_csv(metric_root / f"{metric_prefix}_fusion.csv", index=False)
    if bool(config.get("record_solver_trace", False)):
        pd.DataFrame(all_solver_trace).to_csv(
            metric_root / f"{metric_prefix}_solver_trace.csv", index=False
        )
    main = metrics.loc[metrics["main_eligible"].fillna(False) & (metrics["failure_rate"] == 0)].copy()
    ablation = main.groupby(
        ["method", "mean_model", "covariance_model", "robust", "anomaly_policy", "main_method"], as_index=False
    ).agg(
        sequence_count=("sequence_id", "nunique"),
        macro_vertical_ate_m=("vertical_ate_m", "mean"),
        macro_vertical_rmse_m=("vertical_rmse_m", "mean"),
        macro_endpoint_error_m=("endpoint_height_error_m", "mean"),
        macro_maximum_error_m=("maximum_absolute_height_error_m", "mean"),
        failure_rate=("failure_rate", "mean"),
        variance_clipping_rate=("variance_clipping_rate", "mean"),
        optimization_residual_rms_m=("optimization_residual_rms_m", "mean"),
    )
    baseline = main.loc[main["method"] == "vio_only", ["sequence_id", "vertical_ate_m", "endpoint_height_error_m"]].rename(
        columns={"vertical_ate_m": "vio_vertical_ate_m", "endpoint_height_error_m": "vio_endpoint_error_m"}
    )
    comparisons = main.merge(baseline, on="sequence_id", how="left", validate="many_to_one")
    majority = comparisons.groupby("method", as_index=False).agg(
        sequences_better_ate=("vertical_ate_m", lambda value: int(np.sum(value.to_numpy(float) < comparisons.loc[value.index, "vio_vertical_ate_m"].to_numpy(float)))),
        sequences_better_endpoint=("endpoint_height_error_m", lambda value: int(np.sum(value.to_numpy(float) < comparisons.loc[value.index, "vio_endpoint_error_m"].to_numpy(float)))),
    )
    ablation = ablation.merge(majority, on="method", how="left")
    ablation.to_csv(metric_root / f"{metric_prefix}_covariance_ablation.csv", index=False)
    stress = metrics.loc[metrics["stress_test"].fillna(False) & metrics["vertical_ate_m"].notna()]
    sensitivity_rows = []
    for method, group in main.groupby("method"):
        stress_group = stress.loc[stress["method"] == method]
        stress_ate = float(stress_group["vertical_ate_m"].iloc[0]) if len(stress_group) else float("nan")
        excluded = float(group["vertical_ate_m"].mean())
        included = float(pd.concat([group["vertical_ate_m"], stress_group["vertical_ate_m"]]).mean())
        sensitivity_rows.append({
            "method": method, "main_sequence_count": group["sequence_id"].nunique(),
            "advio23_stress_ate_m": stress_ate,
            "macro_ate_excluding_advio23_m": excluded,
            "macro_ate_including_advio23_stress_m": included,
            "included_minus_excluded_m": included - excluded,
            "advio23_valid_for_main": False,
        })
    pd.DataFrame(sensitivity_rows).to_csv(
        metric_root / f"{metric_prefix}_advio23_sensitivity.csv", index=False
    )
    (audit_root / f"{metric_prefix}_covariance_fit.json").write_text(json.dumps(covariance_audit, indent=2))
    after = _canonical_signature(processed_root)
    integrity = {
        "before": before, "after": after, "identical": before == after,
        "raw_dataset_roots_opened": False, "test_reference_used_in_solver": False,
        "test_reference_used_for_covariance_fit": False,
    }
    (audit_root / f"{metric_prefix}_data_integrity.json").write_text(json.dumps(integrity, indent=2))
    if not integrity["identical"]:
        raise RuntimeError("processed canonical data changed during Phase 10A")
    if bool(config.get("write_figures", True)):
        _figures(main, ablation, prediction_root, figure_root)
    if bool(config.get("write_phase10a_report", True)):
        _report(config, metrics, ablation, output_root)
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    git_dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain=v1"], cwd=PROJECT_ROOT, text=True
    ).strip())
    run_manifest = {
        "phase": "10A", "git_commit_at_run": git_commit,
        "git_dirty_at_run": git_dirty, "seed": int(config["seed"]),
        "seed_count": int(config["seed_count"]), "device": str(device),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
        "config_sha256": hashlib.sha256(
            yaml.safe_dump(config, sort_keys=True).encode()
        ).hexdigest(),
        "split": str(config["frozen_split"]),
        "canonical_data_sha256": before["sha256"],
        "test_reference_used_in_solver": False,
        "test_reference_used_for_covariance_fit": False,
        "candidate_annotations_used": False,
        "phase9b_started": False, "phase9c_started": False,
        "automatic_next_phase_started": False,
    }
    (log_root / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2))
    print(json.dumps({
        "sequence_metric_rows": len(metrics), "factor_rows": len(factors),
        "main_sequences": int(main["sequence_id"].nunique()),
        "methods": int(main["method"].nunique()),
    }, indent=2))


def _figures(main: pd.DataFrame, ablation: pd.DataFrame, prediction_root: Path, figure_root: Path) -> None:
    ordered = ablation.sort_values("macro_vertical_ate_m")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(ordered["method"], ordered["macro_vertical_ate_m"])
    ax.set(ylabel="macro vertical ATE (m)", title="ADVIO Phase 10A native-event height fusion")
    ax.tick_params(axis="x", rotation=70); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
    fig.savefig(figure_root / "macro_vertical_ate.png", dpi=180); plt.close(fig)
    baseline = main.loc[main["method"] == "vio_only", ["sequence_id", "vertical_ate_m"]].rename(columns={"vertical_ate_m": "vio"})
    selected = main.loc[main["method"].isin(["physics_static", "mlp_static", "bounded_rate_static", "mlp_dynamic_calibrated"])]
    paired = selected.merge(baseline, on="sequence_id")
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, group in paired.groupby("method"):
        ax.scatter(group["vio"], group["vertical_ate_m"], label=method, alpha=0.8)
    limit = max(paired["vio"].max(), paired["vertical_ate_m"].max())
    ax.plot([0, limit], [0, limit], "k--", linewidth=1)
    ax.set(xlabel="VIO-only vertical ATE (m)", ylabel="fused vertical ATE (m)", title="Complete-sequence comparison")
    ax.legend(fontsize=8); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(figure_root / "sequence_ate_comparison.png", dpi=180); plt.close(fig)
    representative = ["advio-01", "advio-06", "advio-22"]
    for sequence in representative:
        matches = list(prediction_root.glob(f"*/{sequence}__*.parquet"))
        if not matches:
            continue
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for method in ("vio_only", "physics_static", "mlp_static", "mlp_dynamic_calibrated"):
            paths = [path for path in matches if path.name == f"{sequence}__{method}.parquet"]
            if not paths:
                continue
            frame = pd.read_parquet(paths[0])
            height = frame["fused_height_m"] - frame["fused_height_m"].iloc[0]
            ax.plot(frame["timestamp_s"], height, label=method)
        reference = pd.read_parquet(matches[0])
        ref = reference["reference_height_m_evaluation_only"] - reference["reference_height_m_evaluation_only"].iloc[0]
        ax.plot(reference["timestamp_s"], ref, "k--", label="reference", linewidth=1.5)
        ax.set(xlabel="time (s)", ylabel="relative canonical z (m)", title=sequence)
        ax.grid(alpha=0.25); ax.legend(fontsize=8, ncol=3); fig.tight_layout()
        fig.savefig(figure_root / f"{sequence}_trajectory.png", dpi=180); plt.close(fig)


def _report(config: dict[str, Any], metrics: pd.DataFrame, ablation: pd.DataFrame, output_root: Path) -> None:
    main = metrics.loc[metrics["main_eligible"].fillna(False) & (metrics["failure_rate"] == 0)].copy()
    table = ablation.set_index("method")
    baseline = table.loc["vio_only"]
    candidates = table.drop(index="vio_only")
    best = candidates.sort_values("macro_vertical_ate_m").iloc[0]
    best_name = str(candidates.sort_values("macro_vertical_ate_m").index[0])
    physics = table.loc["physics_static"]
    mlp = table.loc["mlp_static"]
    dynamic = table.loc["mlp_dynamic_calibrated"]
    shuffled = table.loc["mlp_dynamic_shuffled"]
    constant = table.loc["mlp_dynamic_constant"]
    improved_majority = int(best["sequences_better_ate"]) > int(baseline["sequence_count"]) / 2
    fixed_value = (
        int(physics["sequences_better_ate"]) > int(baseline["sequence_count"]) / 2
        and float(physics["macro_vertical_ate_m"]) < float(baseline["macro_vertical_ate_m"])
    )
    learned_better = float(mlp["macro_vertical_ate_m"]) < float(physics["macro_vertical_ate_m"])
    dynamic_qualified = (
        float(dynamic["macro_vertical_ate_m"]) < float(mlp["macro_vertical_ate_m"])
        and float(dynamic["macro_vertical_ate_m"]) < float(shuffled["macro_vertical_ate_m"])
        and float(dynamic["macro_vertical_ate_m"]) < float(constant["macro_vertical_ate_m"])
    )
    if improved_majority and fixed_value and float(best["macro_vertical_ate_m"]) < float(baseline["macro_vertical_ate_m"]):
        verdict = "Go" if (best_name not in {"mlp_dynamic_calibrated", "mlp_dynamic_raw"} or dynamic_qualified) else "Conditional Go"
    elif float(best["macro_vertical_ate_m"]) < float(baseline["macro_vertical_ate_m"]):
        verdict = "Conditional Go"
    else:
        verdict = "Stop"
    stress = metrics.loc[metrics["stress_test"].fillna(False) & metrics["vertical_ate_m"].notna()]
    stress_vio = stress.loc[stress["method"] == "vio_only", "vertical_ate_m"]
    report = f"""# Phase 10A Report: ADVIO-only Height Factor Fusion

## Verdict

**{verdict}.** Phase 10A completed and no later phase was started. Phase 9B and Phase 9C remain cancelled because the Phase 9A preregistered adaptation gate failed.

The main table contains {int(baseline['sequence_count'])} complete ADVIO sequences with valid ARKit tracking. `advio-23` is excluded from every main aggregate and evaluated only as a forced raw-tracking stress test.

## Main sequence-level result

- VIO-only macro vertical ATE: **{baseline['macro_vertical_ate_m']:.4f} m**; endpoint error: {baseline['macro_endpoint_error_m']:.4f} m.
- Numerically best auxiliary comparison: **{best_name}**, macro vertical ATE **{best['macro_vertical_ate_m']:.4f} m** ({100*(best['macro_vertical_ate_m']/baseline['macro_vertical_ate_m']-1):+.2f}% versus VIO-only), better on {int(best['sequences_better_ate'])}/{int(baseline['sequence_count'])} complete sequences. `full_static` was preregistered as auxiliary and is not promoted to the main contribution.
- Primary supported fusion result, fixed-physics/static: {physics['macro_vertical_ate_m']:.4f} m ({100*(physics['macro_vertical_ate_m']/baseline['macro_vertical_ate_m']-1):+.2f}% versus VIO-only), better on {int(physics['sequences_better_ate'])}/{int(baseline['sequence_count'])} sequences; endpoint error {physics['macro_endpoint_error_m']:.4f} m.
- Barometer MLP/static fusion: {mlp['macro_vertical_ate_m']:.4f} m ({100*(mlp['macro_vertical_ate_m']/physics['macro_vertical_ate_m']-1):+.2f}% versus fixed-physics/static).

## Covariance conclusion

- Dynamic calibrated: {dynamic['macro_vertical_ate_m']:.4f} m.
- Shuffled dynamic covariance: {shuffled['macro_vertical_ate_m']:.4f} m.
- Constant covariance with validation dynamic mean: {constant['macro_vertical_ate_m']:.4f} m.
- Dynamic covariance is **{'qualified by all three controls' if dynamic_qualified else 'not qualified'}**. It is not the default covariance and is not claimed as factor-graph-ready unless it beats static, shuffled, and constant controls.
- Every variance has floor `{config['variance_safety']['floor_m2']}` m2 and ceiling `{config['variance_safety']['ceiling_m2']}` m2. Raw, calibrated, clipped variance, information weight, and clipping reason are stored per event.

## Protocol and safety audit

VIO was interpolated only to native barometer timestamps; pressure was never upsampled. The factor solver accepts no reference trajectory. VIO covariance, static barometer covariance, and dynamic calibration provenance use only each outer fold's validation sequences. Test reference is held in a separate evaluation-only structure and is first consumed by the metric call after optimization. Candidate mode annotations are unused.

Huber IRLS and raw weighted least squares are both retained. For fixed-physics/static, robust ATE is {physics['macro_vertical_ate_m']:.4f} m versus {table.loc['physics_static_nonrobust','macro_vertical_ate_m']:.4f} m without Huber. Anomaly-included/excluded sensitivity is explicit; ADVIO contains no flagged pressure anomalies in the evaluated native-event intervals, so those two policies coincide. The `advio-23` stress VIO-only ATE is {float(stress_vio.iloc[0]) if len(stress_vio) else float('nan'):.3f} m; forced inclusion would make the aggregate scientifically meaningless, so it cannot influence the main verdict.

Source-fold disagreement covariance was not run: the frozen ADVIO artifacts contain one out-of-fold source prediction per test sequence, not five aligned member predictions at every test event. The protocol permits this comparison only where an existing ensemble is available and does not authorize new target-evaluated model fitting.

## Decision answers

1. A majority-sequence fusion improvement is **{'present' if improved_majority else 'absent'}**.
2. Stable fixed-physics fusion value is **{'present' if fixed_value else 'not established'}**.
3. The Barometer MLP mean is **{'better' if learned_better else 'not better'}** than fixed-physics fusion under matched validation-static covariance.
4. Phase 7 dynamic covariance is **{'supported' if dynamic_qualified else 'not supported'}** by static/shuffled/constant controls.
5. `advio-23` remains a tracking-failure stress test and does not alter the main conclusion.
"""
    (PROJECT_ROOT / "PHASE_10A_REPORT.md").write_text(report)
    report_root = output_root / "reports"; report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "PHASE_10A_REPORT.md").write_text(report)


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    run(config, args.device)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One-shot outer ADVIO, fusion, and zero-shot PerfLoc evaluation."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import wilcoxon

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import (
    EXPERIMENT_ROOT,
    load_config,
    load_folds,
    machine_paths,
    require_final_lock,
    sha256_file,
    utc_now,
    write_json,
)
from evaluate_dev import (
    fixed_window_terminal_errors,
    macro_rmse,
    predict,
)
from fusion_protocol import evaluate_static_fusion
from metrics import seed_summary, unit_macro_metrics
from models import build_model, parameter_count
from safe_fusion import apply_gate
from physics_anchor import (
    PhysicsAnchorConfig,
    anchored_fixed_window_terminal_errors,
    apply_cumulative_anchor,
)
from window_data import (
    EVENT_FEATURE_NAMES,
    SCALAR_FEATURE_NAMES,
    SensorStore,
    WindowNormalizer,
    raw_features,
    thinning_indices,
)

sys.path.insert(0, str(EXPERIMENT_ROOT.parents[1] / "src"))
from barofusion.evaluation.paired_statistics import holm_adjust, paired_sequence_statistics
from barofusion.evaluation.partial_r2 import partial_r2


def materialize_features(frame: pd.DataFrame, store: SensorStore) -> pd.DataFrame:
    result = frame.copy()
    scalar_values, event_values = [], []
    for _, row in result.iterrows():
        scalar, event = raw_features(row, store)
        scalar_values.append(scalar.tolist())
        event_values.append(event.tolist())
    result["scalar_feature_values"] = scalar_values
    result["event_feature_values"] = event_values
    return result


def random_thinning_view(frame: pd.DataFrame, *, keep_probability: float = 0.5) -> pd.DataFrame:
    native = frame.loc[frame["sampling_view"].eq("native")].copy()
    timestamps, pressures, anomalies, counts, rates = [], [], [], [], []
    for row in native.itertuples(index=False):
        time_values = np.asarray(row.event_timestamp_s, float)
        pressure_values = np.asarray(row.event_pressure_pa, float)
        anomaly_values = np.asarray(row.event_anomaly, bool)
        seed = int.from_bytes(
            __import__("hashlib").sha256(str(row.window_id).encode()).digest()[:8],
            "little",
        )
        selected = thinning_indices(
            len(time_values), keep_probability=keep_probability, seed=seed
        )
        timestamps.append(time_values[selected].tolist())
        pressures.append(pressure_values[selected].tolist())
        anomalies.append(anomaly_values[selected].tolist())
        counts.append(len(selected))
        rates.append(len(selected) / max(float(row.duration), 1e-12))
    native["sampling_view"] = "random_thinning"
    native["sampling_strategy"] = "fixed_seed_bernoulli_thinning_endpoints_retained"
    native["target_rate_hz"] = keep_probability
    native["event_timestamp_s"] = timestamps
    native["event_pressure_pa"] = pressures
    native["event_anomaly"] = anomalies
    native["event_count"] = counts
    native["realized_event_rate"] = rates
    return native


def load_candidate(
    frozen: dict[str, Any],
    *,
    fold: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[torch.nn.Module, WindowNormalizer, dict[str, Any]]:
    root = EXPERIMENT_ROOT / (
        f"checkpoints/{frozen['checkpoint_stage']}/{frozen['model']}/{fold['fold_id']}"
        f"/seed_{seed}/{frozen['loss_set']}"
    )
    checkpoint = torch.load(root / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    expected_checkpoint_hash = str(
        frozen["checkpoint_sha256"][str(fold["fold_id"])][str(seed)]
    )
    if sha256_file(root / "best_checkpoint.pt") != expected_checkpoint_hash:
        raise RuntimeError(
            f"selected checkpoint changed: {fold['fold_id']}/seed_{seed}"
        )
    provenance = checkpoint["provenance"]
    if provenance["outer_test_sequences_loaded"] or provenance["perfloc_loaded"]:
        raise RuntimeError("selected checkpoint provenance is contaminated")
    normalizer = WindowNormalizer.load(provenance["normalizer_path"])
    model = build_model(
        provenance["model_spec"],
        scalar_dim=len(SCALAR_FEATURE_NAMES),
        event_dim=len(EVENT_FEATURE_NAMES),
        bound_m=float(provenance["source_training_bound_m"]),
        ppn_config=load_config()["ppn"],
        force_linear_head=bool(provenance["force_linear_head"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, normalizer, provenance


def gate_features(
    prediction: pd.DataFrame,
    source: pd.DataFrame,
    *,
    normalizer: WindowNormalizer,
) -> pd.DataFrame:
    keys = ["window_id", "sequence_id", "sampling_view"]
    columns = [
        *keys,
        "event_count",
        "realized_event_rate",
        "duration",
        "event_anomaly",
        "scalar_feature_values",
    ]
    result = prediction.merge(source[columns], on=keys, validate="one_to_one")
    scalar = np.stack(result["scalar_feature_values"].map(np.asarray))
    normalized = normalizer.scalar(scalar)
    names = {name: index for index, name in enumerate(SCALAR_FEATURE_NAMES)}
    result["correction_magnitude"] = np.abs(
        result["prediction_m"] - result["physics_prediction_m"]
    )
    result["ensemble_disagreement"] = result["ensemble_disagreement"].astype(float)
    result["pressure_slope"] = scalar[:, names["pressure_slope_pa_s"]]
    result["pressure_curvature"] = np.abs(scalar[:, names["pressure_curvature_mean"]])
    imu = [names[name] for name in SCALAR_FEATURE_NAMES if name.startswith("imu_rms_")]
    result["imu_activity"] = np.mean(np.abs(scalar[:, imu]), axis=1)
    result["anomaly_score"] = result["event_anomaly"].map(
        lambda value: float(np.mean(np.asarray(value, bool)))
    )
    result["source_ood_score"] = np.mean(np.abs(normalized), axis=1)
    result["predicted_variance"] = result["predicted_variance_m2"]
    return result


ANCHOR_METHODS = {
    "bounded_cumulative_anchor",
    "leaky_cumulative_anchor",
    "full_physics_anchor",
}


def anchor_config_from_calibration(calibration: dict[str, Any]) -> PhysicsAnchorConfig:
    payload = calibration.get("physics_anchor")
    if payload is None:
        raise RuntimeError("locked physics-anchor calibration is missing")
    config = PhysicsAnchorConfig(
        beta=float(payload["beta"]),
        tau_seconds=float(payload["tau_seconds"]),
        max_deviation_m=float(payload["max_deviation_m"]),
        bound_mode=str(payload["bound_mode"]),
    )
    config.validate()
    return config


def apply_locked_method(
    frame: pd.DataFrame,
    source: pd.DataFrame,
    *,
    frozen: dict[str, Any],
    fold: dict[str, Any],
    normalizer: WindowNormalizer,
) -> pd.DataFrame:
    """Apply the locked validation-selected postprocessor without target labels.

    Physics-anchor methods intentionally use scalar beta blending on independent
    fixed-duration windows, while native H=1 atomic increments receive the
    cumulative state.  This matches the validation protocol and avoids applying
    a sequential state to overlapping windows.
    """

    result = frame.copy()
    method = str(frozen["method"])
    calibration = frozen["fold_calibration"][str(fold["fold_id"])]
    result["raw_learned_prediction_m"] = result["prediction_m"]

    if method in {"global_blend", "shrinkage"}:
        coefficient = float(calibration["coefficient"])
        result["gate_strength"] = coefficient
        result["prediction_m"] = result["physics_prediction_m"] + coefficient * (
            result["raw_learned_prediction_m"] - result["physics_prediction_m"]
        )
    elif method == "learned":
        result["gate_strength"] = 1.0
    elif method == "safe_gate":
        gate_path = EXPERIMENT_ROOT / f"checkpoints/safe_gate/{frozen['model']}/{fold['fold_id']}/gate.pkl"
        if not gate_path.is_file():
            raise FileNotFoundError(gate_path)
        if sha256_file(gate_path) != str(calibration["gate_sha256"]):
            raise RuntimeError(f"locked SafeGate changed: {fold['fold_id']}")
        with gate_path.open("rb") as stream:
            fitted = pickle.load(stream)
        features = gate_features(result, source, normalizer=normalizer)
        result["gate_strength"] = apply_gate(fitted, features)
        result["prediction_m"] = result["physics_prediction_m"] + result["gate_strength"] * (
            result["raw_learned_prediction_m"] - result["physics_prediction_m"]
        )
    elif method in ANCHOR_METHODS:
        anchor = anchor_config_from_calibration(calibration)
        result["gate_strength"] = float(anchor.beta)
        # Independent windows: same beta-only local estimator used in validation.
        result["prediction_m"] = result["physics_prediction_m"] + float(anchor.beta) * (
            result["raw_learned_prediction_m"] - result["physics_prediction_m"]
        )

        # Sequential state is legal only for atomic H=1 increments.  Apply it
        # target-blind, per sequence/view, resetting on source-event gaps.
        if "event_horizon" in result.columns:
            h1_mask = result["event_horizon"].eq(1)
        else:
            h1_mask = pd.Series(False, index=result.index)
        if bool(h1_mask.any()):
            atomic = result.loc[h1_mask].copy()
            atomic["__final_anchor_index"] = atomic.index.astype(int)
            atomic["prediction_m"] = atomic["raw_learned_prediction_m"]
            anchored, _ = apply_cumulative_anchor(
                atomic,
                anchor,
                reset_on_index_gap=bool(
                    calibration["physics_anchor"].get("reset_on_index_gap", True)
                ),
            )
            target_index = anchored["__final_anchor_index"].astype(int).to_numpy()
            result.loc[target_index, "prediction_m"] = anchored["prediction_m"].to_numpy(float)
            for column in (
                "anchor_state_before_m",
                "anchor_state_after_m",
                "anchor_unbounded_state_m",
                "anchor_residual_input_m",
                "anchor_decay",
                "anchor_bound_active",
                "anchor_state_reset",
            ):
                if column not in result.columns:
                    result[column] = np.nan if column not in {"anchor_bound_active", "anchor_state_reset"} else False
                result.loc[target_index, column] = anchored[column].to_numpy()
    else:
        raise ValueError(f"unknown locked method: {method}")

    result["predicted_residual_m"] = result["prediction_m"] - result["physics_prediction_m"]
    result["fallback"] = result["gate_strength"] < float(
        load_config()["safe_fusion"]["fallback_gate_threshold"]
    )
    return result


def reapply_anchor_after_seed_ensemble(
    frame: pd.DataFrame,
    *,
    frozen: dict[str, Any],
) -> pd.DataFrame:
    """Reapply nonlinear anchor after seed averaging for the primary ensemble.

    Validation first averages the three seed predictions and then applies the
    cumulative anchor. Hard clipping is nonlinear, so averaging already-anchored
    seed outputs would not be equivalent. This helper restores exact protocol
    parity for the primary three-seed ensemble.
    """

    if str(frozen["method"]) not in ANCHOR_METHODS:
        return frame
    result = frame.copy()
    for fold_id, index in result.groupby("source_fold", sort=False).groups.items():
        calibration = frozen["fold_calibration"][str(fold_id)]
        anchor = anchor_config_from_calibration(calibration)
        idx = list(index)
        result.loc[idx, "gate_strength"] = float(anchor.beta)
        result.loc[idx, "prediction_m"] = (
            result.loc[idx, "physics_prediction_m"].to_numpy(float)
            + float(anchor.beta)
            * (
                result.loc[idx, "raw_learned_prediction_m"].to_numpy(float)
                - result.loc[idx, "physics_prediction_m"].to_numpy(float)
            )
        )
        if "event_horizon" in result.columns:
            h1_idx = result.loc[idx].index[result.loc[idx, "event_horizon"].eq(1)]
        else:
            h1_idx = pd.Index([])
        if len(h1_idx):
            atomic = result.loc[h1_idx].copy()
            atomic["__final_anchor_index"] = atomic.index.astype(int)
            atomic["prediction_m"] = atomic["raw_learned_prediction_m"]
            anchored, _ = apply_cumulative_anchor(
                atomic,
                anchor,
                reset_on_index_gap=bool(
                    calibration["physics_anchor"].get("reset_on_index_gap", True)
                ),
            )
            target_index = anchored["__final_anchor_index"].astype(int).to_numpy()
            result.loc[target_index, "prediction_m"] = anchored["prediction_m"].to_numpy(float)
    result["fallback"] = result["gate_strength"] < float(
        load_config()["safe_fusion"]["fallback_gate_threshold"]
    )
    return result


def paired_payload(base: pd.Series, candidate: pd.Series) -> dict[str, Any]:
    result = paired_sequence_statistics(base, candidate, repetitions=10_000, seed=1_100_314)
    return result.__dict__


def main() -> int:
    config_path, lock_hash = require_final_lock(require_absent_results=True)
    frozen = yaml.safe_load(config_path.read_text())
    if sha256_file(EXPERIMENT_ROOT / "configs/base.yaml") != str(
        frozen["base_config_sha256"]
    ):
        raise RuntimeError("base configuration changed after final lock")
    for name, expected in frozen["script_sha256"].items():
        observed = sha256_file(SCRIPT_ROOT / name)
        if observed != expected:
            raise RuntimeError(f"locked script changed: {name}")
    result_root = EXPERIMENT_ROOT / "results/final_locked"
    result_root.mkdir(parents=True, exist_ok=False)
    write_json(
        result_root / "final_run_started.json",
        {"started_utc": utc_now(), "config_sha256": lock_hash, "run_ordinal": 1},
    )
    environment = os.environ.copy()
    environment.pop("OMP_NUM_THREADS", None)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    build = subprocess.run(
        [
            str(EXPERIMENT_ROOT.parents[1] / ".venv/bin/python"),
            str(SCRIPT_ROOT / "build_cache.py"),
            "--scope",
            "final_locked",
        ],
        cwd=EXPERIMENT_ROOT.parents[1],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    (result_root / "build_cache.stdout").write_text(build.stdout)
    (result_root / "build_cache.stderr").write_text(build.stderr)
    if build.returncode:
        raise RuntimeError("final cache build failed")

    base = load_config()
    folds = load_folds(base)
    seeds = list(map(int, frozen["seeds"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = EXPERIMENT_ROOT / "cache/final_locked"
    sensor_store = SensorStore(EXPERIMENT_ROOT / "cache/sensors")
    advio_blind_rows = []
    perf_blind_rows = []
    efficiency_rows = []
    perfloc_features = materialize_features(
        pd.read_parquet(cache_root / "perfloc/features.parquet"), sensor_store
    )
    perfloc_views = sorted(perfloc_features["sampling_view"].unique())

    for fold_index, fold in enumerate(folds):
        advio_raw = pd.read_parquet(cache_root / f"fold_{fold_index}/test_features.parquet")
        advio_raw = pd.concat(
            [advio_raw, random_thinning_view(advio_raw)], ignore_index=True
        )
        advio_features = materialize_features(advio_raw, sensor_store)
        fold_seed_predictions = []
        fold_seed_perfloc = []
        normalizers = {}
        for seed in seeds:
            model, normalizer, provenance = load_candidate(
                frozen, fold=fold, seed=seed, device=device
            )
            normalizers[seed] = normalizer
            seed_parts = []
            latency = []
            for view in [*base["validation_views"], "random_thinning"]:
                part, milliseconds = predict(
                    model,
                    advio_features,
                    normalizer=normalizer,
                    sensor_root=EXPERIMENT_ROOT / "cache/sensors",
                    seed=seed,
                    view=view,
                    device=device,
                    no_imu=bool(provenance["no_imu"]),
                )
                seed_parts.append(part.drop(columns=["reference_m"]))
                latency.append(milliseconds)
            seed_frame = pd.concat(seed_parts, ignore_index=True)
            seed_frame["seed"] = seed
            seed_frame["source_fold"] = fold["fold_id"]
            fold_seed_predictions.append(seed_frame)

            perf_parts = []
            for view in perfloc_views:
                part, _ = predict(
                    model,
                    perfloc_features,
                    normalizer=normalizer,
                    sensor_root=EXPERIMENT_ROOT / "cache/sensors",
                    seed=seed,
                    view=view,
                    device=device,
                    no_imu=bool(provenance["no_imu"]),
                )
                perf_parts.append(part.drop(columns=["reference_m"]))
            perf_frame = pd.concat(perf_parts, ignore_index=True)
            perf_frame["seed"] = seed
            perf_frame["source_fold"] = fold["fold_id"]
            fold_seed_perfloc.append(perf_frame)
            efficiency_rows.append(
                {
                    "fold": fold["fold_id"],
                    "seed": seed,
                    "parameter_count": parameter_count(model),
                    "approximate_macs_per_window": float(
                        parameter_count(model)
                        * (
                            advio_features.loc[
                                advio_features["sampling_view"].eq("native"),
                                "event_count",
                            ].mean()
                            if provenance["model_spec"]["family"]
                            in {"wr_tcn", "wr_gru", "w_e2e"}
                            else 1.0
                        )
                    ),
                    "training_time_s": float(provenance["training_time_s"]),
                    "best_checkpoint_train_rmse_16s_m": float(
                        provenance["best_checkpoint_train_rmse_16s_m"]
                    ),
                    "train_validation_gap_16s_m": float(
                        provenance["train_validation_gap_16s_m"]
                    ),
                    "peak_gpu_memory_mb": float(
                        provenance.get("peak_gpu_memory_mb", float("nan"))
                    ),
                    "maximum_resident_set_mb": float(
                        provenance.get("maximum_resident_set_mb", float("nan"))
                    ),
                    "inference_latency_ms_per_window": float(np.mean(latency)),
                    "device": str(device),
                }
            )
            del model

        # Disagreement is available to every seed-specific SafeGate invocation.
        keys = ["window_id", "sampling_view"]
        combined = pd.concat(fold_seed_predictions, ignore_index=True)
        disagreement = combined.groupby(keys)["prediction_m"].var(ddof=0).rename("ensemble_disagreement")
        combined = combined.merge(disagreement, on=keys, validate="many_to_one")
        for seed in seeds:
            selected = combined.loc[combined["seed"].eq(seed)].copy()
            selected = apply_locked_method(
                selected,
                advio_features,
                frozen=frozen,
                fold=fold,
                normalizer=normalizers[seed],
            )
            advio_blind_rows.append(selected)

        perf_combined = pd.concat(fold_seed_perfloc, ignore_index=True)
        perf_disagreement = perf_combined.groupby(keys)["prediction_m"].var(ddof=0).rename(
            "ensemble_disagreement"
        )
        perf_combined = perf_combined.merge(perf_disagreement, on=keys, validate="many_to_one")
        for seed in seeds:
            selected = perf_combined.loc[perf_combined["seed"].eq(seed)].copy()
            selected = apply_locked_method(
                selected,
                perfloc_features,
                frozen=frozen,
                fold=fold,
                normalizer=normalizers[seed],
            )
            perf_blind_rows.append(selected)

    advio_blind = pd.concat(advio_blind_rows, ignore_index=True)
    perfloc_blind = pd.concat(perf_blind_rows, ignore_index=True)
    advio_blind.to_parquet(result_root / "advio_predictions_blind.parquet", index=False)
    perfloc_blind.to_parquet(result_root / "perfloc_predictions_blind.parquet", index=False)

    # Labels are first consumed here, after all target-blind predictions exist.
    advio_labels = pd.concat(
        [
            pd.read_parquet(cache_root / f"fold_{fold}/test_labels.parquet")
            for fold in range(5)
        ],
        ignore_index=True,
    )
    random_labels = advio_labels.loc[
        advio_labels["sampling_view"].eq("native")
    ].copy()
    random_labels["sampling_view"] = "random_thinning"
    advio_labels = pd.concat([advio_labels, random_labels], ignore_index=True)
    advio = advio_blind.merge(
        advio_labels.rename(
            columns={"delta_h_reference": "reference_m", "residual_target": "reference_residual_m"}
        ),
        on=["window_id", "sampling_view"],
        how="left",
        validate="many_to_one",
    )
    if advio["reference_m"].isna().any():
        raise RuntimeError("ADVIO final label merge is incomplete")
    perf_labels = pd.read_parquet(cache_root / "perfloc/labels.parquet")
    perfloc = perfloc_blind.merge(
        perf_labels.rename(
            columns={"delta_h_reference": "reference_m", "residual_target": "reference_residual_m"}
        ),
        on=["window_id", "sampling_view"],
        how="left",
        validate="many_to_one",
    )
    if perfloc["reference_m"].isna().any():
        raise RuntimeError("PerfLoc final label merge is incomplete")
    advio.to_parquet(result_root / "advio_predictions_evaluated.parquet", index=False)
    perfloc.to_parquet(result_root / "perfloc_predictions_evaluated.parquet", index=False)

    # Primary ADVIO ensemble: three seeds within the matching outer fold.
    ensemble_keys = [
        "window_id",
        "sequence_id",
        "sampling_view",
        "requested_duration_s",
        "event_horizon",
        "duration_s",
        "window_start_s",
        "window_end_s",
        "start_source_event_index",
        "end_source_event_index",
        "physics_prediction_m",
        "reference_m",
        "source_fold",
    ]
    advio_ensemble = advio.groupby(ensemble_keys, dropna=False, as_index=False).agg(
        prediction_m=("prediction_m", "mean"),
        raw_learned_prediction_m=("raw_learned_prediction_m", "mean"),
        predicted_variance_m2=("predicted_variance_m2", "mean"),
        gate_strength=("gate_strength", "mean"),
        fallback=("fallback", "mean"),
    )
    advio_ensemble = reapply_anchor_after_seed_ensemble(
        advio_ensemble, frozen=frozen
    )
    per_sequence_rows = []
    for seed_label, frame in [
        *[(str(seed), advio.loc[advio["seed"].eq(seed)]) for seed in seeds],
        ("three_seed_ensemble", advio_ensemble),
    ]:
        for view, view_frame in frame.groupby("sampling_view"):
            for duration, group in view_frame.loc[
                view_frame["requested_duration_s"].notna()
            ].groupby("requested_duration_s"):
                for sequence, unit in group.groupby("sequence_id"):
                    error = unit["prediction_m"] - unit["reference_m"]
                    physics_error = unit["physics_prediction_m"] - unit["reference_m"]
                    per_sequence_rows.append(
                        {
                            "seed": seed_label,
                            "sequence_id": sequence,
                            "sampling_view": view,
                            "horizon": f"{duration:g}s",
                            "n": len(unit),
                            "rmse_m": float(np.sqrt(np.mean(np.square(error)))),
                            "mae_m": float(np.mean(np.abs(error))),
                            "bias_m": float(np.mean(error)),
                            "physics_rmse_m": float(np.sqrt(np.mean(np.square(physics_error)))),
                            "physics_mae_m": float(np.mean(np.abs(physics_error))),
                        }
                    )
            for horizon, group in view_frame.loc[view_frame["event_horizon"].isin([1, 8])].groupby(
                "event_horizon"
            ):
                for sequence, unit in group.groupby("sequence_id"):
                    error = unit["prediction_m"] - unit["reference_m"]
                    physics_error = unit["physics_prediction_m"] - unit["reference_m"]
                    per_sequence_rows.append(
                        {
                            "seed": seed_label,
                            "sequence_id": sequence,
                            "sampling_view": view,
                            "horizon": f"H={int(horizon)}",
                            "n": len(unit),
                            "rmse_m": float(np.sqrt(np.mean(np.square(error)))),
                            "mae_m": float(np.mean(np.abs(error))),
                            "bias_m": float(np.mean(error)),
                            "physics_rmse_m": float(np.sqrt(np.mean(np.square(physics_error)))),
                            "physics_mae_m": float(np.mean(np.abs(physics_error))),
                            "cumulative_drift_m_per_min": (
                                float(
                                    np.sum(error)
                                    / max(
                                        (
                                            float(unit["window_end_s"].max())
                                            - float(unit["window_start_s"].min())
                                        )
                                        / 60.0,
                                        1e-12,
                                    )
                                )
                                if int(horizon) == 1
                                else float("nan")
                            ),
                        }
                    )
    per_sequence = pd.DataFrame(per_sequence_rows)
    seed_metric_rows = per_sequence.loc[
        per_sequence["seed"].isin(list(map(str, seeds)))
    ]
    seed_metric_mean = (
        seed_metric_rows.groupby(
            ["sequence_id", "sampling_view", "horizon"],
            as_index=False,
            dropna=False,
        )
        .agg(
            n=("n", "first"),
            rmse_m=("rmse_m", "mean"),
            mae_m=("mae_m", "mean"),
            bias_m=("bias_m", "mean"),
            physics_rmse_m=("physics_rmse_m", "mean"),
            physics_mae_m=("physics_mae_m", "mean"),
            cumulative_drift_m_per_min=("cumulative_drift_m_per_min", "mean"),
        )
    )
    seed_metric_mean["seed"] = "three_seed_mean_metric"
    per_sequence = pd.concat([per_sequence, seed_metric_mean], ignore_index=True)
    per_sequence.to_csv(EXPERIMENT_ROOT / "accuracy_upgrade_per_sequence.csv", index=False)

    terminal_rows = []
    fusion_rows = []
    for seed_label, frame in [
        *[(str(seed), advio.loc[advio["seed"].eq(seed)]) for seed in seeds],
        ("three_seed_ensemble", advio_ensemble),
    ]:
        native = frame.loc[frame["sampling_view"].eq("native")]
        h1 = native.loc[native["event_horizon"].eq(1)]
        duration = native.loc[native["requested_duration_s"].notna()]
        if str(frozen["method"]) in ANCHOR_METHODS:
            terminal_parts = []
            physics_terminal_parts = []
            for fold in folds:
                fold_id = str(fold["fold_id"])
                fold_duration = duration.loc[duration["source_fold"].eq(fold_id)].copy()
                fold_h1 = h1.loc[h1["source_fold"].eq(fold_id)].copy()
                if fold_duration.empty or fold_h1.empty:
                    continue
                # The terminal anchor must consume the raw learned 16-s window
                # prediction because beta is applied inside the residual-state update.
                raw_duration = fold_duration.copy()
                raw_duration["prediction_m"] = raw_duration["raw_learned_prediction_m"]
                anchor = anchor_config_from_calibration(
                    frozen["fold_calibration"][fold_id]
                )
                _, fold_terminal = anchored_fixed_window_terminal_errors(
                    raw_duration,
                    fold_h1,
                    config=anchor,
                    prediction_col="prediction_m",
                )
                _, fold_physics_terminal = fixed_window_terminal_errors(
                    fold_duration.assign(
                        prediction_m=fold_duration["physics_prediction_m"]
                    ),
                    fold_h1,
                    column="prediction_m",
                )
                terminal_parts.append(fold_terminal)
                physics_terminal_parts.append(fold_physics_terminal)
            if not terminal_parts:
                raise RuntimeError("locked physics-anchor terminal evaluation produced no folds")
            terminal = pd.concat(terminal_parts, ignore_index=True)
            physics_terminal = pd.concat(physics_terminal_parts, ignore_index=True)
        else:
            _, terminal = fixed_window_terminal_errors(duration, h1, column="prediction_m")
            _, physics_terminal = fixed_window_terminal_errors(
                duration.assign(prediction_m=duration["physics_prediction_m"]),
                h1,
                column="prediction_m",
            )
        terminal = terminal.merge(
            physics_terminal[["sequence_id", "terminal_absolute_error_m"]].rename(
                columns={
                    "terminal_absolute_error_m": "physics_terminal_absolute_error_m"
                }
            ),
            on="sequence_id",
            validate="one_to_one",
        )
        terminal["seed"] = seed_label
        terminal_rows.append(terminal)
        for fold_index, fold in enumerate(folds):
            fold_h1 = h1.loc[h1["source_fold"].eq(fold["fold_id"])]
            fusion = evaluate_static_fusion(
                fold_h1,
                evaluation_sequences=list(fold["test_groups"]),
                processed_root=Path(machine_paths()["processed_root"]),
                config=base,
                covariance=frozen["fold_calibration"][str(fold["fold_id"])][
                    "fusion_covariance"
                ],
            )
            fusion["seed"] = seed_label
            fusion["fold"] = fold["fold_id"]
            fusion_rows.append(fusion)
    terminal_detail = pd.concat(terminal_rows, ignore_index=True)
    terminal_seed_mean = (
        terminal_detail.loc[terminal_detail["seed"].isin(list(map(str, seeds)))]
        .groupby("sequence_id", as_index=False)
        .agg(
            terminal_signed_error_m=("terminal_signed_error_m", "mean"),
            terminal_absolute_error_m=("terminal_absolute_error_m", "mean"),
            learned_complete_16s_window_count=(
                "learned_complete_16s_window_count",
                "first",
            ),
            physics_terminal_absolute_error_m=(
                "physics_terminal_absolute_error_m",
                "mean",
            ),
        )
    )
    terminal_seed_mean["remainder_policy"] = "fixed_physics"
    terminal_seed_mean["seed"] = "three_seed_mean_metric"
    terminal_detail = pd.concat([terminal_detail, terminal_seed_mean], ignore_index=True)
    fusion_detail = pd.concat(fusion_rows, ignore_index=True)
    fusion_seed_mean = (
        fusion_detail.loc[fusion_detail["seed"].isin(list(map(str, seeds)))]
        .groupby(
            [
                "sequence_id",
                "method",
                "fold",
                "node_count",
                "solver_converged",
                "covariance_protocol",
                "vio_variance_m2",
                "vio_fit_event_count",
                "physics_fit_event_count",
                "candidate_fit_event_count",
                "barometer_variance_m2",
            ],
            dropna=False,
            as_index=False,
        )["vertical_ate_m"]
        .mean()
    )
    fusion_seed_mean["seed"] = "three_seed_mean_ate"
    fusion_detail = pd.concat([fusion_detail, fusion_seed_mean], ignore_index=True)
    terminal_detail.to_csv(result_root / "advio_terminal_detail.csv", index=False)
    fusion_detail.to_csv(result_root / "fusion_per_sequence.csv", index=False)
    terminal_as_sequence = terminal_detail.assign(
        sampling_view="native",
        horizon="terminal",
        n=1,
        rmse_m=terminal_detail["terminal_absolute_error_m"],
        mae_m=terminal_detail["terminal_absolute_error_m"],
        bias_m=terminal_detail["terminal_signed_error_m"],
        physics_rmse_m=terminal_detail["physics_terminal_absolute_error_m"],
        physics_mae_m=terminal_detail["physics_terminal_absolute_error_m"],
    )[
        [
            "seed",
            "sequence_id",
            "sampling_view",
            "horizon",
            "n",
            "rmse_m",
            "mae_m",
            "bias_m",
            "physics_rmse_m",
            "physics_mae_m",
        ]
    ]
    per_sequence = pd.concat([per_sequence, terminal_as_sequence], ignore_index=True)
    per_sequence.to_csv(EXPERIMENT_ROOT / "accuracy_upgrade_per_sequence.csv", index=False)

    primary_height = per_sequence.loc[
        per_sequence["seed"].eq("three_seed_mean_metric")
        & per_sequence["sampling_view"].eq("native")
        & per_sequence["horizon"].eq("16s")
    ]
    height_stats = paired_payload(primary_height["physics_rmse_m"], primary_height["rmse_m"])
    fusion_primary = fusion_detail.loc[
        fusion_detail["seed"].eq("three_seed_mean_ate")
    ]
    fusion_pivot = fusion_primary.pivot(index="sequence_id", columns="method", values="vertical_ate_m")
    fusion_vs_physics = paired_payload(fusion_pivot["physics"], fusion_pivot["candidate"])
    fusion_vs_vio = paired_payload(fusion_pivot["vio_only"], fusion_pivot["candidate"])
    raw_p = [
        float(height_stats["wilcoxon_pvalue"]),
        float(fusion_vs_physics["wilcoxon_pvalue"]),
        float(fusion_vs_vio["wilcoxon_pvalue"]),
    ]
    adjusted = holm_adjust(raw_p).tolist()

    # Rate robustness on exact window identities.
    duration16 = advio_ensemble.loc[
        advio_ensemble["requested_duration_s"].eq(16.0)
    ]
    robustness_rows = []
    directions = [
        ("native", "causal_0p5hz"),
        ("causal_0p5hz", "native"),
        ("native", "causal_0p25hz"),
        ("causal_0p5hz", "causal_0p25hz"),
        ("native", "random_thinning"),
    ]
    for source_view, target_view in directions:
        source = duration16.loc[duration16["sampling_view"].eq(source_view)]
        target = duration16.loc[duration16["sampling_view"].eq(target_view)]
        pair = source[["window_id", "sequence_id", "prediction_m", "reference_m"]].merge(
            target[["window_id", "sequence_id", "prediction_m"]],
            on="window_id",
            suffixes=("_source", "_target"),
            validate="one_to_one",
        )
        if not pair["sequence_id_source"].eq(pair["sequence_id_target"]).all():
            raise RuntimeError("rate-view sequence identity mismatch")
        pair["source_squared_error"] = np.square(
            pair["prediction_m_source"] - pair["reference_m"]
        )
        pair["target_squared_error"] = np.square(
            pair["prediction_m_target"] - pair["reference_m"]
        )
        pair["prediction_difference"] = np.abs(
            pair["prediction_m_target"] - pair["prediction_m_source"]
        )
        unit = pair.groupby("sequence_id_source").agg(
            source_mse=("source_squared_error", "mean"),
            target_mse=("target_squared_error", "mean"),
            consistency_mae=("prediction_difference", "mean"),
        )
        source_rmse = float(np.sqrt(unit["source_mse"]).mean())
        target_rmse = float(np.sqrt(unit["target_mse"]).mean())
        robustness_rows.append(
            {
                "direction": f"{source_view}_to_{target_view}",
                "source_view": source_view,
                "target_view": target_view,
                "source_rmse_m": source_rmse,
                "target_rmse_m": target_rmse,
                "penalty_m": target_rmse - source_rmse,
                "prediction_consistency_mae_m": float(
                    unit["consistency_mae"].mean()
                ),
                "aggregation_unit": "complete_sequence_macro",
            }
        )
    robustness = pd.DataFrame(robustness_rows)
    robustness.to_csv(result_root / "rate_robustness.csv", index=False)

    # Event-count partial R2 on the evaluated duration windows.
    event_meta = pd.concat(
        [pd.read_parquet(cache_root / f"fold_{fold}/test_features.parquet") for fold in range(5)],
        ignore_index=True,
    )[["window_id", "sampling_view", "event_count", "realized_event_rate", "duration"]]
    partial_frame = advio_ensemble.merge(
        event_meta, on=["window_id", "sampling_view"], validate="one_to_one"
    )
    partial_frame["absolute_correction_m"] = np.abs(
        partial_frame["prediction_m"] - partial_frame["physics_prediction_m"]
    )
    count_partial = partial_r2(
        partial_frame,
        response="absolute_correction_m",
        predictors=["duration", "realized_event_rate", "event_count"],
        tested_predictor="event_count",
    )

    # PerfLoc primary is a 5-fold x 3-seed source ensemble.
    perf_keys = [
        "window_id",
        "sequence_id",
        "sampling_view",
        "duration_s",
        "physics_prediction_m",
        "reference_m",
    ]
    perf_ensemble = perfloc.groupby(perf_keys, as_index=False).agg(
        prediction_m=("prediction_m", "mean"),
        gate_strength=("gate_strength", "mean"),
        fallback=("fallback", "mean"),
    )
    perf_identity = perf_labels[
        ["window_id", "sampling_view", "collection_run_id", "device_id", "scenario_id"]
    ]
    perf_ensemble = perf_ensemble.merge(
        perf_identity, on=["window_id", "sampling_view"], validate="one_to_one"
    )
    perf_run_rows = []
    perf_summary_rows = []
    for view, frame in perf_ensemble.groupby("sampling_view"):
        per_run, aggregate = unit_macro_metrics(
            frame,
            unit="collection_run_id",
            prediction="prediction_m",
            reference="reference_m",
        )
        physics_frame = frame.assign(prediction_m=frame["physics_prediction_m"])
        physics_per_run, physics_aggregate = unit_macro_metrics(
            physics_frame,
            unit="collection_run_id",
            prediction="prediction_m",
            reference="reference_m",
        )
        physics_per_run = physics_per_run.rename(
            columns={
                "mae_m": "physics_mae_m",
                "rmse_m": "physics_rmse_m",
                "bias_m": "physics_bias_m",
            }
        )
        per_run = per_run.merge(
            physics_per_run,
            on="collection_run_id",
            validate="one_to_one",
        )
        per_run["sampling_view"] = view
        perf_run_rows.append(per_run)
        perf_summary_rows.append(
            {
                "sampling_view": view,
                **aggregate,
                "physics_pooled_mae_m": physics_aggregate["pooled_mae_m"],
                "physics_macro_mae_m": physics_aggregate["macro_mae_m"],
                "run_mae_range_m": float(per_run["mae_m"].max() - per_run["mae_m"].min()),
                "mean_gate": float(frame["gate_strength"].mean()),
                "fallback_rate": float(frame["fallback"].mean()),
            }
        )
    perf_runs = pd.concat(perf_run_rows, ignore_index=True)
    perf_summary = pd.DataFrame(perf_summary_rows)
    perf_runs.to_csv(EXPERIMENT_ROOT / "accuracy_upgrade_per_run.csv", index=False)
    perf_summary.to_csv(result_root / "perfloc_summary.csv", index=False)

    seed16 = []
    for seed in seeds:
        selected = per_sequence.loc[
            per_sequence["seed"].eq(str(seed))
            & per_sequence["sampling_view"].eq("native")
            & per_sequence["horizon"].eq("16s")
        ]
        seed16.append(float(selected["rmse_m"].mean()))
    fusion_seed_ate = [
        float(
            fusion_detail.loc[
                fusion_detail["seed"].eq(str(seed))
                & fusion_detail["method"].eq("candidate"),
                "vertical_ate_m",
            ].mean()
        )
        for seed in seeds
    ]
    terminal_primary = terminal_detail.loc[
        terminal_detail["seed"].eq("three_seed_mean_metric")
    ]["terminal_absolute_error_m"].mean()
    fusion_ate = float(fusion_pivot["candidate"].mean())
    physics_fusion_ate = float(fusion_pivot["physics"].mean())
    perf_native = perf_summary.loc[perf_summary["sampling_view"].eq("native")].iloc[0]
    rmse16_macro = float(primary_height["rmse_m"].mean())
    mismatch_penalty = float(robustness["penalty_m"].abs().max())
    thresholds = base["final_baselines"]
    if (
        rmse16_macro < float(thresholds["advio_rmse_16s_m"])
        and height_stats["bootstrap_ci_high"] < 0
        and terminal_primary <= float(thresholds["advio_terminal_absolute_error_m"])
        and fusion_ate < float(thresholds["fusion_ate_m"])
        and fusion_vs_physics["bootstrap_ci_high"] <= 0
        and perf_native["macro_mae_m"] <= float(thresholds["perfloc_run_macro_mae_m"])
        and mismatch_penalty <= 0.05
    ):
        tier = "A"
    elif (
        rmse16_macro < float(thresholds["advio_rmse_16s_m"])
        and terminal_primary < float(thresholds["advio_terminal_absolute_error_m"])
        and fusion_ate <= 1.05 * float(thresholds["fusion_ate_m"])
    ):
        tier = "B"
    elif rmse16_macro < float(thresholds["advio_rmse_16s_m"]):
        tier = "C"
    else:
        tier = "D"

    summary = pd.DataFrame(
        [
            {"dataset": "ADVIO", "metric": "16s_sequence_macro_rmse_m", "value": rmse16_macro},
            {"dataset": "ADVIO", "metric": "terminal_sequence_macro_mae_m", "value": float(terminal_primary)},
            {"dataset": "ADVIO", "metric": "fusion_22_sequence_ate_m", "value": fusion_ate},
            {"dataset": "PerfLoc", "metric": "native_interval_pooled_mae_m", "value": float(perf_native["pooled_mae_m"])},
            {"dataset": "PerfLoc", "metric": "native_four_run_macro_mae_m", "value": float(perf_native["macro_mae_m"])},
        ]
    )
    summary.to_csv(EXPERIMENT_ROOT / "accuracy_upgrade_summary.csv", index=False)
    pd.DataFrame(efficiency_rows).to_csv(result_root / "efficiency.csv", index=False)
    statistics = {
        "config_sha256": lock_hash,
        "height_vs_physics": height_stats,
        "fusion_vs_physics": fusion_vs_physics,
        "fusion_vs_vio": fusion_vs_vio,
        "holm_raw_p": raw_p,
        "holm_adjusted_p": adjusted,
        "event_count_partial_r2": count_partial,
        "seed_16s_rmse": seed_summary(seed16),
        "seed_fusion_ate": seed_summary(fusion_seed_ate),
        "seed_sd_population_ddof": 0,
        "seed_sd_sample_ddof": 1,
        "tier": tier,
    }
    write_json(EXPERIMENT_ROOT / "accuracy_upgrade_statistics.json", statistics)
    write_json(
        result_root / "final_run_completed.json",
        {
            "completed_utc": utc_now(),
            "config_sha256": lock_hash,
            "run_ordinal": 1,
            "outer_test_loaded_after_lock": True,
            "perfloc_labels_used_for_calibration": False,
            "tier": tier,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

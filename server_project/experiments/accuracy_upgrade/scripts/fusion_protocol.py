"""Exact Phase-10A/12D static-covariance ADVIO fusion protocol.

The functions in this module deliberately keep covariance fitting separate
from evaluation.  Covariances are estimated only from the caller-supplied
calibration sequences; reference heights from evaluated sequences are used
only after the factor-graph solution has been produced.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from barofusion.fusion.height_factor_graph import (
    build_height_system,
    interpolate_vio_at_events,
    sanitize_variance,
)
from barofusion.fusion.robust_solver import solve_height_system


@dataclass(frozen=True)
class SequenceSupport:
    sequence_id: str
    event_index: np.ndarray
    timestamp_s: np.ndarray
    vio_height_m: np.ndarray
    reference_height_m: np.ndarray
    physical_delta_m: np.ndarray
    pressure_anomaly: np.ndarray


def load_advio_events(processed_root: Path) -> pd.DataFrame:
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    result = events.loc[events["dataset_id"].eq("ADVIO")].copy()
    if result.empty:
        raise RuntimeError("canonical ADVIO event index is empty")
    return result


def _longest_consecutive_positions(event_index: np.ndarray) -> np.ndarray:
    if not len(event_index):
        return np.asarray([], dtype=int)
    breaks = np.flatnonzero(np.diff(event_index) != 1) + 1
    pieces = np.split(np.arange(len(event_index)), breaks)
    return max(pieces, key=len)


def sequence_support(
    events: pd.DataFrame,
    *,
    processed_root: Path,
    sequence_id: str,
    maximum_gap_s: float,
) -> SequenceSupport:
    frame = (
        events.loc[events["sequence_id"].astype(str).eq(str(sequence_id))]
        .sort_values("baro_event_index")
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ValueError(f"missing canonical event sequence: {sequence_id}")
    sequence_root = processed_root / str(frame.iloc[0]["sequence_relative_path"])
    vio = pd.read_parquet(
        sequence_root / "vio.parquet",
        columns=["timestamp_s", "z_m", "tracking_valid"],
    ).sort_values("timestamp_s")
    interpolation = interpolate_vio_at_events(
        frame["timestamp_s"],
        vio["timestamp_s"],
        vio["z_m"],
        vio["tracking_valid"].fillna(False),
        maximum_gap_s=float(maximum_gap_s),
    )
    valid = (
        interpolation.valid
        & frame["pressure_valid"].fillna(False).to_numpy(bool)
    )
    eligible_positions = np.flatnonzero(valid)
    if not len(eligible_positions):
        raise ValueError(f"no aligned barometer/VIO support: {sequence_id}")
    eligible_event_index = frame.iloc[eligible_positions][
        "baro_event_index"
    ].to_numpy(int)
    selected_piece = _longest_consecutive_positions(eligible_event_index)
    selected_positions = eligible_positions[selected_piece]
    if len(selected_positions) < 3:
        raise ValueError(
            f"fewer than three contiguous VIO-aligned events: {sequence_id}"
        )
    selected = frame.iloc[selected_positions]
    return SequenceSupport(
        sequence_id=str(sequence_id),
        event_index=selected["baro_event_index"].to_numpy(int),
        timestamp_s=selected["timestamp_s"].to_numpy(float),
        vio_height_m=interpolation.height_m[selected_positions],
        reference_height_m=selected["reference_height_at_event_m"].to_numpy(float),
        physical_delta_m=selected["physical_delta_height_m"].to_numpy(float)[1:],
        pressure_anomaly=selected["pressure_anomaly_flag"].fillna(False).to_numpy(bool)[1:],
    )


def _finite_mse(error: np.ndarray, *, name: str) -> tuple[float, int]:
    values = np.asarray(error, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise RuntimeError(f"{name} covariance input is empty or nonfinite")
    return float(np.mean(np.square(values))), int(len(values))


def calibrate_static_covariances(
    candidate_h1: pd.DataFrame,
    *,
    calibration_sequences: list[str],
    processed_root: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Fit VIO, physics, and candidate event variances without test labels."""

    groups = list(map(str, calibration_sequences))
    if not groups:
        raise ValueError("static covariance calibration requires sequences")
    events = load_advio_events(processed_root)
    maximum_gap = float(config["fusion"]["maximum_vio_interpolation_gap_s"])
    vio_errors: list[float] = []
    for sequence in groups:
        try:
            support = sequence_support(
                events,
                processed_root=processed_root,
                sequence_id=sequence,
                maximum_gap_s=maximum_gap,
            )
        except ValueError:
            # ADVIO-23 has no globally valid ARKit track and cannot calibrate VIO.
            continue
        vio_errors.extend(
            (
                np.diff(support.vio_height_m)
                - np.diff(support.reference_height_m)
            ).tolist()
        )
    vio_variance, vio_count = _finite_mse(
        np.asarray(vio_errors), name="VIO validation"
    )

    physics_rows = events.loc[
        events["sequence_id"].astype(str).isin(groups)
        & events["event_training_valid"].fillna(False)
    ]
    physics_variance, physics_count = _finite_mse(
        physics_rows["physical_delta_height_m"].to_numpy(float)
        - physics_rows["reference_delta_height_m"].to_numpy(float),
        name="physics validation",
    )

    candidate = candidate_h1.loc[
        candidate_h1["sequence_id"].astype(str).isin(groups)
    ].copy()
    if "sampling_view" in candidate:
        candidate = candidate.loc[candidate["sampling_view"].eq("native")]
    if "event_horizon" in candidate:
        candidate = candidate.loc[candidate["event_horizon"].eq(1)]
    candidate_variance, candidate_count = _finite_mse(
        candidate["prediction_m"].to_numpy(float)
        - candidate["reference_m"].to_numpy(float),
        name="candidate validation",
    )
    return {
        "protocol": "phase10a_phase12d_validation_static",
        "calibration_sequences": groups,
        "evaluation_sequences_excluded": True,
        "test_reference_used_for_fit": False,
        "vio_variance_m2": vio_variance,
        "vio_fit_event_count": vio_count,
        "physics_static_variance_m2": physics_variance,
        "physics_fit_event_count": physics_count,
        "candidate_static_variance_m2": candidate_variance,
        "candidate_fit_event_count": candidate_count,
    }


def evaluate_static_fusion(
    candidate_h1: pd.DataFrame,
    *,
    evaluation_sequences: list[str],
    processed_root: Path,
    config: dict[str, Any],
    covariance: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate the exact native-event factor graph on supplied sequences."""

    evaluation = list(map(str, evaluation_sequences))
    calibration = set(map(str, covariance["calibration_sequences"]))
    overlap = calibration & set(evaluation)
    if overlap and not bool(covariance.get("allow_same_role_evaluation", False)):
        raise RuntimeError(
            f"fusion calibration/evaluation sequence overlap: {sorted(overlap)}"
        )
    events = load_advio_events(processed_root)
    settings = config["fusion"]
    safety = settings["variance_safety"]
    rows: list[dict[str, Any]] = []
    prediction = candidate_h1.copy()
    if "sampling_view" in prediction:
        prediction = prediction.loc[prediction["sampling_view"].eq("native")]
    if "event_horizon" in prediction:
        prediction = prediction.loc[prediction["event_horizon"].eq(1)]
    for sequence in evaluation:
        if sequence == "advio-23":
            continue
        support = sequence_support(
            events,
            processed_root=processed_root,
            sequence_id=sequence,
            maximum_gap_s=float(settings["maximum_vio_interpolation_gap_s"]),
        )
        sequence_prediction = prediction.loc[
            prediction["sequence_id"].astype(str).eq(sequence)
        ].copy()
        if sequence_prediction["end_source_event_index"].duplicated().any():
            raise RuntimeError(f"duplicate H=1 predictions: {sequence}")
        sequence_prediction = sequence_prediction.set_index("end_source_event_index")
        ends = support.event_index[1:]
        missing = sorted(set(map(int, ends)) - set(map(int, sequence_prediction.index)))
        if missing:
            raise RuntimeError(
                f"candidate H=1 predictions do not cover fusion support for "
                f"{sequence}: {missing[:5]}"
            )
        learned_delta = sequence_prediction.loc[ends, "prediction_m"].to_numpy(float)
        methods: dict[str, tuple[np.ndarray | None, float | None]] = {
            "candidate": (
                learned_delta,
                float(covariance["candidate_static_variance_m2"]),
            ),
            "physics": (
                support.physical_delta_m,
                float(covariance["physics_static_variance_m2"]),
            ),
            "vio_only": (None, None),
        }
        for method, (barometer_delta, raw_variance) in methods.items():
            if raw_variance is None:
                barometer_variance = None
            else:
                values = sanitize_variance(
                    np.full(len(ends), raw_variance, dtype=float),
                    floor_m2=float(safety["floor_m2"]),
                    ceiling_m2=float(safety["ceiling_m2"]),
                    anomaly_mask=support.pressure_anomaly,
                    anomaly_floor_m2=float(safety["anomaly_floor_m2"]),
                )
                barometer_variance = values.clipped_variance
            system = build_height_system(
                np.diff(support.vio_height_m),
                np.full(len(ends), float(covariance["vio_variance_m2"])),
                initial_height_m=float(support.vio_height_m[0]),
                initial_variance_m2=float(settings["initial_variance_m2"]),
                barometer_delta_m=barometer_delta,
                barometer_variance_m2=barometer_variance,
            )
            solution = solve_height_system(
                system,
                robust=True,
                huber_delta=float(settings["huber_delta"]),
                maximum_iterations=int(settings["maximum_iterations"]),
                tolerance=float(settings["tolerance"]),
            )
            if not solution.converged:
                raise RuntimeError(
                    f"fusion solver did not converge: {sequence}/{method}"
                )
            estimated = solution.height_m - solution.height_m[0]
            reference = support.reference_height_m - support.reference_height_m[0]
            rows.append(
                {
                    "sequence_id": sequence,
                    "method": method,
                    "vertical_ate_m": float(np.mean(np.abs(estimated - reference))),
                    "node_count": int(len(support.event_index)),
                    "solver_converged": True,
                    "solver_iterations": int(solution.iterations),
                    "covariance_protocol": str(covariance["protocol"]),
                    "vio_variance_m2": float(covariance["vio_variance_m2"]),
                    "vio_fit_event_count": int(
                        covariance.get("vio_fit_event_count", -1)
                    ),
                    "physics_fit_event_count": int(
                        covariance.get("physics_fit_event_count", -1)
                    ),
                    "candidate_fit_event_count": int(
                        covariance.get("candidate_fit_event_count", -1)
                    ),
                    "barometer_variance_m2": (
                        float("nan") if raw_variance is None else raw_variance
                    ),
                }
            )
    result = pd.DataFrame(rows)
    expected = 3 * len([item for item in evaluation if item != "advio-23"])
    if len(result) != expected or not result["vertical_ate_m"].map(np.isfinite).all():
        raise RuntimeError("fusion result is incomplete or nonfinite")
    return result

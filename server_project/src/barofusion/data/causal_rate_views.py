"""Strictly causal pressure-rate views with immutable physical endpoints.

The functions in this module never accept a resampled pressure value.  A
controlled event is an existing native observation selected after its bin has
closed, using only observations already seen in that bin.  The original sensor
timestamp and source event index are retained so that learned corrections can
be accumulated inside frozen native-time intervals without changing the
fixed-physics endpoints.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import numpy as np
import pandas as pd

from barofusion.physics.barometric_height import hypsometric_delta_height
from barofusion.preprocessing.baro_events import (
    build_advio_event_horizons,
    build_advio_time_horizons,
)

RATE_VIEW_NAMES = {
    "native": None,
    "causal_0p5hz": 0.5,
    "causal_0p25hz": 0.25,
}


def causal_last_observation_indices(
    timestamp_s: Iterable[float], *, rate_hz: float | None
) -> np.ndarray:
    """Return native row indexes selected by causal last-observation bins.

    The first native observation is always retained as the local origin.  A
    requested rate may only reduce (or leave unchanged) the number of events;
    pressure interpolation, timestamp synthesis, and event duplication are
    impossible because the result consists solely of unique source indexes.
    """

    timestamp = np.asarray(tuple(timestamp_s), dtype=np.float64)
    if timestamp.ndim != 1 or not len(timestamp):
        raise ValueError("timestamps must be a non-empty vector")
    if not np.isfinite(timestamp).all() or np.any(np.diff(timestamp) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if rate_hz is None:
        return np.arange(len(timestamp), dtype=np.int64)
    if not np.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("rate_hz must be positive")
    width = 1.0 / float(rate_hz)
    bins = np.floor((timestamp - timestamp[0]) / width + 1e-12).astype(np.int64)
    # Stable last observation in every already-observed bin.
    last = pd.Series(np.arange(len(timestamp), dtype=np.int64)).groupby(bins).last()
    indexes = np.unique(np.r_[0, last.to_numpy(np.int64)])
    if len(indexes) > len(timestamp) or len(np.unique(indexes)) != len(indexes):
        raise AssertionError("rate control created or duplicated an event")
    return indexes


def _span_complete(native: pd.DataFrame, start: int, end: int) -> bool:
    span = native.loc[
        native["baro_event_index"].between(start + 1, end, inclusive="both")
    ]
    return bool(
        len(span)
        and span["event_training_valid"].fillna(False).all()
        and span["pressure_valid"].fillna(False).all()
    )


def build_advio_rate_view(
    native_events: pd.DataFrame,
    *,
    rate_hz: float | None,
    view_name: str,
) -> pd.DataFrame:
    """Build one ADVIO rate view without altering the native input frame."""

    if view_name not in RATE_VIEW_NAMES:
        raise ValueError(f"unregistered rate view: {view_name}")
    expected = RATE_VIEW_NAMES[view_name]
    if expected != rate_hz:
        raise ValueError("view name/rate mismatch")
    if native_events["dataset_id"].nunique() != 1 or not native_events[
        "dataset_id"
    ].eq("ADVIO").all():
        raise ValueError("one ADVIO sequence is required")
    native = native_events.sort_values("baro_event_index", kind="stable").copy()
    expected_native = np.arange(len(native), dtype=np.int64)
    if not np.array_equal(native["baro_event_index"].to_numpy(int), expected_native):
        raise ValueError("native event indexes must be contiguous from zero")
    before_hash = pd.util.hash_pandas_object(native, index=True).to_numpy().tobytes()
    selected_indexes = causal_last_observation_indices(
        native["timestamp_s"].to_numpy(float), rate_hz=rate_hz
    )
    selected = native.iloc[selected_indexes].copy().reset_index(drop=True)
    selected["source_baro_event_index"] = selected["baro_event_index"].astype(int)
    selected["baro_event_index"] = np.arange(len(selected), dtype=np.int64)
    selected["rate_view"] = view_name
    selected["sampling_strategy"] = (
        "native" if rate_hz is None else "causal_last_observation"
    )
    selected["target_rate_hz"] = "native" if rate_hz is None else float(rate_hz)
    selected["previous_source_baro_event_index"] = pd.Series(
        selected["source_baro_event_index"], dtype="Int64"
    ).shift(1)

    timestamp = selected["timestamp_s"].to_numpy(float)
    pressure = selected["pressure_pa"].to_numpy(float)
    reference = selected["reference_height_at_event_m"].to_numpy(float)
    count = len(selected)
    previous_time = np.r_[np.nan, timestamp[:-1]]
    previous_pressure = np.r_[np.nan, pressure[:-1]]
    delta_t = timestamp - previous_time
    physical = np.full(count, np.nan, dtype=float)
    reference_delta = np.full(count, np.nan, dtype=float)
    if count > 1:
        physical[1:] = hypsometric_delta_height(pressure[:-1], pressure[1:])
        reference_delta[1:] = reference[1:] - reference[:-1]
    selected["previous_event_timestamp_s"] = previous_time
    selected["delta_t_s"] = delta_t
    selected["previous_pressure_pa"] = previous_pressure
    selected["pressure_derivative_pa_s"] = (pressure - previous_pressure) / delta_t
    selected["physical_delta_height_m"] = physical
    selected["reference_delta_height_m"] = reference_delta
    selected["residual_target_m"] = reference_delta - physical
    selected["previous_residual_target_m"] = selected["residual_target_m"].shift(1)
    selected["relative_log_pressure"] = np.log(
        pressure / float(native["local_reference_pressure_pa"].iloc[0])
    )
    selected["sequence_elapsed_time_s"] = timestamp - float(timestamp[0])

    starts: list[object] = [pd.NA]
    ends: list[object] = [pd.NA]
    imu_counts = [0]
    complete = [False]
    training_valid = [False]
    source_flags = ["sequence_initial_pressure_reference"]
    source_indexes = selected["source_baro_event_index"].to_numpy(int)
    for start, end in zip(source_indexes[:-1], source_indexes[1:], strict=True):
        span = native.loc[
            native["baro_event_index"].between(start + 1, end, inclusive="both")
        ]
        start_imu = span["imu_start_index"].dropna()
        end_imu = span["imu_end_index"].dropna()
        starts.append(int(start_imu.iloc[0]) if len(start_imu) else pd.NA)
        ends.append(int(end_imu.iloc[-1]) if len(end_imu) else pd.NA)
        imu_counts.append(
            int(ends[-1] - starts[-1])
            if starts[-1] is not pd.NA and ends[-1] is not pd.NA
            else 0
        )
        ok = _span_complete(native, int(start), int(end))
        complete.append(ok)
        training_valid.append(
            bool(
                ok
                and np.isfinite(native.iloc[end]["reference_height_at_event_m"])
                and np.isfinite(native.iloc[start]["reference_height_at_event_m"])
            )
        )
        flags = sorted(
            {
                token
                for value in span["source_quality_flags"].astype(str)
                for token in value.split(";")
                if token and token != "ok"
            }
        )
        source_flags.append(";".join(flags) if flags else "ok")
    selected["imu_start_index"] = pd.Series(starts, dtype="Int64")
    selected["imu_end_index"] = pd.Series(ends, dtype="Int64")
    selected["imu_sample_count"] = imu_counts
    selected["has_complete_imu_interval"] = complete
    selected["has_accelerometer_interval"] = complete
    selected["has_gyroscope_interval"] = complete
    selected["target_available"] = np.isfinite(selected["residual_target_m"])
    selected["event_training_valid"] = training_valid
    selected["source_quality_flags"] = source_flags
    selected["adjacent_residual_pair_valid"] = (
        selected["event_training_valid"] & selected["event_training_valid"].shift(1).fillna(False)
    )
    selected["residual_autocorrelation_analysis_eligible"] = selected[
        "adjacent_residual_pair_valid"
    ]
    selected["residual_pair_previous_event_index"] = pd.Series(
        np.where(selected["adjacent_residual_pair_valid"], selected.index - 1, pd.NA),
        dtype="Int64",
    )
    after_hash = pd.util.hash_pandas_object(native, index=True).to_numpy().tobytes()
    if before_hash != after_hash:
        raise AssertionError("native event frame was mutated")
    if len(selected) > len(native):
        raise AssertionError("controlled view upsampled pressure")
    if not set(selected["source_baro_event_index"]).issubset(
        set(native["baro_event_index"])
    ):
        raise AssertionError("controlled view contains a synthetic event")
    return selected


def build_rate_horizons(
    rate_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build within-view training horizons using the frozen Phase 6 rules."""

    event_parts, time_parts = [], []
    for _, sequence in rate_events.groupby("sequence_id", sort=True):
        ordered = sequence.sort_values("baro_event_index").reset_index(drop=True)
        event_parts.append(build_advio_event_horizons(ordered))
        time_parts.append(build_advio_time_horizons(ordered))
    return (
        pd.concat(event_parts, ignore_index=True),
        pd.concat(time_parts, ignore_index=True),
    )


def _interval_id(sequence: str, start: int, end: int, tau: float) -> str:
    payload = f"ADVIO|{sequence}|{start}|{end}|tau={tau:g}"
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def build_frozen_advio_intervals(
    native_events: pd.DataFrame,
    native_time_horizons: pd.DataFrame,
    *,
    durations_s: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0),
) -> pd.DataFrame:
    """Freeze native GT intervals and raw endpoint pressures for every rate view."""

    allowed = set(map(float, durations_s))
    horizons = native_time_horizons.loc[
        native_time_horizons["valid"].fillna(False)
        & native_time_horizons["requested_duration_s"].astype(float).isin(allowed)
    ].copy()
    native_by_sequence = {
        str(sequence): group.sort_values("baro_event_index").reset_index(drop=True)
        for sequence, group in native_events.loc[
            native_events["dataset_id"].eq("ADVIO")
        ].groupby("sequence_id")
    }
    rows = []
    for item in horizons.itertuples(index=False):
        native = native_by_sequence[str(item.sequence_id)]
        start, end = int(item.start_event_index), int(item.end_event_index)
        p0, p1 = float(native.iloc[start].pressure_pa), float(native.iloc[end].pressure_pa)
        z0 = float(native.iloc[start].reference_height_at_event_m)
        z1 = float(native.iloc[end].reference_height_at_event_m)
        physical = float(hypsometric_delta_height(p0, p1))
        rows.append(
            {
                "dataset": "ADVIO",
                "sequence_id": str(item.sequence_id),
                "collection_run_id": str(item.collection_run_id),
                "device_id": str(item.device_id),
                "scenario_id": str(native.iloc[0].scenario_id),
                "interval_id": _interval_id(
                    str(item.sequence_id), start, end, float(item.requested_duration_s)
                ),
                "overlap_group": f"{item.sequence_id}:{start}:{end}",
                "tau_s": float(item.requested_duration_s),
                "start_source_event_index": start,
                "end_source_event_index": end,
                "start_time_s": float(native.iloc[start].timestamp_s),
                "end_time_s": float(native.iloc[end].timestamp_s),
                "duration_s": float(native.iloc[end].timestamp_s - native.iloc[start].timestamp_s),
                "start_pressure_pa": p0,
                "end_pressure_pa": p1,
                "delta_height_gt_m": z1 - z0,
                "physical_prediction_m": physical,
                "anomaly_flag": bool(
                    native.iloc[start + 1 : end + 1]["pressure_anomaly_flag"].any()
                ),
                "is_primary_nonoverlap_interval": False,
            }
        )
    result = pd.DataFrame(rows).sort_values(
        ["sequence_id", "tau_s", "start_source_event_index"]
    )
    # Primary theory units are a deterministic chronological greedy subset of
    # the longest frozen horizon.  They share no pressure increment.
    for sequence, group in result.loc[result["tau_s"].eq(max(allowed))].groupby(
        "sequence_id"
    ):
        last_end = -1
        for index, row in group.sort_values("start_source_event_index").iterrows():
            if int(row.start_source_event_index) >= last_end:
                result.loc[index, "is_primary_nonoverlap_interval"] = True
                last_end = int(row.end_source_event_index)
    return result.reset_index(drop=True)


def annotate_interval_rate_support(
    intervals: pd.DataFrame, rate_events: pd.DataFrame, *, view_name: str
) -> pd.DataFrame:
    """Attach event count/coverage while preserving frozen interval endpoints."""

    rows = []
    events = {
        str(sequence): group.sort_values("baro_event_index").reset_index(drop=True)
        for sequence, group in rate_events.groupby("sequence_id")
    }
    for interval in intervals.to_dict("records"):
        frame = events[str(interval["sequence_id"])]
        source = frame["source_baro_event_index"].to_numpy(int)
        previous = frame["previous_source_baro_event_index"].fillna(-1).to_numpy(int)
        mask = (
            (source > int(interval["start_source_event_index"]))
            & (source <= int(interval["end_source_event_index"]))
            & (previous >= int(interval["start_source_event_index"]))
        )
        selected = frame.loc[mask]
        covered = 0.0
        if len(selected):
            covered = float(selected["delta_t_s"].sum() / interval["duration_s"])
        row = dict(interval)
        row.update(
            {
                "test_rate": view_name,
                "sampling_strategy": (
                    "native" if view_name == "native" else "causal_last_observation"
                ),
                "event_count": int(mask.sum()),
                "event_rate_hz": float(mask.sum() / max(interval["duration_s"], 1e-12)),
                "pressure_coverage": min(1.0, max(0.0, covered)),
                "supported": bool(mask.sum() >= 1),
                "unsupported_reason": "" if mask.sum() >= 1 else "no_complete_pressure_increment",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)

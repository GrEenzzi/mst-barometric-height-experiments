"""Fixed physical-time windows and causal multi-rate materialization."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from common import EXPERIMENT_ROOT, canonical_hash, machine_paths, write_json

IMU_CHANNELS = (
    "acc_x_mps2",
    "acc_y_mps2",
    "acc_z_mps2",
    "gyro_x_rps",
    "gyro_y_rps",
    "gyro_z_rps",
)

SCALAR_FEATURE_NAMES = (
    "physics_delta_h_m",
    "log_pressure_ratio",
    "pressure_delta_10pa",
    "pressure_slope_pa_s",
    "pressure_curvature_mean",
    "pressure_curvature_std",
    "duration_s",
    "event_count",
    "realized_event_rate_hz",
    "relative_pressure_mean",
    "relative_pressure_std",
    "relative_pressure_range",
    "anomaly_fraction",
    "pressure_valid_fraction",
    "temporal_coverage",
    "view_target_rate_hz",
    *(f"imu_mean_{name}" for name in IMU_CHANNELS),
    *(f"imu_std_{name}" for name in IMU_CHANNELS),
    *(f"imu_rms_{name}" for name in IMU_CHANNELS),
)

EVENT_FEATURE_NAMES = (
    "relative_log_pressure",
    "pressure_delta_10pa",
    "delta_t_s",
    "pressure_rate_pa_s",
    "cumulative_physics_m",
    "pressure_anomaly",
    "interval_imu_coverage",
    *(f"interval_imu_mean_{name}" for name in IMU_CHANNELS),
    *(f"interval_imu_std_{name}" for name in IMU_CHANNELS),
)

DETERMINISTIC_VIEW_RATES = {
    "native": None,
    "causal_0p75hz": 0.75,
    "causal_0p5hz": 0.5,
    "causal_0p25hz": 0.25,
}

LABEL_COLUMNS = ("delta_h_reference", "residual_target")


def hypsometric_delta_height(
    pressure_start_pa: np.ndarray | float,
    pressure_end_pa: np.ndarray | float,
    *,
    temperature_k: float = 288.15,
    gas_constant: float = 287.05,
    gravity: float = 9.80665,
) -> np.ndarray:
    start = np.asarray(pressure_start_pa, dtype=np.float64)
    end = np.asarray(pressure_end_pa, dtype=np.float64)
    if np.any(~np.isfinite(start)) or np.any(~np.isfinite(end)):
        raise ValueError("pressure endpoints must be finite")
    if np.any(start <= 0) or np.any(end <= 0):
        raise ValueError("pressure endpoints must be positive")
    return -(gas_constant * temperature_k / gravity) * np.log(end / start)


def window_id(sequence: str, start: int, end: int, kind: str, horizon: float) -> str:
    payload = f"ADVIO|{sequence}|{start}|{end}|{kind}|{horizon:g}"
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _strict_timestamps(values: Iterable[float]) -> np.ndarray:
    timestamp = np.asarray(list(values), dtype=np.float64)
    if timestamp.ndim != 1 or len(timestamp) < 2:
        raise ValueError("a window requires at least two pressure observations")
    if np.any(~np.isfinite(timestamp)) or np.any(np.diff(timestamp) <= 0):
        raise ValueError("pressure timestamps must be finite and strictly increasing")
    return timestamp


def causal_view_indices(timestamp_s: Iterable[float], rate_hz: float | None) -> np.ndarray:
    """Select only observations available by the physical window endpoint."""

    timestamp = _strict_timestamps(timestamp_s)
    if rate_hz is None:
        return np.arange(len(timestamp), dtype=np.int64)
    if not np.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("positive target rate required")
    width = 1.0 / float(rate_hz)
    bins = np.floor((timestamp - timestamp[0]) / width + 1e-12).astype(np.int64)
    indexes = pd.Series(np.arange(len(timestamp), dtype=np.int64)).groupby(bins).last()
    # The fixed physical endpoints are measured native observations. Keeping
    # them as the window origin/terminal is not interpolation or upsampling.
    selected = np.unique(np.r_[0, indexes.to_numpy(np.int64), len(timestamp) - 1])
    if not np.array_equal(selected, np.sort(selected)):
        raise AssertionError("causal selection changed temporal order")
    if len(selected) > len(timestamp):
        raise AssertionError("controlled view upsampled pressure")
    return selected


def thinning_indices(
    count: int, *, keep_probability: float, seed: int
) -> np.ndarray:
    if count < 2 or not 0.0 < keep_probability <= 1.0:
        raise ValueError("invalid thinning request")
    rng = np.random.default_rng(seed)
    keep = rng.random(count) < float(keep_probability)
    keep[[0, -1]] = True
    return np.flatnonzero(keep).astype(np.int64)


def _as_array(value: Any, dtype: Any = float) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False)
    return np.asarray(list(value), dtype=dtype)


@dataclass(frozen=True)
class WindowNormalizer:
    scalar_mean: tuple[float, ...]
    scalar_std: tuple[float, ...]
    event_mean: tuple[float, ...]
    event_std: tuple[float, ...]
    scalar_feature_names: tuple[str, ...]
    event_feature_names: tuple[str, ...]
    train_groups: tuple[str, ...]
    fit_window_count: int
    fit_event_count: int
    state_hash: str

    def scalar(self, values: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(values, np.float32) - np.asarray(self.scalar_mean, np.float32))
            / np.asarray(self.scalar_std, np.float32)
        ).astype(np.float32)

    def event(self, values: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(values, np.float32) - np.asarray(self.event_mean, np.float32))
            / np.asarray(self.event_std, np.float32)
        ).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "WindowNormalizer":
        payload = json.loads(Path(path).read_text())
        for name in (
            "scalar_mean",
            "scalar_std",
            "event_mean",
            "event_std",
            "scalar_feature_names",
            "event_feature_names",
            "train_groups",
        ):
            payload[name] = tuple(payload[name])
        return cls(**payload)


class SensorStore:
    """LRU access to cached sequence IMU prefix statistics."""

    def __init__(self, root: str | Path, cache_size: int = 32) -> None:
        self.root = Path(root)
        self.cache_size = int(cache_size)
        self.cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

    def get(self, sequence: str) -> dict[str, np.ndarray]:
        if sequence in self.cache:
            self.cache.move_to_end(sequence)
            return self.cache[sequence]
        path = self.root / f"{sequence}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path) as loaded:
            values = {name: loaded[name] for name in loaded.files}
        self.cache[sequence] = values
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return values

    def stats(
        self, sequence: str, start_s: float, end_s: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        data = self.get(sequence)
        timestamp = data["timestamp_s"]
        left = int(np.searchsorted(timestamp, start_s, side="right"))
        right = int(np.searchsorted(timestamp, end_s, side="right"))
        if right <= left:
            zeros = np.zeros(len(IMU_CHANNELS), dtype=np.float32)
            return zeros, zeros, zeros, 0.0
        count = data["prefix_count"][right] - data["prefix_count"][left]
        total = data["prefix_sum"][right] - data["prefix_sum"][left]
        square = data["prefix_square"][right] - data["prefix_square"][left]
        safe = np.maximum(count, 1)
        mean = total / safe
        variance = np.maximum(square / safe - mean**2, 0.0)
        std = np.sqrt(variance)
        rms = np.sqrt(np.maximum(square / safe, 0.0))
        coverage = float(np.mean(count / max(right - left, 1)))
        return (
            mean.astype(np.float32),
            std.astype(np.float32),
            rms.astype(np.float32),
            coverage,
        )


def cache_sequence_imu(
    processed_root: Path, sequence_relative_path: str, destination: Path
) -> None:
    if destination.is_file():
        return
    frame = pd.read_parquet(
        processed_root / sequence_relative_path / "imu.parquet",
        columns=["timestamp_s", *IMU_CHANNELS, "acc_valid", "gyro_valid"],
    ).sort_values("timestamp_s")
    timestamp = frame["timestamp_s"].to_numpy(np.float64)
    # Canonical ADVIO interleaves accelerometer and gyroscope rows. A small
    # number share the same sensor timestamp, but row order is stable and no
    # timestamp decreases. searchsorted over this nondecreasing stream keeps
    # both modalities in the same causal interval.
    if np.any(~np.isfinite(timestamp)) or np.any(np.diff(timestamp) < 0):
        raise ValueError(f"invalid IMU timestamps: {sequence_relative_path}")
    values = frame[list(IMU_CHANNELS)].to_numpy(np.float32)
    valid = np.column_stack(
        [
            np.repeat(frame["acc_valid"].fillna(False).to_numpy(bool)[:, None], 3, 1),
            np.repeat(frame["gyro_valid"].fillna(False).to_numpy(bool)[:, None], 3, 1),
        ]
    )
    valid &= np.isfinite(values)
    clean = np.where(valid, values, 0.0).astype(np.float64)
    prefix_sum = np.vstack([np.zeros((1, 6)), np.cumsum(clean, axis=0)])
    prefix_square = np.vstack([np.zeros((1, 6)), np.cumsum(clean**2, axis=0)])
    prefix_count = np.vstack(
        [np.zeros((1, 6), dtype=np.int64), np.cumsum(valid, axis=0, dtype=np.int64)]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        timestamp_s=timestamp,
        values=values,
        valid=valid,
        prefix_sum=prefix_sum,
        prefix_square=prefix_square,
        prefix_count=prefix_count,
    )


def raw_features(
    row: pd.Series | dict[str, Any],
    sensor_store: SensorStore,
    *,
    selected: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    get = row.get if isinstance(row, dict) else row.get
    cached_scalar = get("scalar_feature_values")
    cached_event = get("event_feature_values")
    if selected is None and cached_scalar is not None and cached_event is not None:
        scalar = _as_array(cached_scalar, np.float32)
        event = np.asarray(list(cached_event), dtype=np.float32)
        if scalar.shape != (len(SCALAR_FEATURE_NAMES),) or event.ndim != 2:
            raise ValueError("invalid cached feature shape")
        if event.shape[1] != len(EVENT_FEATURE_NAMES):
            raise ValueError("invalid cached event feature dimension")
        return scalar, event
    timestamp = _as_array(get("event_timestamp_s"), float)
    pressure = _as_array(get("event_pressure_pa"), float)
    anomaly = _as_array(get("event_anomaly"), bool)
    if len(timestamp) != len(pressure) or len(timestamp) != len(anomaly):
        raise ValueError("cached pressure arrays have different lengths")
    if selected is not None:
        timestamp, pressure, anomaly = (
            timestamp[selected],
            pressure[selected],
            anomaly[selected],
        )
    _strict_timestamps(timestamp)
    sequence = str(get("sequence_id"))
    start = float(get("window_start"))
    end = float(get("window_end"))
    duration = float(get("duration"))
    physics = float(get("delta_h_physics"))
    imu_mean, imu_std, imu_rms, imu_coverage = sensor_store.stats(
        sequence, start, end
    )
    relative = np.log(pressure / pressure[0])
    delta_t = np.r_[0.0, np.diff(timestamp)]
    delta_p = np.r_[0.0, np.diff(pressure)]
    rate = np.divide(delta_p, delta_t, out=np.zeros_like(delta_p), where=delta_t > 0)
    curvature = np.diff(rate[1:]) if len(rate) > 2 else np.zeros(1)
    cumulative_physics = hypsometric_delta_height(pressure[0], pressure)
    event_imu_mean = np.zeros((len(timestamp), 6), dtype=np.float32)
    event_imu_std = np.zeros((len(timestamp), 6), dtype=np.float32)
    event_coverage = np.zeros(len(timestamp), dtype=np.float32)
    for index in range(1, len(timestamp)):
        mean, std, _, coverage = sensor_store.stats(
            sequence, float(timestamp[index - 1]), float(timestamp[index])
        )
        event_imu_mean[index] = mean
        event_imu_std[index] = std
        event_coverage[index] = coverage
    event = np.column_stack(
        [
            relative,
            delta_p / 10.0,
            delta_t,
            rate,
            cumulative_physics,
            anomaly.astype(float),
            event_coverage,
            event_imu_mean,
            event_imu_std,
        ]
    ).astype(np.float32)
    target_rate = get("target_rate_hz")
    target_rate_value = float(target_rate)
    scalar = np.r_[
        physics,
        float(np.log(float(get("p_end")) / float(get("p_start")))),
        (float(get("p_end")) - float(get("p_start"))) / 10.0,
        (pressure[-1] - pressure[0]) / max(duration, 1e-12),
        float(np.mean(curvature)),
        float(np.std(curvature)),
        duration,
        len(timestamp),
        len(timestamp) / max(duration, 1e-12),
        float(np.mean(relative)),
        float(np.std(relative)),
        float(np.ptp(relative)),
        float(np.mean(anomaly)),
        1.0,
        min(1.0, max(0.0, (timestamp[-1] - timestamp[0]) / max(duration, 1e-12))),
        target_rate_value,
        imu_mean,
        imu_std,
        imu_rms,
    ].astype(np.float32)
    if len(scalar) != len(SCALAR_FEATURE_NAMES) or event.shape[1] != len(
        EVENT_FEATURE_NAMES
    ):
        raise AssertionError("feature dimension mismatch")
    if not np.isfinite(scalar).all() or not np.isfinite(event).all():
        raise ValueError("nonfinite deployment feature")
    return scalar, event


def fit_window_normalizer(
    frame: pd.DataFrame,
    sensor_store: SensorStore,
    *,
    train_groups: Iterable[str],
    minimum_std: float = 1e-6,
) -> WindowNormalizer:
    groups = tuple(sorted(set(map(str, train_groups))))
    selected = frame.loc[
        frame["sequence_id"].astype(str).isin(groups)
        & frame["window_kind"].eq("duration")
        & frame["train_stride_eligible"].fillna(False)
    ]
    if not len(selected) or set(selected["sequence_id"].unique()) != set(groups):
        raise ValueError("normalizer training groups are incomplete")
    scalar_values: list[np.ndarray] = []
    event_values: list[np.ndarray] = []
    for _, row in selected.iterrows():
        scalar, event = raw_features(row, sensor_store)
        scalar_values.append(scalar)
        event_values.append(event)
    scalar_array = np.stack(scalar_values).astype(np.float64)
    event_array = np.concatenate(event_values).astype(np.float64)
    scalar_mean = scalar_array.mean(axis=0)
    event_mean = event_array.mean(axis=0)
    scalar_std = np.maximum(scalar_array.std(axis=0), minimum_std)
    event_std = np.maximum(event_array.std(axis=0), minimum_std)
    payload = {
        "scalar_mean": scalar_mean.tolist(),
        "scalar_std": scalar_std.tolist(),
        "event_mean": event_mean.tolist(),
        "event_std": event_std.tolist(),
        "scalar_feature_names": list(SCALAR_FEATURE_NAMES),
        "event_feature_names": list(EVENT_FEATURE_NAMES),
        "train_groups": groups,
        "fit_window_count": len(selected),
        "fit_event_count": len(event_array),
    }
    return WindowNormalizer(
        scalar_mean=tuple(map(float, scalar_mean)),
        scalar_std=tuple(map(float, scalar_std)),
        event_mean=tuple(map(float, event_mean)),
        event_std=tuple(map(float, event_std)),
        scalar_feature_names=SCALAR_FEATURE_NAMES,
        event_feature_names=EVENT_FEATURE_NAMES,
        train_groups=groups,
        fit_window_count=len(selected),
        fit_event_count=len(event_array),
        state_hash=canonical_hash(payload),
    )


def attach_feature_lookup(frame: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    keys = ["sequence_id", "window_id", "sampling_view"]
    required = {*keys, "scalar_feature_values", "event_feature_values"}
    if required - set(lookup):
        raise ValueError("feature lookup is incomplete")
    if lookup.duplicated(keys).any():
        raise ValueError("feature lookup has duplicate window/view keys")
    result = frame.merge(lookup[list(required)], on=keys, how="left", validate="many_to_one")
    if result["scalar_feature_values"].isna().any() or result[
        "event_feature_values"
    ].isna().any():
        raise RuntimeError("feature lookup did not cover every role row")
    return result


def _mark_train_stride(frame: pd.DataFrame, stride_s: float) -> pd.Series:
    eligible = pd.Series(False, index=frame.index)
    for (_, _), group in frame.groupby(["sequence_id", "requested_duration_s"]):
        ordered = group.sort_values("window_start")
        origin = float(ordered["window_start"].min())
        bins = np.floor((ordered["window_start"].to_numpy(float) - origin) / stride_s)
        first = ordered.groupby(bins, sort=True).head(1).index
        eligible.loc[first] = True
    return eligible


def _base_windows(
    events: pd.DataFrame,
    horizons: pd.DataFrame,
    *,
    kind: str,
) -> pd.DataFrame:
    event_map = {
        str(sequence): group.sort_values("baro_event_index").reset_index(drop=True)
        for sequence, group in events.loc[events["dataset_id"].eq("ADVIO")].groupby(
            "sequence_id"
        )
    }
    rows: list[dict[str, Any]] = []
    for item in horizons.loc[horizons["valid"].fillna(False)].itertuples(index=False):
        sequence = str(item.sequence_id)
        source = event_map[sequence]
        start = int(item.start_event_index)
        end = int(item.end_event_index)
        segment = source.iloc[start : end + 1]
        if len(segment) < 2:
            raise ValueError("window has fewer than two native endpoint events")
        if segment["timestamp_s"].duplicated().any():
            raise ValueError("ADVIO pressure timestamps are not strictly increasing")
        p_start = float(segment.iloc[0]["pressure_pa"])
        p_end = float(segment.iloc[-1]["pressure_pa"])
        z_start = float(segment.iloc[0]["reference_height_at_event_m"])
        z_end = float(segment.iloc[-1]["reference_height_at_event_m"])
        duration = float(segment.iloc[-1]["timestamp_s"] - segment.iloc[0]["timestamp_s"])
        requested = (
            float(item.requested_duration_s)
            if kind == "duration"
            else float(item.event_count)
        )
        physical = float(hypsometric_delta_height(p_start, p_end))
        reference = z_end - z_start
        rows.append(
            {
                "window_id": window_id(sequence, start, end, kind, requested),
                "window_kind": kind,
                "sequence_id": sequence,
                "fold_id": "assigned_on_export",
                "window_start": float(segment.iloc[0]["timestamp_s"]),
                "window_end": float(segment.iloc[-1]["timestamp_s"]),
                "duration": duration,
                "requested_duration_s": (
                    float(item.requested_duration_s) if kind == "duration" else np.nan
                ),
                "event_horizon": int(item.event_count) if kind != "duration" else -1,
                "native_event_count": len(segment),
                "p_start": p_start,
                "p_end": p_end,
                "delta_h_physics": physical,
                "delta_h_reference": reference,
                "residual_target": reference - physical,
                "barometer_features": "materialized_by_dataset_from_causal_events",
                "imu_segment": json.dumps(
                    {
                        "cache": f"sensors/{sequence}.npz",
                        "left_open_time_s": float(segment.iloc[0]["timestamp_s"]),
                        "right_closed_time_s": float(segment.iloc[-1]["timestamp_s"]),
                    },
                    sort_keys=True,
                ),
                "start_source_event_index": start,
                "end_source_event_index": end,
                "sequence_relative_path": str(source.iloc[0]["sequence_relative_path"]),
                "native_event_timestamp_s": segment["timestamp_s"].astype(float).tolist(),
                "native_event_pressure_pa": segment["pressure_pa"].astype(float).tolist(),
                "native_event_anomaly": segment["pressure_anomaly_flag"].fillna(False).astype(bool).tolist(),
                "incomplete_window": False,
            }
        )
    return pd.DataFrame(rows)


def expand_views(
    base: pd.DataFrame,
    *,
    view_rates: dict[str, float | None] | None = None,
) -> pd.DataFrame:
    view_rates = DETERMINISTIC_VIEW_RATES if view_rates is None else view_rates
    rows: list[dict[str, Any]] = []
    for record in base.to_dict("records"):
        timestamp = _as_array(record.pop("native_event_timestamp_s"), float)
        pressure = _as_array(record.pop("native_event_pressure_pa"), float)
        anomaly = _as_array(record.pop("native_event_anomaly"), bool)
        for view, rate in view_rates.items():
            indexes = causal_view_indices(timestamp, rate)
            row = dict(record)
            row.update(
                {
                    "sampling_view": view,
                    "sampling_strategy": (
                        "native" if rate is None else "causal_last_observation"
                    ),
                    "target_rate_hz": -1.0 if rate is None else float(rate),
                    "event_timestamp_s": timestamp[indexes].tolist(),
                    "event_pressure_pa": pressure[indexes].tolist(),
                    "event_anomaly": anomaly[indexes].tolist(),
                    "event_count": int(len(indexes)),
                    "realized_event_rate": float(
                        len(indexes) / max(float(record["duration"]), 1e-12)
                    ),
                    "supported": bool(len(indexes) >= 2),
                    "unsupported_reason": "" if len(indexes) >= 2 else "fewer_than_two_events",
                }
            )
            if not np.isclose(float(row["event_pressure_pa"][0]), row["p_start"]):
                raise AssertionError("view changed start endpoint")
            if not np.isclose(float(row["event_pressure_pa"][-1]), row["p_end"]):
                raise AssertionError("view changed end endpoint")
            rows.append(row)
    return pd.DataFrame(rows)


def build_advio_windows(
    processed_root: Path, *, train_stride_s: float
) -> pd.DataFrame:
    indexes = processed_root / "indexes"
    events = pd.read_parquet(indexes / "baro_events.parquet")
    duration = _base_windows(
        events,
        pd.read_parquet(indexes / "advio_time_horizons.parquet"),
        kind="duration",
    )
    duration["train_stride_eligible"] = _mark_train_stride(duration, train_stride_s)
    event_horizons = pd.read_parquet(indexes / "advio_event_horizons.parquet")
    event_horizons = event_horizons.loc[event_horizons["event_count"].isin([1, 8])]
    event = _base_windows(events, event_horizons, kind="event")
    event["train_stride_eligible"] = False
    result = expand_views(pd.concat([duration, event], ignore_index=True))
    if result[list(LABEL_COLUMNS)].isna().any().any():
        raise ValueError("valid ADVIO window has a missing label")
    return result


def build_perfloc_windows(processed_root: Path) -> pd.DataFrame:
    """Build the frozen 388-interval zero-shot table without calibration."""

    indexes = processed_root / "indexes"
    intervals = pd.read_parquet(indexes / "perfloc_anchor_intervals.parquet")
    intervals = intervals.loc[
        intervals["is_independent_eval_unit"].fillna(False)
        & intervals["eligible_for_core_dataloader"].fillna(False)
    ].copy()
    if len(intervals) != 388 or intervals["collection_run_id"].nunique() != 4:
        raise RuntimeError("frozen PerfLoc zero-shot unit set is not 388 intervals/4 runs")
    events = pd.read_parquet(indexes / "baro_events.parquet")
    perfloc_events = events.loc[~events["dataset_id"].eq("ADVIO")].copy()

    # PerfLoc application-clock timestamps are only millisecond-resolution and
    # may therefore contain collisions between distinct barometer events.
    # Recover the strictly ordered high-resolution sensor clock from each
    # sequence's canonical barometer table.  baro_event_index is verified
    # positionally before the sensor timestamp is attached, so no event,
    # pressure observation, anomaly flag, or reference label is modified.
    event_map: dict[str, pd.DataFrame] = {}

    for sequence, group in perfloc_events.groupby("sequence_id", sort=False):
        source = (
            group.sort_values("baro_event_index")
            .reset_index(drop=True)
            .copy()
        )

        event_index = pd.to_numeric(
            source["baro_event_index"], errors="raise"
        ).to_numpy(np.int64)

        if len(np.unique(event_index)) != len(event_index):
            raise RuntimeError(
                f"duplicate PerfLoc baro_event_index in {sequence}"
            )

        relative_paths = (
            source["sequence_relative_path"]
            .dropna()
            .astype(str)
            .unique()
        )
        if len(relative_paths) != 1:
            raise RuntimeError(
                f"expected exactly one PerfLoc sequence path for {sequence}, "
                f"got {relative_paths.tolist()}"
            )

        barometer_path = (
            processed_root
            / relative_paths[0]
            / "barometer.parquet"
        )
        if not barometer_path.exists():
            raise FileNotFoundError(
                f"missing PerfLoc barometer table: {barometer_path}"
            )

        barometer = pd.read_parquet(
            barometer_path,
            columns=[
                "timestamp_s",
                "sensor_timestamp_local_s",
                "pressure_pa",
            ],
        )

        if (
            len(event_index) == 0
            or event_index.min() < 0
            or event_index.max() >= len(barometer)
        ):
            raise RuntimeError(
                f"baro_event_index is outside canonical table for {sequence}"
            )

        selected = (
            barometer.iloc[event_index]
            .reset_index(drop=True)
        )

        source_timestamp = pd.to_numeric(
            source["timestamp_s"], errors="coerce"
        ).to_numpy(np.float64)
        selected_timestamp = pd.to_numeric(
            selected["timestamp_s"], errors="coerce"
        ).to_numpy(np.float64)

        if not np.allclose(
            source_timestamp,
            selected_timestamp,
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        ):
            raise RuntimeError(
                f"PerfLoc application timestamps do not align for {sequence}"
            )

        source_pressure = pd.to_numeric(
            source["pressure_pa"], errors="coerce"
        ).to_numpy(np.float64)
        selected_pressure = pd.to_numeric(
            selected["pressure_pa"], errors="coerce"
        ).to_numpy(np.float64)

        if not np.allclose(
            source_pressure,
            selected_pressure,
            rtol=0.0,
            atol=1e-6,
            equal_nan=True,
        ):
            raise RuntimeError(
                f"PerfLoc pressure observations do not align for {sequence}"
            )

        sensor_timestamp = pd.to_numeric(
            selected["sensor_timestamp_local_s"],
            errors="coerce",
        ).to_numpy(np.float64)

        if (
            np.any(~np.isfinite(sensor_timestamp))
            or len(sensor_timestamp) < 2
            or np.any(np.diff(sensor_timestamp) <= 0)
        ):
            raise RuntimeError(
                f"invalid high-resolution PerfLoc sensor clock for {sequence}"
            )

        source["sensor_timestamp_local_s"] = sensor_timestamp
        event_map[str(sequence)] = source
    rows = []
    for item in intervals.itertuples(index=False):
        sequence = str(item.sequence_id)
        source = event_map[sequence]
        start = int(item.start_barometer_event_index)
        end = int(item.end_barometer_event_index)
        segment = source.iloc[start : end + 1]
        if len(segment) < 2:
            raise RuntimeError("PerfLoc interval has fewer than two pressure events")
        p_start = float(segment.iloc[0]["pressure_pa"])
        p_end = float(segment.iloc[-1]["pressure_pa"])
        physical = float(hypsometric_delta_height(p_start, p_end))
        reference = float(item.delta_height_m)
        identifier = hashlib.sha256(
            f"PerfLoc|{sequence}|{item.start_anchor_id}|{item.end_anchor_id}".encode()
        ).hexdigest()[:24]
        rows.append(
            {
                "window_id": identifier,
                "window_kind": "perfloc_interval",
                "sequence_id": sequence,
                "fold_id": "zero_shot",
                "collection_run_id": str(item.collection_run_id),
                "device_id": str(item.device_id),
                "scenario_id": str(item.scenario_id),
                "window_start": float(segment.iloc[0]["timestamp_s"]),
                "window_end": float(segment.iloc[-1]["timestamp_s"]),
                "duration": float(
                    segment.iloc[-1]["sensor_timestamp_local_s"]
                    - segment.iloc[0]["sensor_timestamp_local_s"]
                ),
                "anchor_duration_s": float(item.delta_t_s),
                "requested_duration_s": np.nan,
                "event_horizon": -1,
                "native_event_count": len(segment),
                "p_start": p_start,
                "p_end": p_end,
                "delta_h_physics": physical,
                "delta_h_reference": reference,
                "residual_target": reference - physical,
                "barometer_features": "materialized_by_dataset_from_causal_events",
                "imu_segment": json.dumps(
                    {
                        "cache": f"sensors/{sequence}.npz",
                        "left_open_time_s": float(segment.iloc[0]["timestamp_s"]),
                        "right_closed_time_s": float(segment.iloc[-1]["timestamp_s"]),
                    },
                    sort_keys=True,
                ),
                "start_source_event_index": start,
                "end_source_event_index": end,
                "sequence_relative_path": str(source.iloc[0]["sequence_relative_path"]),
                "native_event_timestamp_s": (
                    float(segment.iloc[0]["timestamp_s"])
                    + (
                        segment["sensor_timestamp_local_s"].astype(float)
                        - float(segment.iloc[0]["sensor_timestamp_local_s"])
                    )
                ).tolist(),
                "native_event_pressure_pa": segment["pressure_pa"].astype(float).tolist(),
                "native_event_anomaly": segment["pressure_anomaly_flag"].fillna(False).astype(bool).tolist(),
                "incomplete_window": False,
                "train_stride_eligible": False,
            }
        )
    return expand_views(
        pd.DataFrame(rows),
        view_rates={
            "native": None,
            "causal_1hz": 1.0,
            "causal_0p75hz": 0.75,
            "causal_0p5hz": 0.5,
            "causal_0p25hz": 0.25,
        },
    )


def write_role_cache(
    windows: pd.DataFrame,
    *,
    fold: dict[str, Any],
    fold_index: int,
    cache_root: Path,
    final: bool,
) -> None:
    fold_id = str(fold["fold_id"])
    if final:
        selected = windows.loc[
            windows["sequence_id"].isin(fold["test_groups"])
            & windows["sampling_view"].isin(["native", "causal_0p5hz", "causal_0p25hz"])
        ].copy()
        selected["fold_id"] = fold_id
        root = cache_root / "final_locked" / f"fold_{fold_index}"
        feature_columns = [column for column in selected.columns if column not in LABEL_COLUMNS]
        root.mkdir(parents=True, exist_ok=True)
        selected[feature_columns].to_parquet(root / "test_features.parquet", index=False)
        selected[["window_id", "sampling_view", *LABEL_COLUMNS]].to_parquet(
            root / "test_labels.parquet", index=False
        )
        return
    root = cache_root / "dev" / f"fold_{fold_index}"
    root.mkdir(parents=True, exist_ok=True)
    for role, key in (("train", "train_groups"), ("validation", "validation_groups")):
        selected = windows.loc[windows["sequence_id"].isin(fold[key])].copy()
        selected["fold_id"] = fold_id
        selected.to_parquet(root / f"{role}_windows.parquet", index=False)


class WindowDataset(Dataset):
    """One physical window with two independently sampled causal views."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        sensor_root: str | Path,
        normalizer: WindowNormalizer,
        seed: int,
        training: bool,
        view: str = "native",
        train_views: tuple[str, ...] = tuple(DETERMINISTIC_VIEW_RATES) + ("random_thinning",),
        keep_probability: tuple[float, float] = (0.3, 1.0),
        duration_only: bool = True,
        train_stride_only: bool = True,
        preload_features: bool = True,
        sensor_cache_size: int = 32,
        compact_rows: bool = False,
        paired_views: bool = True,
    ) -> None:
        selected = frame.loc[frame["supported"].fillna(False)].copy()
        if duration_only:
            selected = selected.loc[selected["window_kind"].eq("duration")]
        if training and train_stride_only:
            selected = selected.loc[selected["train_stride_eligible"].fillna(False)]
        if not len(selected):
            raise ValueError("no eligible windows")
        self.rows = {}
        for row in selected.itertuples(index=False):
            values = row._asdict()
            key = (str(row.window_id), str(row.sampling_view))
            self.rows[key] = values if compact_rows else pd.Series(values)
        self.window_ids = sorted({key[0] for key in self.rows})
        self.sensor_store = SensorStore(sensor_root, cache_size=sensor_cache_size)
        self.normalizer = normalizer
        self.seed = int(seed)
        self.training = bool(training)
        self.view = str(view)
        self.train_views = tuple(train_views)
        self.keep_probability = tuple(map(float, keep_probability))
        self.paired_views = bool(paired_views)
        self.epoch = 0
        self.prepared: dict[tuple[str, str], dict[str, Any]] = {}
        if (
            preload_features
            and "scalar_feature_values" in selected
            and "event_feature_values" in selected
        ):
            for key, row in self.rows.items():
                self.prepared[key] = self._materialize(row, None)
        available_sequences = {
            str(self.rows[(item, "native")]["sequence_id"]) for item in self.window_ids
        }
        if available_sequences - set(normalizer.train_groups) and training:
            raise ValueError("training dataset contains a group outside normalizer fit groups")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.window_ids)

    def _rng(self, index: int, branch: int) -> np.random.Generator:
        payload = f"{self.seed}|{self.epoch}|{index}|{branch}".encode()
        derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
        return np.random.default_rng(derived)

    def _view(
        self, window: str, index: int, branch: int
    ) -> tuple[pd.Series | dict[str, Any], np.ndarray | None]:
        if not self.training:
            return self.rows[(window, self.view)], None
        rng = self._rng(index, branch)
        chosen = str(rng.choice(self.train_views))
        if chosen != "random_thinning":
            return self.rows[(window, chosen)], None
        native = self.rows[(window, "native")]
        probability = float(rng.uniform(*self.keep_probability))
        selected = thinning_indices(
            len(_as_array(native["event_timestamp_s"])),
            keep_probability=probability,
            seed=int(rng.integers(0, 2**32 - 1)),
        )
        thinned = native.copy()
        thinned["sampling_view"] = "random_thinning"
        thinned["sampling_strategy"] = "bernoulli_thinning_endpoints_retained"
        thinned["target_rate_hz"] = probability
        return thinned, selected

    def _materialize(
        self, row: pd.Series | dict[str, Any], selected: np.ndarray | None
    ) -> dict[str, Any]:
        key = (str(row["window_id"]), str(row["sampling_view"]))
        if selected is None and key in self.prepared:
            return self.prepared[key]
        scalar, event = raw_features(row, self.sensor_store, selected=selected)
        return {
            "scalar": self.normalizer.scalar(scalar),
            "event": self.normalizer.event(event),
            "physics": float(row["delta_h_physics"]),
            "target": float(row.get("delta_h_reference", 0.0)),
            "residual_target": float(row.get("residual_target", 0.0)),
            "target_available": bool(
                ("delta_h_reference" in row)
                and np.isfinite(float(row.get("delta_h_reference", np.nan)))
            ),
            "duration": float(row["duration"]),
            "requested_duration_s": float(row["requested_duration_s"]),
            "event_horizon": int(row["event_horizon"]),
            "window_start": float(row["window_start"]),
            "window_end": float(row["window_end"]),
            "start_source_event_index": int(row["start_source_event_index"]),
            "end_source_event_index": int(row["end_source_event_index"]),
            "sequence_id": str(row["sequence_id"]),
            "window_id": str(row["window_id"]),
            "sampling_view": str(row["sampling_view"]),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        window = self.window_ids[index]
        first_row, first_selected = self._view(window, index, 0)
        first = self._materialize(first_row, first_selected)
        if not self.paired_views:
            return {"view1": first, "view2": first}
        second_row, second_selected = self._view(window, index, 1)
        return {
            "view1": first,
            "view2": self._materialize(second_row, second_selected),
        }


def _pad_views(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
    batch = [item[key] for item in items]
    maximum = max(len(item["event"]) for item in batch)
    events = np.zeros((len(batch), maximum, len(EVENT_FEATURE_NAMES)), np.float32)
    mask = np.zeros((len(batch), maximum), bool)
    for index, item in enumerate(batch):
        length = len(item["event"])
        events[index, :length] = item["event"]
        mask[index, :length] = True
    return {
        "scalar": torch.from_numpy(np.stack([item["scalar"] for item in batch])),
        "events": torch.from_numpy(events),
        "event_mask": torch.from_numpy(mask),
        "physics": torch.tensor([item["physics"] for item in batch], dtype=torch.float32),
        "target": torch.tensor([item["target"] for item in batch], dtype=torch.float32),
        "residual_target": torch.tensor(
            [item["residual_target"] for item in batch], dtype=torch.float32
        ),
        "target_available": torch.tensor(
            [item["target_available"] for item in batch], dtype=torch.bool
        ),
        "duration": torch.tensor([item["duration"] for item in batch], dtype=torch.float32),
        "requested_duration_s": torch.tensor(
            [item["requested_duration_s"] for item in batch], dtype=torch.float32
        ),
        "event_horizon": torch.tensor(
            [item["event_horizon"] for item in batch], dtype=torch.int64
        ),
        "window_start": torch.tensor(
            [item["window_start"] for item in batch], dtype=torch.float64
        ),
        "window_end": torch.tensor(
            [item["window_end"] for item in batch], dtype=torch.float64
        ),
        "start_source_event_index": torch.tensor(
            [item["start_source_event_index"] for item in batch], dtype=torch.int64
        ),
        "end_source_event_index": torch.tensor(
            [item["end_source_event_index"] for item in batch], dtype=torch.int64
        ),
        "sequence_id": [item["sequence_id"] for item in batch],
        "window_id": [item["window_id"] for item in batch],
        "sampling_view": [item["sampling_view"] for item in batch],
    }


def collate_windows(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not items:
        raise ValueError("cannot collate an empty list")
    return {"view1": _pad_views(items, "view1"), "view2": _pad_views(items, "view2")}

"""Lazy canonical datasets for event, multihorizon, and sparse supervision."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from barofusion.preprocessing.imu_intervals import interval_rows
from barofusion.preprocessing.normalization import NormalizerState

PHASE6_EVENT_FEATURE_NAMES = (
    "log_pressure_ratio",
    "pressure_difference_scaled",
    "pressure_rate_normalized",
    "physical_delta_height_m",
    "delta_t_normalized",
    "previous_delta_t_normalized",
    "elapsed_time_scaled",
    "rolling_relative_pressure_mean",
    "rolling_relative_pressure_std",
    "rolling_relative_pressure_range",
    "pressure_anomaly_flag",
    "pressure_valid",
    "complete_imu_interval",
)

PHASE6_IMU_MODES = (
    "real",
    "zero",
    "shuffle_within_sequence",
    "shuffle_across_sequences",
)


class LazySequenceStore:
    """Small LRU cache; only requested canonical sequences are loaded."""

    def __init__(self, processed_root: str | Path, *, cache_size: int = 2) -> None:
        self.processed_root = Path(processed_root)
        self.cache_size = int(cache_size)
        self._imu: OrderedDict[str, pd.DataFrame] = OrderedDict()

    def imu(self, relative_path: str) -> pd.DataFrame:
        if relative_path in self._imu:
            self._imu.move_to_end(relative_path)
            return self._imu[relative_path]
        frame = pd.read_parquet(self.processed_root / relative_path / "imu.parquet")
        self._imu[relative_path] = frame
        self._imu.move_to_end(relative_path)
        while len(self._imu) > self.cache_size:
            self._imu.popitem(last=False)
        return frame


def _event_features(
    rows: pd.DataFrame, normalizer: NormalizerState | None
) -> np.ndarray:
    values = np.column_stack(
        [
            rows["relative_log_pressure"].to_numpy(float),
            rows["pressure_derivative_pa_s"].to_numpy(float),
            rows["delta_t_s"].to_numpy(float),
            rows["physical_delta_height_m"].to_numpy(float),
        ]
    ).astype(np.float32)
    if normalizer is not None and len(values):
        for index, feature in enumerate(
            ("relative_log_pressure", "pressure_derivative_pa_s", "delta_t_s")
        ):
            values[:, index] = normalizer.normalize(feature, values[:, index])
    return values


def _load_event_intervals(
    store: LazySequenceStore,
    event_rows: pd.DataFrame,
    normalizer: NormalizerState | None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    imu = store.imu(str(event_rows["sequence_relative_path"].iloc[0]))
    values_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    for event in event_rows.itertuples(index=False):
        values, mask = interval_rows(
            imu, int(event.imu_start_index), int(event.imu_end_index)
        )
        if normalizer is not None:
            values = normalizer.normalize_imu(values, mask)
        values_list.append(values)
        mask_list.append(mask)
    return values_list, mask_list


def _metadata(row: pd.Series) -> dict[str, Any]:
    return {
        key: row[key]
        for key in (
            "dataset_id",
            "sequence_id",
            "scenario_id",
            "collection_run_id",
            "device_id",
        )
        if key in row
    }


class ADVIOEventSequenceDataset(Dataset):
    """One supervised native ADVIO pressure increment per item."""

    def __init__(
        self,
        events: pd.DataFrame,
        processed_root: str | Path,
        *,
        allowed_sequence_ids: list[str] | tuple[str, ...],
        normalizer: NormalizerState | None = None,
        cache_size: int = 2,
    ) -> None:
        allowed = set(map(str, allowed_sequence_ids))
        frame = events.loc[
            (events["dataset_id"] == "ADVIO")
            & events["event_training_valid"].fillna(False)
            & events["target_available"].fillna(False)
            & events["sequence_id"].astype(str).isin(allowed)
        ].copy()
        if not len(frame):
            raise ValueError("no eligible ADVIO events in allowed sequences")
        if set(frame["sequence_id"].astype(str).unique()) - allowed:
            raise ValueError("dataset rows cross the allowed sequence boundary")
        self.frame = frame.reset_index(drop=True)
        self.events = events
        self.normalizer = normalizer
        self.store = LazySequenceStore(processed_root, cache_size=cache_size)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        event_rows = self.frame.iloc[[index]]
        imu_values, imu_masks = _load_event_intervals(
            self.store, event_rows, self.normalizer
        )
        return {
            "imu_intervals": imu_values,
            "imu_interval_masks": imu_masks,
            "baro_features": _event_features(event_rows, self.normalizer),
            "event_delta_t": event_rows["delta_t_s"].to_numpy(np.float32),
            "physics_event_delta_h": event_rows[
                "physical_delta_height_m"
            ].to_numpy(np.float32),
            "physics_delta_h": float(row["physical_delta_height_m"]),
            "target_delta_h": float(row["reference_delta_height_m"]),
            "target_residual": float(row["residual_target_m"]),
            "target_available": True,
            "sample_weight": 1.0,
            "missing_modality_mask": np.array([False, False, False]),
            "metadata": _metadata(row),
            "quality_flags": str(row["source_quality_flags"]),
        }


class ADVIOMultiHorizonDataset(Dataset):
    """Variable event-history ADVIO supervision without copied subsequences."""

    def __init__(
        self,
        horizons: pd.DataFrame,
        events: pd.DataFrame,
        processed_root: str | Path,
        *,
        allowed_sequence_ids: list[str] | tuple[str, ...],
        normalizer: NormalizerState | None = None,
        cache_size: int = 2,
    ) -> None:
        allowed = set(map(str, allowed_sequence_ids))
        frame = horizons.loc[
            horizons["valid"].fillna(False)
            & horizons["sequence_id"].astype(str).isin(allowed)
        ].copy()
        if not len(frame):
            raise ValueError("no eligible ADVIO horizons in allowed sequences")
        self.frame = frame.reset_index(drop=True)
        self.events = {
            sequence: group.sort_values("baro_event_index").reset_index(drop=True)
            for sequence, group in events.loc[
                events["dataset_id"] == "ADVIO"
            ].groupby("sequence_id")
        }
        self.normalizer = normalizer
        self.store = LazySequenceStore(processed_root, cache_size=cache_size)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        sequence = str(row["sequence_id"])
        event_rows = self.events[sequence].iloc[
            int(row["start_event_index"]) + 1 : int(row["end_event_index"]) + 1
        ]
        if not len(event_rows) or not event_rows["event_training_valid"].all():
            raise ValueError("horizon contains an invalid event interval")
        imu_values, imu_masks = _load_event_intervals(
            self.store, event_rows, self.normalizer
        )
        return {
            "imu_intervals": imu_values,
            "imu_interval_masks": imu_masks,
            "baro_features": _event_features(event_rows, self.normalizer),
            "event_delta_t": event_rows["delta_t_s"].to_numpy(np.float32),
            "physics_event_delta_h": event_rows[
                "physical_delta_height_m"
            ].to_numpy(np.float32),
            "physics_delta_h": float(row["physical_height_sum_m"]),
            "target_delta_h": float(row["reference_height_delta_m"]),
            "target_residual": float(row["residual_sum_target_m"]),
            "target_available": True,
            "sample_weight": 1.0,
            "missing_modality_mask": np.array([False, False, False]),
            "metadata": _metadata(row),
            "quality_flags": "ok",
        }


class PerfLocSparseAnchorDataset(Dataset):
    """Sparse anchor supervision with lazy event/IMU interval materialization."""

    def __init__(
        self,
        intervals: pd.DataFrame,
        events: pd.DataFrame,
        processed_root: str | Path,
        *,
        allowed_collection_runs: list[str] | tuple[str, ...],
        interval_types: tuple[str, ...] = ("adjacent_anchor_interval",),
        core_barometer_only: bool = True,
        normalizer: NormalizerState | None = None,
        cache_size: int = 2,
    ) -> None:
        allowed = set(map(str, allowed_collection_runs))
        mask = (
            intervals["collection_run_id"].astype(str).isin(allowed)
            & intervals["interval_type"].isin(interval_types)
        )
        if core_barometer_only:
            mask &= intervals["eligible_for_core_dataloader"].fillna(False)
        frame = intervals.loc[mask].copy()
        if not len(frame):
            raise ValueError("no eligible PerfLoc sparse intervals")
        if core_barometer_only and not frame["has_barometer"].all():
            raise ValueError("core barometer dataset contains missing pressure")
        self.frame = frame.reset_index(drop=True)
        self.events = {
            sequence: group.sort_values("baro_event_index").reset_index(drop=True)
            for sequence, group in events.loc[
                events["dataset_id"] != "ADVIO"
            ].groupby("sequence_id")
        }
        self.normalizer = normalizer
        self.store = LazySequenceStore(processed_root, cache_size=cache_size)
        self.core_barometer_only = core_barometer_only

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        sequence = str(row["sequence_id"])
        has_barometer = bool(row["has_barometer"]) and sequence in self.events
        if has_barometer:
            all_events = self.events[sequence]
            start = int(row["start_barometer_event_index"])
            end = int(row["end_barometer_event_index"])
            event_rows = all_events.iloc[start + 1 : end + 1]
            event_rows = event_rows.loc[
                event_rows["imu_start_index"].notna()
                & event_rows["imu_end_index"].notna()
            ]
            imu_values, imu_masks = _load_event_intervals(
                self.store, event_rows, self.normalizer
            )
            baro_features = _event_features(event_rows, self.normalizer)
            event_delta_t = event_rows["delta_t_s"].to_numpy(np.float32)
            event_physics = event_rows[
                "physical_delta_height_m"
            ].to_numpy(np.float32)
        else:
            if self.core_barometer_only:
                raise ValueError("missing pressure cannot enter core DataLoader")
            imu = self.store.imu(str(row["sequence_relative_path"]))
            values, mask = interval_rows(
                imu, int(row["start_imu_index"]), int(row["end_imu_index"])
            )
            if self.normalizer is not None:
                values = self.normalizer.normalize_imu(values, mask)
            imu_values, imu_masks = [values], [mask]
            baro_features = np.empty((0, 4), dtype=np.float32)
            event_delta_t = np.empty(0, dtype=np.float32)
            event_physics = np.empty(0, dtype=np.float32)
        return {
            "imu_intervals": imu_values,
            "imu_interval_masks": imu_masks,
            "baro_features": baro_features,
            "event_delta_t": event_delta_t,
            "physics_event_delta_h": event_physics,
            "physics_delta_h": float(row["physical_height_sum_m"]),
            "target_delta_h": float(row["delta_height_m"]),
            "target_residual": float(row["residual_sum_target_m"]),
            "target_available": bool(np.isfinite(row["residual_sum_target_m"])),
            "sample_weight": float(row["sample_weight"]),
            "missing_modality_mask": np.array(
                [not has_barometer, False, False]
            ),
            "metadata": _metadata(row),
            "quality_flags": str(row["source_quality_flags"]),
        }


def collate_asynchronous_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad event history and each event's variable-length native IMU interval."""

    if not items:
        raise ValueError("cannot collate an empty batch")
    batch_size = len(items)
    max_events = max(1, max(len(item["imu_intervals"]) for item in items))
    max_imu = max(
        1,
        max(
            (len(interval) for item in items for interval in item["imu_intervals"]),
            default=0,
        ),
    )
    imu_values = np.zeros((batch_size, max_events, max_imu, 6), dtype=np.float32)
    imu_mask = np.zeros((batch_size, max_events, max_imu, 6), dtype=bool)
    event_history_mask = np.zeros((batch_size, max_events), dtype=bool)
    baro_features = np.zeros((batch_size, max_events, 4), dtype=np.float32)
    event_delta_t = np.zeros((batch_size, max_events), dtype=np.float32)
    physics_event_delta_h = np.zeros((batch_size, max_events), dtype=np.float32)
    for batch_index, item in enumerate(items):
        for event_index, (values, mask) in enumerate(
            zip(
                item["imu_intervals"],
                item["imu_interval_masks"],
                strict=True,
            )
        ):
            length = len(values)
            imu_values[batch_index, event_index, :length] = values
            imu_mask[batch_index, event_index, :length] = mask
            event_history_mask[batch_index, event_index] = True
        count = len(item["baro_features"])
        if count:
            baro_features[batch_index, :count] = item["baro_features"]
            event_delta_t[batch_index, :count] = item["event_delta_t"]
            physics_event_delta_h[batch_index, :count] = item[
                "physics_event_delta_h"
            ]
    target_delta = np.array(
        [item["target_delta_h"] for item in items], dtype=np.float32
    )
    target_residual = np.array(
        [item["target_residual"] for item in items], dtype=np.float32
    )
    target_available = np.array(
        [item["target_available"] for item in items], dtype=bool
    )
    target_delta[~target_available] = 0.0
    target_residual[~target_available] = 0.0
    return {
        "imu_values": torch.from_numpy(imu_values),
        "imu_mask": torch.from_numpy(imu_mask),
        "baro_features": torch.from_numpy(baro_features),
        "event_delta_t": torch.from_numpy(event_delta_t),
        "physics_event_delta_h": torch.from_numpy(physics_event_delta_h),
        "event_history_mask": torch.from_numpy(event_history_mask),
        "physics_delta_h": torch.tensor(
            [item["physics_delta_h"] for item in items], dtype=torch.float32
        ),
        "target_delta_h": torch.from_numpy(target_delta),
        "target_residual": torch.from_numpy(target_residual),
        "target_available_mask": torch.from_numpy(target_available),
        "missing_modality_mask": torch.from_numpy(
            np.stack([item["missing_modality_mask"] for item in items])
        ),
        "sample_weight": torch.tensor(
            [item["sample_weight"] for item in items], dtype=torch.float32
        ),
        "metadata": [item["metadata"] for item in items],
        "quality_flags": [item["quality_flags"] for item in items],
    }


def build_causal_event_features(
    event_rows: pd.DataFrame,
    normalizer: NormalizerState,
    *,
    rolling_window: int = 8,
) -> np.ndarray:
    """Build label-free event features from current/past pressure only."""

    rows = event_rows.sort_values("baro_event_index").reset_index(drop=True)
    pressure = rows["pressure_pa"].to_numpy(float)
    previous_pressure = rows["previous_pressure_pa"].to_numpy(float)
    delta_t = rows["delta_t_s"].to_numpy(float)
    previous_delta_t = pd.Series(delta_t).shift(1).fillna(pd.Series(delta_t)).to_numpy()
    log_ratio = np.log(pressure / previous_pressure)
    pressure_difference = (pressure - previous_pressure) / 10.0
    pressure_rate = normalizer.normalize(
        "pressure_derivative_pa_s",
        rows["pressure_derivative_pa_s"].to_numpy(float),
    )
    normalized_delta_t = normalizer.normalize("delta_t_s", delta_t)
    normalized_previous_delta_t = normalizer.normalize(
        "delta_t_s", previous_delta_t
    )
    relative_pressure = normalizer.normalize(
        "relative_log_pressure",
        rows["relative_log_pressure"].to_numpy(float),
    )
    rolling = pd.Series(relative_pressure).rolling(
        rolling_window, min_periods=1
    )
    rolling_mean = rolling.mean().to_numpy(float)
    rolling_std = rolling.std(ddof=0).fillna(0.0).to_numpy(float)
    rolling_range = (
        rolling.max().to_numpy(float) - rolling.min().to_numpy(float)
    )
    features = np.column_stack(
        [
            log_ratio,
            pressure_difference,
            pressure_rate,
            rows["physical_delta_height_m"].to_numpy(float),
            normalized_delta_t,
            normalized_previous_delta_t,
            rows["sequence_elapsed_time_s"].to_numpy(float) / 600.0,
            rolling_mean,
            rolling_std,
            rolling_range,
            rows["pressure_anomaly_flag"].to_numpy(float),
            rows["pressure_valid"].to_numpy(float),
            rows["has_complete_imu_interval"].to_numpy(float),
        ]
    ).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("non-finite causal event feature")
    return features


def _stable_offset(seed: int, key: str, modulus: int) -> int:
    if modulus <= 1:
        return 0
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return 1 + int.from_bytes(digest[:8], "little") % (modulus - 1)


def _retarget_imu_content(
    source_values: np.ndarray,
    source_mask: np.ndarray,
    target_mask: np.ndarray,
) -> np.ndarray:
    """Place source IMU content under an unchanged target interval mask."""

    result = np.zeros(target_mask.shape, dtype=np.float32)
    for channel in range(target_mask.shape[1]):
        source = source_values[source_mask[:, channel], channel].astype(float)
        target_indexes = np.flatnonzero(target_mask[:, channel])
        if not len(source) or not len(target_indexes):
            continue
        if len(source) == 1:
            resampled = np.repeat(source, len(target_indexes))
        else:
            resampled = np.interp(
                np.linspace(0.0, 1.0, len(target_indexes)),
                np.linspace(0.0, 1.0, len(source)),
                source,
            )
        result[target_indexes, channel] = resampled.astype(np.float32)
    return result


class ADVIOSequenceDataset(Dataset):
    """One complete ADVIO pressure-event sequence per training item."""

    def __init__(
        self,
        events: pd.DataFrame,
        event_horizons: pd.DataFrame,
        time_horizons: pd.DataFrame,
        processed_root: str | Path,
        *,
        allowed_sequence_ids: list[str] | tuple[str, ...],
        normalizer: NormalizerState,
        cache_size: int = 2,
        imu_mode: str = "real",
        imu_transform_seed: int = 0,
        feature_ablation: tuple[str, ...] = (),
        barometer_only: bool = False,
        cache_items: bool = False,
    ) -> None:
        allowed = set(map(str, allowed_sequence_ids))
        frame = events.loc[
            (events["dataset_id"] == "ADVIO")
            & events["event_training_valid"].fillna(False)
            & events["target_available"].fillna(False)
            & events["sequence_id"].astype(str).isin(allowed)
        ].copy()
        observed = set(frame["sequence_id"].astype(str).unique())
        if observed != allowed:
            raise ValueError(
                f"missing allowed ADVIO sequences: {sorted(allowed - observed)}"
            )
        self.sequence_ids = sorted(allowed)
        self.events = {
            sequence: group.sort_values("baro_event_index").reset_index(drop=True)
            for sequence, group in frame.groupby("sequence_id")
        }
        for sequence, rows in self.events.items():
            indexes = rows["baro_event_index"].to_numpy(int)
            if not np.array_equal(indexes, np.arange(1, len(indexes) + 1)):
                raise ValueError(f"non-contiguous valid event series: {sequence}")
        self.event_horizons = {
            sequence: group.loc[group["valid"]].copy()
            for sequence, group in event_horizons.loc[
                event_horizons["sequence_id"].astype(str).isin(allowed)
            ].groupby("sequence_id")
        }
        self.time_horizons = {
            sequence: group.loc[group["valid"]].copy()
            for sequence, group in time_horizons.loc[
                time_horizons["sequence_id"].astype(str).isin(allowed)
            ].groupby("sequence_id")
        }
        self.normalizer = normalizer
        self.store = LazySequenceStore(processed_root, cache_size=cache_size)
        if imu_mode not in PHASE6_IMU_MODES:
            raise ValueError(f"unsupported IMU mode: {imu_mode}")
        unknown_features = set(feature_ablation) - set(PHASE6_EVENT_FEATURE_NAMES)
        if unknown_features:
            raise ValueError(f"unknown feature ablation: {sorted(unknown_features)}")
        if imu_mode == "shuffle_across_sequences" and len(self.sequence_ids) < 2:
            raise ValueError("cross-sequence IMU shuffle requires two sequences")
        self.imu_mode = imu_mode
        self.imu_transform_seed = int(imu_transform_seed)
        self.feature_ablation = tuple(feature_ablation)
        self.barometer_only = bool(barometer_only)
        self.cache_items = bool(cache_items or barometer_only)
        self._item_cache: dict[str, dict[str, Any]] = {}

    def _real_intervals(
        self, sequence: str
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return _load_event_intervals(
            self.store, self.events[sequence], self.normalizer
        )

    def _transform_intervals(
        self,
        sequence: str,
        values: list[np.ndarray],
        masks: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
        if self.imu_mode == "real":
            return values, masks, [sequence] * len(values)
        if self.imu_mode == "zero":
            return (
                [np.zeros_like(item, dtype=np.float32) for item in values],
                masks,
                [sequence] * len(values),
            )
        if self.imu_mode == "shuffle_within_sequence":
            offset = _stable_offset(
                self.imu_transform_seed, f"within:{sequence}", len(values)
            )
            source_values, source_masks = values, masks
            source_sequence = sequence
        else:
            sequence_position = self.sequence_ids.index(sequence)
            offset_sequence = _stable_offset(
                self.imu_transform_seed,
                "across_sequences",
                len(self.sequence_ids),
            )
            source_sequence = self.sequence_ids[
                (sequence_position + offset_sequence) % len(self.sequence_ids)
            ]
            source_values, source_masks = self._real_intervals(source_sequence)
            offset = _stable_offset(
                self.imu_transform_seed,
                f"across_events:{sequence}:{source_sequence}",
                len(source_values),
            )
        transformed = []
        for position, target_mask in enumerate(masks):
            source_position = (position + offset) % len(source_values)
            transformed.append(
                _retarget_imu_content(
                    source_values[source_position],
                    source_masks[source_position],
                    target_mask,
                )
            )
        return transformed, masks, [source_sequence] * len(values)

    def __len__(self) -> int:
        return len(self.sequence_ids)

    @staticmethod
    def _horizon_records(
        rows: pd.DataFrame, group_column: str
    ) -> list[dict[str, float | int]]:
        records = []
        for row in rows.itertuples(index=False):
            records.append(
                {
                    "start_position": int(row.start_event_index),
                    "end_position": int(row.end_event_index),
                    "group": float(getattr(row, group_column)),
                    "target_residual": float(row.residual_sum_target_m),
                    "actual_delta_t_s": float(
                        getattr(
                            row,
                            "actual_delta_t_s",
                            getattr(row, "actual_duration_s", np.nan),
                        )
                    ),
                }
            )
        return records

    def __getitem__(self, index: int) -> dict[str, Any]:
        sequence = self.sequence_ids[index]
        if self.cache_items and sequence in self._item_cache:
            return self._item_cache[sequence]
        rows = self.events[sequence]
        if self.barometer_only:
            # Barometer-only models must not pay the I/O/memory cost of loading
            # IMU that cannot reach their computation graph.  A one-row,
            # all-invalid placeholder preserves the existing collate contract;
            # it is missing data, never a zero-valued measurement.
            imu_values = [np.zeros((1, 6), np.float32) for _ in range(len(rows))]
            imu_masks = [np.zeros((1, 6), bool) for _ in range(len(rows))]
            imu_source_sequences = [sequence] * len(rows)
        else:
            imu_values, imu_masks = _load_event_intervals(
                self.store, rows, self.normalizer
            )
            imu_values, imu_masks, imu_source_sequences = self._transform_intervals(
                sequence, imu_values, imu_masks
            )
        event_features = build_causal_event_features(rows, self.normalizer)
        for feature in self.feature_ablation:
            event_features[:, PHASE6_EVENT_FEATURE_NAMES.index(feature)] = 0.0
        item = {
            "sequence_id": sequence,
            "imu_intervals": imu_values,
            "imu_interval_masks": imu_masks,
            "imu_mode": self.imu_mode,
            "imu_source_sequences": imu_source_sequences,
            "feature_ablation": self.feature_ablation,
            "event_features": event_features,
            "physical_delta_height": rows[
                "physical_delta_height_m"
            ].to_numpy(np.float32),
            "reference_delta_height": rows[
                "reference_delta_height_m"
            ].to_numpy(np.float32),
            "target_residual": rows["residual_target_m"].to_numpy(np.float32),
            "delta_t_s": rows["delta_t_s"].to_numpy(np.float32),
            "timestamp_s": rows["timestamp_s"].to_numpy(np.float64),
            "event_index": rows["baro_event_index"].to_numpy(np.int64),
            "pressure_anomaly_flag": rows[
                "pressure_anomaly_flag"
            ].to_numpy(bool),
            "quality_flags": rows["source_quality_flags"].astype(str).tolist(),
            "event_horizons": self._horizon_records(
                self.event_horizons[sequence], "event_count"
            ),
            "time_horizons": self._horizon_records(
                self.time_horizons[sequence], "requested_duration_s"
            ),
        }
        if self.cache_items:
            self._item_cache[sequence] = item
        return item


def collate_advio_sequences(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad complete sequences and their native variable-length IMU intervals."""

    if not items:
        raise ValueError("cannot collate an empty sequence batch")
    batch = len(items)
    max_events = max(len(item["event_features"]) for item in items)
    max_imu = max(
        len(interval)
        for item in items
        for interval in item["imu_intervals"]
    )
    imu_values = np.zeros((batch, max_events, max_imu, 6), np.float32)
    imu_mask = np.zeros_like(imu_values, dtype=bool)
    event_features = np.zeros(
        (batch, max_events, len(PHASE6_EVENT_FEATURE_NAMES)), np.float32
    )
    event_mask = np.zeros((batch, max_events), bool)
    one_dimensional = {
        "physical_delta_height": np.zeros((batch, max_events), np.float32),
        "reference_delta_height": np.zeros((batch, max_events), np.float32),
        "target_residual": np.zeros((batch, max_events), np.float32),
        "delta_t_s": np.zeros((batch, max_events), np.float32),
        "timestamp_s": np.zeros((batch, max_events), np.float64),
        "event_index": np.full((batch, max_events), -1, np.int64),
        "pressure_anomaly_flag": np.zeros((batch, max_events), bool),
    }
    for batch_index, item in enumerate(items):
        event_count = len(item["event_features"])
        event_features[batch_index, :event_count] = item["event_features"]
        event_mask[batch_index, :event_count] = True
        for key, array in one_dimensional.items():
            array[batch_index, :event_count] = item[key]
        for event_index, (values, mask) in enumerate(
            zip(
                item["imu_intervals"],
                item["imu_interval_masks"],
                strict=True,
            )
        ):
            length = len(values)
            imu_values[batch_index, event_index, :length] = values
            imu_mask[batch_index, event_index, :length] = mask
    return {
        "imu_values": torch.from_numpy(imu_values),
        "imu_mask": torch.from_numpy(imu_mask),
        "event_features": torch.from_numpy(event_features),
        "event_mask": torch.from_numpy(event_mask),
        **{key: torch.from_numpy(value) for key, value in one_dimensional.items()},
        "sequence_id": [item["sequence_id"] for item in items],
        "imu_mode": [item["imu_mode"] for item in items],
        "imu_source_sequences": [item["imu_source_sequences"] for item in items],
        "feature_ablation": [item["feature_ablation"] for item in items],
        "quality_flags": [item["quality_flags"] for item in items],
        "event_horizons": [item["event_horizons"] for item in items],
        "time_horizons": [item["time_horizons"] for item in items],
    }

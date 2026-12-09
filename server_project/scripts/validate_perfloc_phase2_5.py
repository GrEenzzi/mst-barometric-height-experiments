#!/usr/bin/env python3
"""Validate PerfLoc sparse intervals and local timebase semantics."""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from barofusion.datasets.perfloc import (
    PerfLocFormatError,
    PerfLocRunPaths,
    discover_runs,
    iter_delimited_messages,
    join_dots_to_scenario,
    pressure_event_hpa,
    pressure_quality_flag,
    read_dots,
    read_scenario_description,
)
from barofusion.datasets.perfloc_intervals import (
    REQUIRED_INTERVAL_FIELDS,
    build_anchor_pair_report,
    summarize_interval_report,
)
from barofusion.datasets.perfloc_proto import sensor_data_pb2
from barofusion.utils.config import load_yaml_config, save_config_snapshot
from barofusion.utils.logging import configure_logging

FOCUS_SCENARIOS = ("AS4", "AS5")
PRESSURE_QUALITY_RULE = (
    "ok iff finite and 300.0 <= raw_hpa <= 1100.0; raw value is preserved"
)


@dataclass
class TimelineAudit:
    run: PerfLocRunPaths
    anchors: pd.DataFrame
    pressure_plot_ms: np.ndarray
    pressure_anomaly_rows: list[dict[str, Any]]
    interval_report: pd.DataFrame
    anchor_report: pd.DataFrame
    timebase_row: dict[str, Any]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths-config",
        type=Path,
        default=Path("configs/paths.yaml"),
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--log-level", default="INFO")
    return parser


def _configured_path(
    explicit: Path | None, config: dict[str, Any], key: str
) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve(strict=False)
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing path setting: {key}")
    return Path(value).expanduser().resolve(strict=False)


def _git_state(repository: Path) -> dict[str, Any]:
    def run(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def _rollback_count(values: np.ndarray) -> int:
    return int(np.count_nonzero(np.diff(values) < 0))


def _duplicate_count(values: np.ndarray) -> int:
    return int(np.count_nonzero(np.diff(values) == 0))


def _stream_range_complete(
    values: np.ndarray, start_ms: int, end_ms: int
) -> bool:
    return bool(values.size and values.min() <= start_ms and values.max() >= end_ms)


def _median_positive_dt_ms(values: np.ndarray) -> float:
    differences = np.diff(values.astype(np.float64))
    positive = differences[differences > 0]
    return float(np.median(positive)) if positive.size else math.inf


def _read_timeline(run: PerfLocRunPaths) -> tuple[
    dict[str, int],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    list[dict[str, Any]],
]:
    application_by_type: dict[int, list[int]] = defaultdict(list)
    sensor_by_type: dict[int, list[int]] = defaultdict(list)
    anomalies: list[dict[str, Any]] = []
    first_application_ms: int | None = None
    first_sensor_ns: int | None = None
    previous_application_ms: int | None = None
    application_min_ms = 2**63 - 1
    application_max_ms = -(2**63)
    sensor_min_ns = 2**63 - 1
    sensor_max_ns = -(2**63)
    application_duplicate_count = 0
    application_rollback_count = 0
    message_count = 0
    for message_index, message in enumerate(
        iter_delimited_messages(run.sensors, sensor_data_pb2.SensorReading)
    ):
        if not message.HasField("sensor_event"):
            raise PerfLocFormatError(
                f"Sensor message lacks sensor_event: {run.sensors}"
            )
        event = message.sensor_event
        if not (
            message.HasField("timestamp")
            and event.HasField("timestamp")
            and event.HasField("sensor_type")
        ):
            raise PerfLocFormatError(
                f"Sensor message lacks required clocks: {run.sensors}"
            )
        app_timestamp = int(message.timestamp)
        sensor_timestamp = int(event.timestamp)
        sensor_type = int(event.sensor_type)
        if first_application_ms is None:
            first_application_ms = app_timestamp
            first_sensor_ns = sensor_timestamp
        if previous_application_ms is not None:
            if app_timestamp == previous_application_ms:
                application_duplicate_count += 1
            elif app_timestamp < previous_application_ms:
                application_rollback_count += 1
        previous_application_ms = app_timestamp
        application_min_ms = min(application_min_ms, app_timestamp)
        application_max_ms = max(application_max_ms, app_timestamp)
        sensor_min_ns = min(sensor_min_ns, sensor_timestamp)
        sensor_max_ns = max(sensor_max_ns, sensor_timestamp)
        message_count += 1
        if sensor_type in (1, 4, 6):
            application_by_type[sensor_type].append(app_timestamp)
            sensor_by_type[sensor_type].append(sensor_timestamp)
        if sensor_type == 6:
            raw_hpa = pressure_event_hpa(
                tuple(float(value) for value in event.values.value)
            )
            flag = pressure_quality_flag(raw_hpa)
            if flag != "ok":
                anomalies.append(
                    {
                        "dataset_id": run.dataset_id,
                        "building_id": run.building_id,
                        "scenario_id": run.scenario_id,
                        "collection_run_id": run.collection_run_id,
                        "device_id": run.device_id,
                        "sensor_file_id": run.sensor_file_id,
                        "message_index": message_index,
                        "sequence_nr": int(message.sequence_nr),
                        "application_timestamp_raw_ms": app_timestamp,
                        "sensor_timestamp_raw_ns": sensor_timestamp,
                        "pressure_raw_hpa": raw_hpa,
                        "pressure_quality_flag": flag,
                        "quality_rule": PRESSURE_QUALITY_RULE,
                        "phase_2_5_action": "preserve_raw_no_repair",
                    }
                )
    if (
        not message_count
        or first_application_ms is None
        or first_sensor_ns is None
    ):
        raise PerfLocFormatError(f"No sensor messages: {run.sensors}")
    for required_type in (1, 4):
        if required_type not in application_by_type:
            raise PerfLocFormatError(
                f"Required IMU type {required_type} is absent: {run.sensors}"
            )
    return (
        {
            "message_count": message_count,
            "first_application_ms": first_application_ms,
            "first_sensor_ns": first_sensor_ns,
            "application_min_ms": application_min_ms,
            "application_max_ms": application_max_ms,
            "sensor_min_ns": sensor_min_ns,
            "sensor_max_ns": sensor_max_ns,
            "application_duplicate_count": application_duplicate_count,
            "application_rollback_count": application_rollback_count,
        },
        {
            sensor_type: np.asarray(values, dtype=np.int64)
            for sensor_type, values in application_by_type.items()
        },
        {
            sensor_type: np.asarray(values, dtype=np.int64)
            for sensor_type, values in sensor_by_type.items()
        },
        anomalies,
    )


def _timebase_row(
    run: PerfLocRunPaths,
    anchors: pd.DataFrame,
    stream_stats: dict[str, int],
    application_by_type: dict[int, np.ndarray],
    sensor_by_type: dict[int, np.ndarray],
) -> dict[str, Any]:
    dots_ms = anchors["application_timestamp_ms"].to_numpy(dtype=np.int64)
    app_origin_ms = int(stream_stats["first_application_ms"])
    sensor_origin_ns = int(stream_stats["first_sensor_ns"])
    residual_parts = [
        (
            application_by_type[sensor_type].astype(np.float64)
            - app_origin_ms
        )
        - (
            sensor_by_type[sensor_type].astype(np.float64)
            - sensor_origin_ns
        )
        * 1e-6
        for sensor_type in sorted(application_by_type)
    ]
    clock_residual_ms = np.concatenate(residual_parts)
    app_start = int(stream_stats["application_min_ms"])
    app_end = int(stream_stats["application_max_ms"])
    dot_start = int(dots_ms.min())
    dot_end = int(dots_ms.max())
    before_start_ms = max(0, app_start - dot_start)
    after_end_ms = max(0, dot_end - app_end)
    inside = (dots_ms >= app_start) & (dots_ms <= app_end)
    required_sensor_rollbacks = sum(
        _rollback_count(sensor_by_type[sensor_type])
        for sensor_type in (1, 4)
    )
    app_epoch_compatible = bool(
        app_start >= 1_000_000_000_000
        and dot_start >= 1_000_000_000_000
    )
    residual_range_ms = float(np.ptp(clock_residual_ms))
    pressure = application_by_type.get(6, np.asarray([], dtype=np.int64))
    accelerometer = application_by_type[1]
    gyroscope = application_by_type[4]
    imu_boundary_tolerance_ms = 2.0 * max(
        _median_positive_dt_ms(accelerometer),
        _median_positive_dt_ms(gyroscope),
    )
    accelerometer_start_lag_ms = max(0, int(accelerometer.min()) - dot_start)
    accelerometer_end_lag_ms = max(0, dot_end - int(accelerometer.max()))
    gyroscope_start_lag_ms = max(0, int(gyroscope.min()) - dot_start)
    gyroscope_end_lag_ms = max(0, dot_end - int(gyroscope.max()))
    imu_boundary_compatible = bool(
        accelerometer_start_lag_ms <= imu_boundary_tolerance_ms
        and accelerometer_end_lag_ms <= imu_boundary_tolerance_ms
        and gyroscope_start_lag_ms <= imu_boundary_tolerance_ms
        and gyroscope_end_lag_ms <= imu_boundary_tolerance_ms
    )
    compatible = bool(
        app_epoch_compatible
        and stream_stats["application_rollback_count"] == 0
        and _rollback_count(dots_ms) == 0
        and required_sensor_rollbacks == 0
        and np.any(inside)
        and before_start_ms <= imu_boundary_tolerance_ms
        and after_end_ms <= imu_boundary_tolerance_ms
        and imu_boundary_compatible
        and residual_range_ms <= 2_000.0
    )
    reason = (
        "verified: dot/application share epoch-ms; sensor-event boot-ns is "
        "paired in every SensorReading; local residual range <=2 s; dot/IMU "
        "boundary lag is within two median IMU sample intervals; no required-"
        "stream rollback"
        if compatible
        else "incompatible local clocks or coverage"
    )
    return {
        "dataset_id": run.dataset_id,
        "building_id": run.building_id,
        "scenario_id": run.scenario_id,
        "collection_run_id": run.collection_run_id,
        "device_id": run.device_id,
        "sensor_file_id": run.sensor_file_id,
        "application_timestamp_unit": "ms",
        "application_timestamp_clock": "unix_epoch",
        "sensor_timestamp_unit": "ns",
        "sensor_timestamp_clock": "elapsed_realtime_since_boot",
        "dot_timestamp_unit": "ms",
        "dot_timestamp_clock": "unix_epoch_application_clock",
        "local_time_origin_application_ms": app_origin_ms,
        "local_time_origin_sensor_ns": sensor_origin_ns,
        "local_time_origin_dot_ms": int(dots_ms[0]),
        "local_sensor_frame_definition": (
            "seconds from first SensorReading application timestamp; device-local"
        ),
        "sensor_application_start_raw_ms": app_start,
        "sensor_application_end_raw_ms": app_end,
        "sensor_event_start_raw_ns": int(stream_stats["sensor_min_ns"]),
        "sensor_event_end_raw_ns": int(stream_stats["sensor_max_ns"]),
        "dot_start_raw_ms": dot_start,
        "dot_end_raw_ms": dot_end,
        "pressure_start_raw_ms": (
            int(pressure.min()) if pressure.size else None
        ),
        "pressure_end_raw_ms": int(pressure.max()) if pressure.size else None,
        "accelerometer_start_raw_ms": int(accelerometer.min()),
        "accelerometer_end_raw_ms": int(accelerometer.max()),
        "gyroscope_start_raw_ms": int(gyroscope.min()),
        "gyroscope_end_raw_ms": int(gyroscope.max()),
        "application_timestamp_duplicate_count": int(
            stream_stats["application_duplicate_count"]
        ),
        "application_timestamp_rollback_count": int(
            stream_stats["application_rollback_count"]
        ),
        "required_sensor_timestamp_duplicate_count": sum(
            _duplicate_count(sensor_by_type[sensor_type])
            for sensor_type in (1, 4)
        ),
        "required_sensor_timestamp_rollback_count": required_sensor_rollbacks,
        "dot_timestamp_duplicate_count": _duplicate_count(dots_ms),
        "dot_timestamp_rollback_count": _rollback_count(dots_ms),
        "dot_count": len(dots_ms),
        "dot_inside_sensor_application_range_count": int(np.count_nonzero(inside)),
        "dot_inside_sensor_application_range_rate": float(np.mean(inside)),
        "dot_before_sensor_start_boundary_ms": before_start_ms,
        "dot_after_sensor_end_boundary_ms": after_end_ms,
        "imu_boundary_tolerance_ms": imu_boundary_tolerance_ms,
        "accelerometer_dot_start_lag_ms": accelerometer_start_lag_ms,
        "accelerometer_dot_end_lag_ms": accelerometer_end_lag_ms,
        "gyroscope_dot_start_lag_ms": gyroscope_start_lag_ms,
        "gyroscope_dot_end_lag_ms": gyroscope_end_lag_ms,
        "application_sensor_local_residual_median_ms": float(
            np.median(clock_residual_ms)
        ),
        "application_sensor_local_residual_min_ms": float(
            np.min(clock_residual_ms)
        ),
        "application_sensor_local_residual_max_ms": float(
            np.max(clock_residual_ms)
        ),
        "application_sensor_local_residual_range_ms": residual_range_ms,
        "accelerometer_covers_dot_range": _stream_range_complete(
            accelerometer, dot_start, dot_end
        ),
        "gyroscope_covers_dot_range": _stream_range_complete(
            gyroscope, dot_start, dot_end
        ),
        "imu_covers_dot_range_with_boundary_tolerance": (
            imu_boundary_compatible
        ),
        "has_barometer": bool(pressure.size),
        "internal_timebase_compatible": compatible,
        "compatibility_evidence": reason,
        "cross_device_forced_alignment_applied": False,
        "collection_run_id_usage": "grouping_and_paired_device_analysis_only",
    }


def _anchor_report(
    run: PerfLocRunPaths,
    anchors: pd.DataFrame,
    intervals: pd.DataFrame,
    timebase: dict[str, Any],
) -> pd.DataFrame:
    origin_ms = int(timebase["local_time_origin_application_ms"])
    report = anchors.copy()
    report.insert(0, "dataset_id", run.dataset_id)
    report.insert(1, "building_id", run.building_id)
    report.insert(2, "scenario_id", run.scenario_id)
    report.insert(3, "collection_run_id", run.collection_run_id)
    report.insert(4, "device_id", run.device_id)
    report.insert(5, "sensor_file_id", run.sensor_file_id)
    report["anchor_id"] = report["dot_index"].map(
        lambda value: f"{run.sensor_file_id}:dot-{int(value)}"
    )
    report["timestamp_raw"] = report["application_timestamp_ms"].astype(int)
    report["timestamp_sensor_frame"] = (
        report["timestamp_raw"] - origin_ms
    ) * 1e-3
    adjacent = intervals.loc[intervals["is_adjacent"]].copy()
    merge_columns = [
        column
        for column in adjacent.columns
        if column not in report.columns
        and column
        not in {
            "dataset_id",
            "building_id",
            "scenario_id",
            "collection_run_id",
            "device_id",
            "sensor_file_id",
            "start_anchor_id",
        }
    ]
    report = report.merge(
        adjacent[["start_anchor_id", *merge_columns]],
        left_on="anchor_id",
        right_on="start_anchor_id",
        how="left",
        validate="one_to_one",
    )
    report["start_anchor_id"] = report["start_anchor_id"].fillna(
        report["anchor_id"]
    )
    report["start_timestamp_raw"] = report["start_timestamp_raw"].fillna(
        report["timestamp_raw"]
    )
    report["start_timestamp_sensor_frame"] = report[
        "start_timestamp_sensor_frame"
    ].fillna(report["timestamp_sensor_frame"])
    report["start_elevation_m"] = report["start_elevation_m"].fillna(
        report["elevation_m"]
    )
    report["is_adjacent"] = report["is_adjacent"].fillna(False).astype(bool)
    report["is_non_overlapping_eval_interval"] = report[
        "is_non_overlapping_eval_interval"
    ].fillna(False).astype(bool)
    report["validity_reason"] = report["validity_reason"].fillna(
        "no_adjacent_end_anchor"
    )
    for column in (
        "has_complete_pressure_coverage",
        "has_complete_imu_coverage",
        "all_valid_anchor_pairs",
        "core_fusion_eligible",
        "contains_pressure_anomaly",
    ):
        report[column] = report[column].fillna(False).astype(bool)
    for column in (
        "pressure_sample_count",
        "accelerometer_sample_count",
        "gyroscope_sample_count",
        "imu_sample_count",
        "pressure_anomaly_count",
    ):
        report[column] = report[column].fillna(0).astype(int)

    # Keep the Phase 2 per-anchor CSV column names as explicit aliases.  Their
    # semantics are now the stricter, stream-specific Phase 2.5 definitions;
    # the last anchor has no following interval and is therefore false/NaN.
    report["interval_delta_t_s"] = report["delta_t_s"]
    report["interval_delta_elevation_m"] = report["delta_height_m"]
    report["complete_anchor_interval"] = (
        report["delta_t_s"].fillna(0.0).gt(0.0)
        & report["start_elevation_m"].notna()
        & report["end_elevation_m"].notna()
        & report["has_complete_imu_coverage"]
    )
    report["nonzero_height_interval"] = report[
        "delta_height_m"
    ].fillna(0.0).abs().gt(1e-9)
    report["valid_sparse_height_supervision_interval"] = report[
        "all_valid_anchor_pairs"
    ]
    missing = sorted(set(REQUIRED_INTERVAL_FIELDS) - set(report.columns))
    if missing:
        raise AssertionError(f"Updated anchor report missing fields: {missing}")
    return report


def _audit_run(run: PerfLocRunPaths) -> TimelineAudit:
    (
        stream_stats,
        application_by_type,
        sensor_by_type,
        anomalies,
    ) = _read_timeline(run)
    anchors = join_dots_to_scenario(
        read_dots(run.dots),
        read_scenario_description(run.scenario_description),
    )
    timebase = _timebase_row(
        run,
        anchors,
        stream_stats,
        application_by_type,
        sensor_by_type,
    )
    if not timebase["internal_timebase_compatible"]:
        raise PerfLocFormatError(
            f"Device-internal timebase is incompatible: {run.sensor_file_id}"
        )
    identifiers = {
        "dataset_id": run.dataset_id,
        "building_id": run.building_id,
        "scenario_id": run.scenario_id,
        "collection_run_id": run.collection_run_id,
        "device_id": run.device_id,
        "sensor_file_id": run.sensor_file_id,
    }
    anomaly_timestamps = [
        int(row["application_timestamp_raw_ms"]) for row in anomalies
    ]
    interval_report = build_anchor_pair_report(
        anchors,
        identifiers,
        application_origin_ms=int(
            timebase["local_time_origin_application_ms"]
        ),
        accelerometer_timestamps_ms=application_by_type[1],
        gyroscope_timestamps_ms=application_by_type[4],
        pressure_timestamps_ms=application_by_type.get(6, ()),
        pressure_anomaly_timestamps_ms=anomaly_timestamps,
    )
    timebase.update(
        {
            "adjacent_anchor_candidate_count": int(
                interval_report["is_adjacent"].sum()
            ),
            "adjacent_anchor_interval_count": int(
                (
                    interval_report["is_adjacent"]
                    & interval_report["all_valid_anchor_pairs"]
                ).sum()
            ),
            "non_overlapping_anchor_interval_count": int(
                interval_report["is_non_overlapping_eval_interval"].sum()
            ),
            "all_valid_anchor_pair_count": int(
                interval_report["all_valid_anchor_pairs"].sum()
            ),
        }
    )
    anchor_report = _anchor_report(run, anchors, interval_report, timebase)
    pressure = application_by_type.get(6, np.asarray([], dtype=np.int64))
    pressure_stride = max(1, len(pressure) // 3000)
    return TimelineAudit(
        run=run,
        anchors=anchors,
        pressure_plot_ms=pressure[::pressure_stride].copy(),
        pressure_anomaly_rows=anomalies,
        interval_report=interval_report,
        anchor_report=anchor_report,
        timebase_row=timebase,
    )


def _apply_collection_timebase_evidence(audits: list[TimelineAudit]) -> None:
    groups: dict[str, list[TimelineAudit]] = defaultdict(list)
    for audit in audits:
        groups[audit.run.collection_run_id].append(audit)
    for members in groups.values():
        common_dot_indices = set(members[0].anchors["dot_index"].astype(int))
        for member in members[1:]:
            common_dot_indices &= set(member.anchors["dot_index"].astype(int))
        skews: list[float] = []
        for dot_index in sorted(common_dot_indices):
            values = [
                int(
                    member.anchors.loc[
                        member.anchors["dot_index"] == dot_index,
                        "application_timestamp_ms",
                    ].iloc[0]
                )
                for member in members
            ]
            skews.append(float(max(values) - min(values)))
        paired = len(members) > 1
        for member in members:
            member.timebase_row.update(
                {
                    "collection_device_count": len(members),
                    "paired_device_member": paired,
                    "cross_device_common_dot_count": len(common_dot_indices),
                    "cross_device_raw_dot_skew_min_ms": (
                        float(np.min(skews)) if paired else None
                    ),
                    "cross_device_raw_dot_skew_median_ms": (
                        float(np.median(skews)) if paired else None
                    ),
                    "cross_device_raw_dot_skew_max_ms": (
                        float(np.max(skews)) if paired else None
                    ),
                    "cross_device_raw_dot_skew_range_ms": (
                        float(np.ptp(skews)) if paired else None
                    ),
                    "different_device_raw_clocks_synchronized": (
                        bool(max(skews) <= 1_000.0) if paired else None
                    ),
                }
            )


def _plot_collection(
    members: list[TimelineAudit], destination: Path
) -> None:
    figure, axes = plt.subplots(
        len(members),
        1,
        figsize=(14, max(3.6, 3.4 * len(members))),
        sharex=False,
        squeeze=False,
    )
    for axis, audit in zip(axes[:, 0], members, strict=True):
        origin_ms = int(
            audit.timebase_row["local_time_origin_application_ms"]
        )
        app_start = (
            int(audit.timebase_row["sensor_application_start_raw_ms"])
            - origin_ms
        ) * 1e-3
        app_end = (
            int(audit.timebase_row["sensor_application_end_raw_ms"])
            - origin_ms
        ) * 1e-3
        acc_start = (
            int(audit.timebase_row["accelerometer_start_raw_ms"])
            - origin_ms
        ) * 1e-3
        acc_end = (
            int(audit.timebase_row["accelerometer_end_raw_ms"])
            - origin_ms
        ) * 1e-3
        gyro_start = (
            int(audit.timebase_row["gyroscope_start_raw_ms"])
            - origin_ms
        ) * 1e-3
        gyro_end = (
            int(audit.timebase_row["gyroscope_end_raw_ms"])
            - origin_ms
        ) * 1e-3
        dots = (
            audit.anchors["application_timestamp_ms"].to_numpy(dtype=np.int64)
            - origin_ms
        ) * 1e-3
        axis.hlines(3.0, app_start, app_end, label="all sensors")
        axis.hlines(2.4, acc_start, acc_end, label="accelerometer")
        axis.hlines(1.8, gyro_start, gyro_end, label="gyroscope")
        if audit.pressure_plot_ms.size:
            pressure_local = (audit.pressure_plot_ms - origin_ms) * 1e-3
            axis.hlines(
                1.2,
                pressure_local.min(),
                pressure_local.max(),
                color="tab:green",
                label="pressure range",
            )
            axis.plot(
                pressure_local,
                np.full_like(pressure_local, 1.2),
                ".",
                color="tab:green",
                markersize=1.2,
            )
        else:
            axis.text(
                0.01,
                0.28,
                "pressure absent (no fill/substitution)",
                transform=axis.transAxes,
                color="tab:red",
            )
        axis.scatter(dots, np.full_like(dots, 0.5), s=5, label="dots")
        axis.set_yticks([0.5, 1.2, 1.8, 2.4, 3.0])
        axis.set_yticklabels(["dot", "pressure", "gyro", "acc", "sensors"])
        axis.grid(alpha=0.25)
        elevation_axis = axis.twinx()
        elevation_axis.plot(
            dots,
            audit.anchors["elevation_m"],
            "o-",
            color="tab:orange",
            linewidth=0.8,
            markersize=2,
            label="anchor elevation",
        )
        elevation_axis.set_ylabel("elevation [m]")
        axis.set_title(
            f"{audit.run.device_id} | app origin={origin_ms} ms | "
            f"sensor origin={audit.timebase_row['local_time_origin_sensor_ns']} ns"
        )
        axis.set_xlabel("device-local time from first SensorReading [s]")
        handles, labels = axis.get_legend_handles_labels()
        handles2, labels2 = elevation_axis.get_legend_handles_labels()
        axis.legend(handles + handles2, labels + labels2, loc="upper right")
    figure.suptitle(
        f"{members[0].run.collection_run_id}: device-local timebase audit"
    )
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _write_metadata(audit: TimelineAudit, destination: Path) -> None:
    metadata = {
        "metadata_schema_version": "phase_2_5_v1",
        "dataset_id": audit.run.dataset_id,
        "building_id": audit.run.building_id,
        "scenario_id": audit.run.scenario_id,
        "collection_run_id": audit.run.collection_run_id,
        "device_id": audit.run.device_id,
        "sensor_file_id": audit.run.sensor_file_id,
        "split_policy": {
            "split_group_id": audit.run.collection_run_id,
            "inherit_complete_collection_run": True,
            "random_interval_split_allowed": False,
        },
        "timebase": audit.timebase_row,
        "supervision": {
            "adjacent_anchor_candidate_count": int(
                audit.timebase_row["adjacent_anchor_candidate_count"]
            ),
            "adjacent_anchor_interval_count": int(
                audit.timebase_row["adjacent_anchor_interval_count"]
            ),
            "non_overlapping_anchor_interval_count": int(
                audit.timebase_row[
                    "non_overlapping_anchor_interval_count"
                ]
            ),
            "all_valid_anchor_pair_count": int(
                audit.timebase_row["all_valid_anchor_pair_count"]
            ),
            "all_pairs_are_independent_test_samples": False,
            "formal_default": "non_overlapping_anchor_intervals",
            "formal_secondary": "adjacent_anchor_intervals",
        },
        "modality_policy": {
            "has_barometer": bool(
                audit.timebase_row["has_barometer"]
            ),
            "core_imu_barometer_training_eligible": bool(
                audit.timebase_row["has_barometer"]
            ),
            "imu_only_or_missing_modality_extension_eligible": True,
            "zero_fill_pressure_allowed": False,
            "pressure_interpolation_allowed": False,
            "other_device_pressure_substitution_allowed": False,
        },
        "pressure_quality": {
            "detection_rule": PRESSURE_QUALITY_RULE,
            "anomaly_count": len(audit.pressure_anomaly_rows),
            "raw_value_preserved": True,
            "repair_or_replacement_applied": False,
            "phase_3_contract": "save raw_pressure_hpa and pressure_quality_flag",
        },
        "phase_3_started": False,
        "model_training_performed": False,
        "parquet_written": False,
        "seed_count": 0,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(_json_ready(metadata), stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(destination)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(level=args.log_level)
    config = load_yaml_config(args.paths_config)
    data_root = _configured_path(args.data_root, config, "perfloc_root")
    output_root = _configured_path(args.output_root, config, "output_root")
    raw = data_root.resolve(strict=True)
    output = output_root.resolve(strict=False)
    if output == raw or raw in output.parents:
        raise ValueError("Output root must not be inside the read-only raw root")

    runs = [
        run
        for run in discover_runs(data_root)
        if run.scenario_id in FOCUS_SCENARIOS
    ]
    audit_root = output_root / "audits"
    plot_root = audit_root / "perfloc_timebase_plots"
    metadata_root = audit_root / "perfloc_phase2_5_metadata"
    audit_root.mkdir(parents=True, exist_ok=True)
    config_snapshot = save_config_snapshot(
        config, audit_root / "perfloc_phase2_5_paths_config_snapshot.yaml"
    )
    output_paths = {
        "anchor_report": audit_root / "perfloc_anchor_report.csv",
        "anchor_interval_report": (
            audit_root / "perfloc_anchor_interval_report.csv"
        ),
        "interval_summary": (
            audit_root / "perfloc_anchor_interval_summary.csv"
        ),
        "timebase_validation": (
            audit_root / "perfloc_timebase_validation.csv"
        ),
        "pressure_anomalies": (
            audit_root / "perfloc_pressure_anomaly_report.csv"
        ),
    }

    compact_columns = [
        "dataset_id",
        "scenario_id",
        "building_id",
        "collection_run_id",
        "device_id",
        "start_dot_index",
        "end_dot_index",
        "delta_t_s",
        "delta_height_m",
        "is_adjacent",
        "is_non_overlapping_eval_interval",
        "all_valid_anchor_pairs",
        "core_fusion_eligible",
    ]
    audits: list[TimelineAudit] = []
    compact_frames: list[pd.DataFrame] = []
    anomaly_rows: list[dict[str, Any]] = []
    first_device = True
    for run in runs:
        audit = _audit_run(run)
        mode = "w" if first_device else "a"
        audit.interval_report.to_csv(
            output_paths["anchor_interval_report"],
            mode=mode,
            header=first_device,
            index=False,
        )
        audit.anchor_report.to_csv(
            output_paths["anchor_report"],
            mode=mode,
            header=first_device,
            index=False,
        )
        compact_frames.append(audit.interval_report[compact_columns].copy())
        anomaly_rows.extend(audit.pressure_anomaly_rows)
        audit.interval_report = pd.DataFrame()
        audit.anchor_report = pd.DataFrame()
        audits.append(audit)
        first_device = False

    _apply_collection_timebase_evidence(audits)
    compact_intervals = pd.concat(compact_frames, ignore_index=True)
    interval_summary = summarize_interval_report(compact_intervals)
    timebase_report = pd.DataFrame(
        [audit.timebase_row for audit in audits]
    ).sort_values(["scenario_id", "collection_run_id", "device_id"])
    anomaly_report = pd.DataFrame(anomaly_rows)
    interval_summary.to_csv(output_paths["interval_summary"], index=False)
    timebase_report.to_csv(output_paths["timebase_validation"], index=False)
    anomaly_report.to_csv(output_paths["pressure_anomalies"], index=False)

    groups: dict[str, list[TimelineAudit]] = defaultdict(list)
    for audit in audits:
        groups[audit.run.collection_run_id].append(audit)
        _write_metadata(
            audit,
            metadata_root
            / f"{audit.run.scenario_id}_{audit.run.sensor_file_id}.json",
        )
    plot_paths: list[str] = []
    for collection_run_id, members in sorted(groups.items()):
        destination = plot_root / f"{collection_run_id}_timebase.png"
        _plot_collection(
            sorted(members, key=lambda item: item.run.device_id),
            destination,
        )
        plot_paths.append(str(destination))

    repository = Path(__file__).resolve().parents[1]
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "2.5",
        "audited_scenarios": list(FOCUS_SCENARIOS),
        "audited_run_device_records": len(audits),
        "collection_run_count": len(groups),
        "interval_candidate_row_count": len(compact_intervals),
        "all_valid_anchor_pair_count": int(
            compact_intervals["all_valid_anchor_pairs"].sum()
        ),
        "adjacent_anchor_interval_count": int(
            (
                compact_intervals["is_adjacent"]
                & compact_intervals["all_valid_anchor_pairs"]
            ).sum()
        ),
        "non_overlapping_anchor_interval_count": int(
            compact_intervals["is_non_overlapping_eval_interval"].sum()
        ),
        "pressure_anomaly_count": len(anomaly_report),
        "internal_timebase_compatible_count": int(
            timebase_report["internal_timebase_compatible"].sum()
        ),
        "seed_count": 0,
        "cross_device_forced_alignment_applied": False,
        "parquet_written": False,
        "model_training_performed": False,
        "config_snapshot": str(config_snapshot),
        "outputs": {key: str(value) for key, value in output_paths.items()},
        "plots": plot_paths,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "git": _git_state(repository),
    }
    manifest_path = audit_root / "perfloc_phase2_5_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(_json_ready(manifest), stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(_json_ready(manifest), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

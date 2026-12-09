#!/usr/bin/env python3
"""Audit NIST PerfLoc Additional Training Data without changing raw files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from barofusion.datasets.perfloc import (
    ANDROID_SENSOR_NAMES,
    ANDROID_SENSOR_UNITS,
    DATASET_ID,
    PRESSURE_HPA_TO_PA,
    PerfLocFormatError,
    PerfLocRunPaths,
    TimestampStats,
    discover_runs,
    iter_delimited_messages,
    join_dots_to_scenario,
    pressure_event_hpa,
    pressure_hpa_to_pa,
    read_dots,
    read_metadata,
    read_scenario_description,
    timestamp_stats,
)
from barofusion.datasets.perfloc_proto import sensor_data_pb2
from barofusion.utils.config import load_yaml_config, save_config_snapshot
from barofusion.utils.logging import configure_logging

SCENARIO_NAMES = {
    "AS1": "walking_backwards",
    "AS2": "sidestepping",
    "AS3": "crawling",
    "AS4": "stairs",
    "AS5": "elevator",
    "AS6": "push_cart",
    "AS7": "phone_attitude_estimation",
}
FOCUS_SCENARIOS = ("AS4", "AS5")
OFFICIAL_SCHEMA_NAMES = (
    "cellular_data.proto",
    "dot_data.proto",
    "gps_data.proto",
    "meta_data.proto",
    "sensor_data.proto",
    "wifi_data.proto",
)


@dataclass
class StreamAccumulator:
    """In-memory timing audit for one Android sensor type in one file."""

    application_ms: list[int] = field(default_factory=list)
    sensor_ns: list[int] = field(default_factory=list)
    empty_value_count: int = 0
    scalar_value_count: int = 0
    nonfinite_value_count: int = 0
    value_min: float = math.inf
    value_max: float = -math.inf
    retained_values: list[tuple[float, ...]] = field(default_factory=list)
    value_width_min: int = sys.maxsize
    value_width_max: int = 0
    pressure_invalid_value_count: int = 0
    pressure_valid_min: float = math.inf
    pressure_valid_max: float = -math.inf

    def add(
        self,
        application_ms: int,
        sensor_ns: int,
        values: tuple[float, ...],
        *,
        raw_value_width: int,
        retain_values: bool,
    ) -> None:
        self.application_ms.append(application_ms)
        self.sensor_ns.append(sensor_ns)
        self.value_width_min = min(self.value_width_min, raw_value_width)
        self.value_width_max = max(self.value_width_max, raw_value_width)
        if not values:
            self.empty_value_count += 1
        for value in values:
            self.scalar_value_count += 1
            if math.isfinite(value):
                self.value_min = min(self.value_min, value)
                self.value_max = max(self.value_max, value)
            else:
                self.nonfinite_value_count += 1
        if retain_values:
            self.retained_values.append(values)

    def add_pressure_quality(self, values: tuple[float, ...]) -> None:
        for value in values:
            if math.isfinite(value) and 300.0 <= value <= 1100.0:
                self.pressure_valid_min = min(self.pressure_valid_min, value)
                self.pressure_valid_max = max(self.pressure_valid_max, value)
            else:
                self.pressure_invalid_value_count += 1


@dataclass
class RunAudit:
    """Outputs retained until cross-device grouping has been audited."""

    run: PerfLocRunPaths
    sequence_row: dict[str, Any]
    stream_rows: list[dict[str, Any]]
    anchor_rows: list[dict[str, Any]]
    anchors: pd.DataFrame
    plot_data: dict[int, StreamAccumulator]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths-config",
        type=Path,
        default=Path("configs/paths.yaml"),
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenarios",
        help="Scenario to audit; repeat as needed (default: AS4 and AS5)",
    )
    parser.add_argument(
        "--package",
        action="append",
        dest="packages",
        help="Restrict to an observed top-level package",
    )
    parser.add_argument("--skip-plots", action="store_true")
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


def _ensure_separate_output(data_root: Path, output_root: Path) -> None:
    raw = data_root.resolve(strict=True)
    output = output_root.resolve(strict=False)
    if output == raw or raw in output.parents:
        raise ValueError("Output root must not be inside the read-only PerfLoc root")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_official_schemas(data_root: Path, repository: Path) -> Path:
    distributed = data_root / "protocol_buffers"
    versioned = (
        repository
        / "src"
        / "barofusion"
        / "datasets"
        / "perfloc_proto"
        / "schema"
    )
    missing_distributed = [
        name
        for name in OFFICIAL_SCHEMA_NAMES
        if not (distributed / name).is_file()
    ]
    missing_versioned = [
        name
        for name in OFFICIAL_SCHEMA_NAMES
        if not (versioned / name).is_file()
    ]
    if missing_distributed or missing_versioned:
        raise PerfLocFormatError(
            "Official PerfLoc schema is incomplete; "
            f"missing_distributed={missing_distributed}, "
            f"missing_versioned={missing_versioned}"
        )
    mismatched = [
        name
        for name in OFFICIAL_SCHEMA_NAMES
        if _sha256(distributed / name) != _sha256(versioned / name)
    ]
    if mismatched:
        raise PerfLocFormatError(
            "Versioned schema does not match the official package: "
            f"{mismatched}"
        )
    return distributed


def _git_state(repository: Path) -> dict[str, Any]:
    def run(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def _protoc_versions() -> dict[str, str]:
    system_executable = shutil.which("protoc")
    system = (
        subprocess.run(
            [system_executable, "--version"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if system_executable
        else "not installed"
    )
    import google.protobuf

    return {
        "system_protoc_not_used_for_checked_in_modules": system,
        "codegen_grpcio_tools": "1.83.0",
        "codegen_libprotoc": "libprotoc 35.1",
        "codegen_protobuf": "7.35.1",
        "runtime_protobuf": google.protobuf.__version__,
    }


def _stats_fields(prefix: str, stats: TimestampStats) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in asdict(stats).items()}


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _sensor_metadata(
    metadata: Any, sensor_type: int
) -> dict[str, Any]:
    matches = [sensor for sensor in metadata.sensor if sensor.type == sensor_type]
    if len(matches) > 1:
        raise PerfLocFormatError(
            f"Metadata declares sensor type {sensor_type} more than once"
        )
    if not matches:
        return {
            "metadata_sensor_present": False,
            "sensor_string_type": "",
            "sensor_model_name": "",
            "sensor_vendor": "",
            "sensor_min_delay_us": None,
            "sensor_max_delay_us": None,
            "sensor_maximum_range": None,
            "sensor_resolution": None,
        }
    sensor = matches[0]
    return {
        "metadata_sensor_present": True,
        "sensor_string_type": sensor.string_type,
        "sensor_model_name": sensor.name,
        "sensor_vendor": sensor.vendor,
        "sensor_min_delay_us": float(sensor.min_delay),
        "sensor_max_delay_us": float(sensor.max_delay),
        "sensor_maximum_range": float(sensor.maximum_range),
        "sensor_resolution": float(sensor.resolution),
    }


def _read_streams(
    run: PerfLocRunPaths,
    metadata: Any,
    *,
    retain_plot_values: bool,
) -> tuple[list[dict[str, Any]], dict[int, StreamAccumulator], dict[str, Any]]:
    accumulators: dict[int, StreamAccumulator] = defaultdict(StreamAccumulator)
    all_application_ms: list[int] = []
    all_sequence_numbers: list[int] = []
    missing_event_count = 0
    for message_index, message in enumerate(
        iter_delimited_messages(run.sensors, sensor_data_pb2.SensorReading)
    ):
        if not message.HasField("sensor_event"):
            missing_event_count += 1
            continue
        event = message.sensor_event
        required = (
            message.HasField("sequence_nr"),
            message.HasField("timestamp"),
            event.HasField("sensor_type"),
            event.HasField("timestamp"),
        )
        if not all(required):
            raise PerfLocFormatError(
                f"Sensor message {message_index} lacks required timing/type fields: "
                f"{run.sensors}"
            )
        sensor_type = int(event.sensor_type)
        application_ms = int(message.timestamp)
        sensor_ns = int(event.timestamp)
        values = tuple(float(value) for value in event.values.value)
        # Android TYPE_PRESSURE defines only values[0] as atmospheric pressure.
        # PerfLoc commonly serializes two additional zero-filled value slots;
        # preserve their presence as width metadata but never treat them as
        # pressure measurements.
        semantic_values = (
            (pressure_event_hpa(values),) if sensor_type == 6 and values else values
        )
        accumulators[sensor_type].add(
            application_ms,
            sensor_ns,
            semantic_values,
            raw_value_width=len(values),
            retain_values=retain_plot_values
            and sensor_type in ANDROID_SENSOR_NAMES,
        )
        if sensor_type == 6:
            accumulators[sensor_type].add_pressure_quality(semantic_values)
        all_application_ms.append(application_ms)
        all_sequence_numbers.append(int(message.sequence_nr))

    if missing_event_count:
        raise PerfLocFormatError(
            f"{missing_event_count} sensor messages lack sensor_event: {run.sensors}"
        )
    if not all_application_ms:
        raise PerfLocFormatError(f"No SensorReading messages found: {run.sensors}")

    id_fields = {
        "dataset_id": run.dataset_id,
        "building_id": run.building_id,
        "scenario_id": run.scenario_id,
        "collection_run_id": run.collection_run_id,
        "device_id": run.device_id,
        "sensor_file_id": run.sensor_file_id,
        "package_id": run.package_id,
    }
    rows: list[dict[str, Any]] = []
    for sensor_type, accumulator in sorted(accumulators.items()):
        application = timestamp_stats(
            accumulator.application_ms, scale_to_seconds=1e-3
        )
        sensor = timestamp_stats(accumulator.sensor_ns, scale_to_seconds=1e-9)
        offsets_ms = np.asarray(accumulator.application_ms, dtype=float) - (
            np.asarray(accumulator.sensor_ns, dtype=float) * 1e-6
        )
        row = {
            **id_fields,
            "sensor_type": sensor_type,
            "sensor_name": ANDROID_SENSOR_NAMES.get(
                sensor_type, f"android_type_{sensor_type}"
            ),
            "raw_unit": ANDROID_SENSOR_UNITS.get(
                sensor_type, "sensor_type_specific"
            ),
            "application_timestamp_raw_unit": "ms",
            "application_timestamp_clock": "unix_epoch",
            "sensor_timestamp_raw_unit": "ns",
            "sensor_timestamp_clock": "elapsed_realtime_since_boot",
            **_sensor_metadata(metadata, sensor_type),
            **_stats_fields("application", application),
            **_stats_fields("sensor", sensor),
            "application_sensor_offset_median_ms": float(np.median(offsets_ms)),
            "application_sensor_offset_range_ms": float(np.ptp(offsets_ms)),
            "empty_value_message_count": accumulator.empty_value_count,
            "values_per_message_min": accumulator.value_width_min,
            "values_per_message_max": accumulator.value_width_max,
            "scalar_value_count": accumulator.scalar_value_count,
            "nonfinite_value_count": accumulator.nonfinite_value_count,
            "missing_value_rate": (
                accumulator.empty_value_count / len(accumulator.application_ms)
            ),
            "raw_value_min": _finite_or_none(accumulator.value_min),
            "raw_value_max": _finite_or_none(accumulator.value_max),
            "pressure_pa_min": (
                _finite_or_none(accumulator.value_min * PRESSURE_HPA_TO_PA)
                if sensor_type == 6
                else None
            ),
            "pressure_pa_max": (
                _finite_or_none(accumulator.value_max * PRESSURE_HPA_TO_PA)
                if sensor_type == 6
                else None
            ),
            "pressure_invalid_value_count": (
                accumulator.pressure_invalid_value_count
                if sensor_type == 6
                else None
            ),
            "pressure_invalid_value_rate": (
                accumulator.pressure_invalid_value_count
                / accumulator.scalar_value_count
                if sensor_type == 6 and accumulator.scalar_value_count
                else None
            ),
            "pressure_valid_raw_min_hpa": (
                _finite_or_none(accumulator.pressure_valid_min)
                if sensor_type == 6 else None
            ),
            "pressure_valid_raw_max_hpa": (
                _finite_or_none(accumulator.pressure_valid_max)
                if sensor_type == 6 else None
            ),
        }
        rows.append(row)

    full_stats = timestamp_stats(all_application_ms, scale_to_seconds=1e-3)
    sequence_differences = np.diff(np.asarray(all_sequence_numbers, dtype=np.int64))
    overall = {
        "sensor_message_count": len(all_application_ms),
        "sensor_application_start_s": full_stats.start,
        "sensor_application_end_s": full_stats.end,
        "duration_s": full_stats.duration,
        "sensor_file_application_duplicate_count": full_stats.duplicate_count,
        "sensor_file_application_rollback_count": full_stats.rollback_count,
        "sequence_nr_duplicate_count": int(
            np.count_nonzero(sequence_differences == 0)
        ),
        "sequence_nr_rollback_count": int(
            np.count_nonzero(sequence_differences < 0)
        ),
        "observed_sensor_type_count": len(accumulators),
        "observed_sensor_types": ";".join(
            str(sensor_type) for sensor_type in sorted(accumulators)
        ),
    }
    return rows, dict(accumulators), overall


def _audit_anchors(
    run: PerfLocRunPaths,
    sensor_start_s: float,
    sensor_end_s: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    dots = read_dots(run.dots)
    scenario = read_scenario_description(run.scenario_description)
    anchors = join_dots_to_scenario(dots, scenario)
    anchor_times_s = anchors["application_timestamp_ms"].to_numpy(dtype=float) * 1e-3
    elevations = anchors["elevation_m"].to_numpy(dtype=float)
    indices = anchors["dot_index"].to_numpy(dtype=int)
    time_differences = np.diff(anchor_times_s)
    elevation_differences = np.diff(elevations)
    index_differences = np.diff(indices)
    in_sensor_range = (anchor_times_s >= sensor_start_s) & (
        anchor_times_s <= sensor_end_s
    )
    if not np.any(in_sensor_range):
        raise PerfLocFormatError(
            f"Dot timestamps do not overlap the sensor application clock: "
            f"{run.dots}"
        )

    id_fields = {
        "dataset_id": run.dataset_id,
        "building_id": run.building_id,
        "scenario_id": run.scenario_id,
        "collection_run_id": run.collection_run_id,
        "device_id": run.device_id,
        "sensor_file_id": run.sensor_file_id,
        "package_id": run.package_id,
    }
    rows: list[dict[str, Any]] = []
    for index, anchor in anchors.iterrows():
        has_next = index + 1 < len(anchors)
        delta_t = float(time_differences[index]) if has_next else None
        delta_h = float(elevation_differences[index]) if has_next else None
        complete = bool(
            has_next
            and delta_t is not None
            and delta_t > 0
            and in_sensor_range[index]
            and in_sensor_range[index + 1]
            and math.isfinite(float(anchor["elevation_m"]))
            and math.isfinite(float(anchors.iloc[index + 1]["elevation_m"]))
        )
        nonzero = bool(
            complete and delta_h is not None and abs(delta_h) > 1e-9
        )
        rows.append(
            {
                **id_fields,
                "dot_message_index": int(anchor["dot_message_index"]),
                "dot_index": int(anchor["dot_index"]),
                "application_timestamp_ms": int(
                    anchor["application_timestamp_ms"]
                ),
                "application_timestamp_clock": "unix_epoch",
                "easting_m": float(anchor["easting_m"]),
                "northing_m": float(anchor["northing_m"]),
                "elevation_m": float(anchor["elevation_m"]),
                "elevation_raw_unit": "m",
                "floor_metadata": None,
                "change_in_direction_code": int(
                    anchor["change_in_direction_code"]
                ),
                "turn_of_body_code": int(anchor["turn_of_body_code"]),
                "scenario_notes": (
                    None
                    if pd.isna(anchor["scenario_notes"])
                    else str(anchor["scenario_notes"])
                ),
                "within_sensor_application_time": bool(in_sensor_range[index]),
                "next_dot_index": (
                    int(anchors.iloc[index + 1]["dot_index"])
                    if has_next
                    else None
                ),
                "next_application_timestamp_ms": (
                    int(anchors.iloc[index + 1]["application_timestamp_ms"])
                    if has_next
                    else None
                ),
                "next_elevation_m": (
                    float(anchors.iloc[index + 1]["elevation_m"])
                    if has_next
                    else None
                ),
                "interval_delta_t_s": delta_t,
                "interval_delta_elevation_m": delta_h,
                "interval_sensor_coverage_complete": bool(
                    has_next
                    and in_sensor_range[index]
                    and in_sensor_range[index + 1]
                ),
                "complete_anchor_interval": complete,
                "nonzero_height_interval": nonzero,
                "valid_sparse_height_supervision_interval": nonzero,
            }
        )

    coordinate_repeat_count = int(
        np.count_nonzero(
            (np.diff(anchors["easting_m"].to_numpy(dtype=float)) == 0)
            & (np.diff(anchors["northing_m"].to_numpy(dtype=float)) == 0)
            & (elevation_differences == 0)
        )
    )
    relation = (
        "all_anchors_within_sensor_range"
        if bool(np.all(in_sensor_range))
        else "partial_anchor_sensor_overlap"
    )
    summary = {
        "anchor_count": len(anchors),
        "anchor_timestamp_duplicate_count": int(
            np.count_nonzero(time_differences == 0)
        ),
        "anchor_timestamp_rollback_count": int(
            np.count_nonzero(time_differences < 0)
        ),
        "dot_index_duplicate_count": int(anchors["dot_index"].duplicated().sum()),
        "dot_index_rollback_count": int(np.count_nonzero(index_differences < 0)),
        "consecutive_repeated_coordinate_count": coordinate_repeat_count,
        "anchor_outside_sensor_time_count": int(np.count_nonzero(~in_sensor_range)),
        "anchor_sensor_coverage_relation": relation,
        "elevation_missing_count": int(anchors["elevation_m"].isna().sum()),
        "elevation_min_m": float(np.nanmin(elevations)),
        "elevation_max_m": float(np.nanmax(elevations)),
        "elevation_range_m": float(np.nanmax(elevations) - np.nanmin(elevations)),
        "net_height_delta_m": float(elevations[-1] - elevations[0]),
        "complete_anchor_interval_count": int(
            sum(row["complete_anchor_interval"] for row in rows)
        ),
        "valid_nonzero_height_interval_count": int(
            sum(row["nonzero_height_interval"] for row in rows)
        ),
        "interval_height_delta_min_m": float(np.nanmin(elevation_differences)),
        "interval_height_delta_max_m": float(np.nanmax(elevation_differences)),
    }
    return anchors, rows, summary


def _audit_run(run: PerfLocRunPaths) -> RunAudit:
    metadata = read_metadata(run.metadata)
    retain_plot = run.package_id == "Google_Pixel"
    stream_rows, accumulators, overall = _read_streams(
        run, metadata, retain_plot_values=retain_plot
    )
    anchors, anchor_rows, anchor_summary = _audit_anchors(
        run,
        float(overall["sensor_application_start_s"]),
        float(overall["sensor_application_end_s"]),
    )
    by_type = {int(row["sensor_type"]): row for row in stream_rows}
    identifiers = {
        "dataset_id": run.dataset_id,
        "building_id": run.building_id,
        "scenario_id": run.scenario_id,
        "scenario_name": SCENARIO_NAMES[run.scenario_id],
        "collection_run_id": run.collection_run_id,
        "device_id": run.device_id,
        "sensor_file_id": run.sensor_file_id,
        "package_id": run.package_id,
        "measurement_id": run.measurement_id,
        "device_manufacturer": run.device_manufacturer,
        "device_model": run.device_model,
        "device_brand": run.device_brand,
    }
    row = {
        **identifiers,
        **overall,
        **anchor_summary,
        "initial_average_pressure_raw_hpa": (
            float(metadata.initial_average_pressure)
            if metadata.HasField("initial_average_pressure")
            else None
        ),
        "building_metadata_source": "Metadata.environment_description",
        "floor_metadata_present": False,
        "application_timestamp_unit": "ms",
        "application_timestamp_clock": "unix_epoch",
        "sensor_timestamp_unit": "ns",
        "sensor_timestamp_clock": "elapsed_realtime_since_boot",
        "timestamp_alignment_applied": False,
        "pressure_raw_unit": "hPa",
        "pressure_to_pa_factor": PRESSURE_HPA_TO_PA,
    }
    for sensor_type, name in (
        (1, "accelerometer"),
        (2, "magnetometer"),
        (4, "gyroscope"),
        (6, "pressure"),
    ):
        stream = by_type.get(sensor_type)
        row[f"{name}_present"] = stream is not None
        row[f"{name}_sample_count"] = (
            0 if stream is None else int(stream["application_sample_count"])
        )
        row[f"{name}_rate_hz"] = (
            None if stream is None else stream["application_rate_hz"]
        )
        row[f"{name}_dt_median_s"] = (
            None if stream is None else stream["application_dt_median"]
        )
        row[f"{name}_dt_p95_s"] = (
            None if stream is None else stream["application_dt_p95"]
        )
        row[f"{name}_dt_max_s"] = (
            None if stream is None else stream["application_dt_max"]
        )
        row[f"{name}_missing_value_rate"] = (
            None if stream is None else stream["missing_value_rate"]
        )
    pressure = by_type.get(6)
    row["pressure_raw_min_hpa"] = (
        None if pressure is None else pressure["raw_value_min"]
    )
    row["pressure_raw_max_hpa"] = (
        None if pressure is None else pressure["raw_value_max"]
    )
    row["pressure_min_pa"] = (
        None if pressure is None else pressure["pressure_pa_min"]
    )
    row["pressure_max_pa"] = (
        None if pressure is None else pressure["pressure_pa_max"]
    )
    row["pressure_invalid_value_count"] = (
        None if pressure is None else pressure["pressure_invalid_value_count"]
    )
    row["pressure_invalid_value_rate"] = (
        None if pressure is None else pressure["pressure_invalid_value_rate"]
    )
    row["pressure_valid_raw_min_hpa"] = (
        None if pressure is None else pressure["pressure_valid_raw_min_hpa"]
    )
    row["pressure_valid_raw_max_hpa"] = (
        None if pressure is None else pressure["pressure_valid_raw_max_hpa"]
    )
    return RunAudit(
        run=run,
        sequence_row=row,
        stream_rows=stream_rows,
        anchor_rows=anchor_rows,
        anchors=anchors,
        plot_data=accumulators if retain_plot else {},
    )


def _apply_collection_grouping(audits: list[RunAudit]) -> None:
    groups: dict[str, list[RunAudit]] = defaultdict(list)
    for audit in audits:
        groups[audit.run.collection_run_id].append(audit)

    for collection_run_id, members in groups.items():
        device_count = len(members)
        sensor_overlap_start = max(
            float(member.sequence_row["sensor_application_start_s"])
            for member in members
        )
        sensor_overlap_end = min(
            float(member.sequence_row["sensor_application_end_s"])
            for member in members
        )
        sensor_overlap_s = max(0.0, sensor_overlap_end - sensor_overlap_start)
        common_indices = set(members[0].anchors["dot_index"].astype(int))
        for member in members[1:]:
            common_indices &= set(member.anchors["dot_index"].astype(int))
        skews_ms: list[float] = []
        for dot_index in sorted(common_indices):
            timestamps = [
                int(
                    member.anchors.loc[
                        member.anchors["dot_index"] == dot_index,
                        "application_timestamp_ms",
                    ].iloc[0]
                )
                for member in members
            ]
            skews_ms.append(float(max(timestamps) - min(timestamps)))
        paired = device_count > 1
        synchronized = bool(
            paired and common_indices and sensor_overlap_s > 0 and max(skews_ms) <= 1000
        )
        for member in members:
            member.sequence_row.update(
                {
                    "collection_device_count": device_count,
                    "paired_device_member": paired,
                    "evaluation_unit_type": (
                        "paired-device_member" if paired else "independent-run"
                    ),
                    "independent_run_id": collection_run_id,
                    "cross_device_common_dot_count": len(common_indices),
                    "cross_device_dot_skew_median_ms": (
                        float(np.median(skews_ms)) if paired else None
                    ),
                    "cross_device_dot_skew_min_ms": (
                        float(np.min(skews_ms)) if paired else None
                    ),
                    "cross_device_dot_skew_max_ms": (
                        float(np.max(skews_ms)) if paired else None
                    ),
                    "cross_device_dot_skew_range_ms": (
                        float(np.ptp(skews_ms)) if paired else None
                    ),
                    "cross_device_sensor_overlap_s": sensor_overlap_s,
                    "different_devices_synchronized": (
                        synchronized if paired else None
                    ),
                    "synchronization_evidence": (
                        "official simultaneous four-phone design; shared "
                        "measurement_id; overlapping application clocks; "
                        "measured common-dot skew"
                        if paired
                        else "single-device collection run"
                    ),
                    "time_axis_forced_alignment_applied": False,
                }
            )


def _plot_run(audit: RunAudit, destination: Path) -> None:
    anchors = audit.anchors
    start_ms = float(audit.sequence_row["sensor_application_start_s"]) * 1000.0
    figure, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

    pressure = audit.plot_data[6]
    pressure_t = (np.asarray(pressure.application_ms) - start_ms) * 1e-3
    pressure_values = np.asarray(
        [values[0] for values in pressure.retained_values], dtype=float
    )
    axes[0].plot(pressure_t, pressure_values, linewidth=0.8)
    axes[0].set_ylabel("pressure [hPa]")
    axes[0].grid(alpha=0.25)

    anchor_t = (
        anchors["application_timestamp_ms"].to_numpy(dtype=float) - start_ms
    ) * 1e-3
    axes[1].plot(
        anchor_t,
        anchors["elevation_m"],
        "o-",
        markersize=2.5,
        linewidth=0.8,
    )
    axes[1].set_ylabel("anchor elevation [m]")
    axes[1].grid(alpha=0.25)

    for sensor_type, label in ((1, "accelerometer"), (4, "gyroscope"), (6, "pressure")):
        accumulator = audit.plot_data[sensor_type]
        times = (np.asarray(accumulator.application_ms) - start_ms) * 1e-3
        differences = np.diff(times)
        valid = differences > 0
        axes[2].plot(
            times[1:][valid],
            differences[valid],
            ".",
            markersize=1.2,
            label=label,
        )
    axes[2].set_yscale("log")
    axes[2].set_ylabel("application dt [s]")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    for sensor_type, label in ((1, "|acc| [m/s2]"), (4, "|gyro| [rad/s]")):
        accumulator = audit.plot_data[sensor_type]
        times = (np.asarray(accumulator.application_ms) - start_ms) * 1e-3
        values = np.asarray(
            [value[:3] for value in accumulator.retained_values], dtype=float
        )
        axes[3].plot(
            times,
            np.linalg.norm(values, axis=1),
            linewidth=0.5,
            label=label,
        )
    axes[3].set_ylabel("IMU magnitude")
    axes[3].set_xlabel("time from sensor start [s]")
    axes[3].legend()
    axes[3].grid(alpha=0.25)
    figure.suptitle(
        f"{audit.run.scenario_id} {audit.run.device_id} PerfLoc audit"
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


def _write_metadata(audit: RunAudit, destination: Path) -> None:
    row = audit.sequence_row
    metadata = {
        "metadata_schema_version": 1,
        "dataset_id": audit.run.dataset_id,
        "building_id": audit.run.building_id,
        "scenario_id": audit.run.scenario_id,
        "scenario_name": row["scenario_name"],
        "collection_run_id": audit.run.collection_run_id,
        "device_id": audit.run.device_id,
        "sensor_file_id": audit.run.sensor_file_id,
        "raw_access_policy": "read_only",
        "source_files": {
            "sensors": str(audit.run.sensors),
            "dots": str(audit.run.dots),
            "metadata": str(audit.run.metadata),
            "scenario_description": str(audit.run.scenario_description),
        },
        "device": {
            "manufacturer": audit.run.device_manufacturer,
            "model": audit.run.device_model,
            "brand": audit.run.device_brand,
        },
        "grouping": {
            "package_id": audit.run.package_id,
            "measurement_id": audit.run.measurement_id,
            "collection_device_count": row["collection_device_count"],
            "paired_device_member": row["paired_device_member"],
            "evaluation_unit_type": row["evaluation_unit_type"],
            "independent_run_id": row["independent_run_id"],
            "different_devices_synchronized": row[
                "different_devices_synchronized"
            ],
            "synchronization_evidence": row["synchronization_evidence"],
            "time_axis_forced_alignment_applied": False,
        },
        "timestamps": {
            "application": {
                "raw_unit": "ms",
                "clock": "unix_epoch",
                "evidence": (
                    "official proto millisecond field; observed 13-digit epoch "
                    "range; agreement with Metadata.time_created"
                ),
            },
            "sensor_event": {
                "raw_unit": "ns",
                "clock": "elapsed_realtime_since_boot",
                "evidence": "official sensor_data.proto field comment",
            },
            "dots": {
                "raw_unit": "ms",
                "clock": "unix_epoch",
                "maps_to_sensor_application_clock": True,
            },
            "forced_alignment_applied": False,
        },
        "pressure": {
            "present": row["pressure_present"],
            "android_sensor_type": 6,
            "metadata_string_type": "android.sensor.pressure",
            "protobuf_value_semantics": (
                "values[0] is pressure; additional serialized value slots "
                "are retained as width metadata but not pressure samples"
            ),
            "raw_unit": "hPa",
            "raw_range_hpa": [
                row["pressure_raw_min_hpa"],
                row["pressure_raw_max_hpa"],
            ],
            "valid_physical_raw_range_hpa": [
                row["pressure_valid_raw_min_hpa"],
                row["pressure_valid_raw_max_hpa"],
            ],
            "invalid_value_count": row["pressure_invalid_value_count"],
            "canonical_unit": "Pa",
            "conversion_factor": PRESSURE_HPA_TO_PA,
            "conversion_rule": "pressure_pa = pressure_raw_hpa * 100",
            "evidence": [
                "Android SensorEvent TYPE_PRESSURE definition",
                "PerfLoc Metadata type 6 and android.sensor.pressure",
                "observed per-device raw and physically valid ranges above",
                "Metadata initial_average_pressure agreement",
            ],
        },
        "anchors": {
            "coordinate_units": {
                "easting": "m",
                "northing": "m",
                "elevation": "m",
            },
            "floor_metadata_present": False,
            "anchor_count": row["anchor_count"],
            "valid_nonzero_height_interval_count": row[
                "valid_nonzero_height_interval_count"
            ],
            "coverage_relation": row["anchor_sensor_coverage_relation"],
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(_json_ready(metadata), stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(destination)


def _scenario_report(sequence_report: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scenario_id, frame in sequence_report.groupby("scenario_id", sort=True):
        collection_sizes = frame.groupby("collection_run_id").size()
        rows.append(
            {
                "dataset_id": DATASET_ID,
                "building_id": ";".join(sorted(frame["building_id"].unique())),
                "scenario_id": scenario_id,
                "scenario_name": SCENARIO_NAMES[scenario_id],
                "device_record_count": len(frame),
                "collection_run_count": frame["collection_run_id"].nunique(),
                "paired_device_collection_run_count": int(
                    np.count_nonzero(collection_sizes > 1)
                ),
                "single_device_collection_run_count": int(
                    np.count_nonzero(collection_sizes == 1)
                ),
                "duration_min_s": float(frame["duration_s"].min()),
                "duration_max_s": float(frame["duration_s"].max()),
                "pressure_device_count": int(frame["pressure_present"].sum()),
                "anchor_count_min": int(frame["anchor_count"].min()),
                "anchor_count_max": int(frame["anchor_count"].max()),
                "valid_nonzero_height_interval_count_min": int(
                    frame["valid_nonzero_height_interval_count"].min()
                ),
                "valid_nonzero_height_interval_count_max": int(
                    frame["valid_nonzero_height_interval_count"].max()
                ),
                "elevation_range_min_m": float(frame["elevation_range_m"].min()),
                "elevation_range_max_m": float(frame["elevation_range_m"].max()),
                "net_height_delta_min_m": float(
                    frame["net_height_delta_m"].min()
                ),
                "net_height_delta_max_m": float(
                    frame["net_height_delta_m"].max()
                ),
                "evaluation_units": "paired-device;independent-run",
            }
        )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(level=args.log_level)
    config = load_yaml_config(args.paths_config)
    data_root = _configured_path(args.data_root, config, "perfloc_root")
    output_root = _configured_path(args.output_root, config, "output_root")
    _ensure_separate_output(data_root, output_root)
    repository = Path(__file__).resolve().parents[1]
    schema_root = _validate_official_schemas(data_root, repository)

    all_runs = discover_runs(data_root)
    scenarios = set(args.scenarios or FOCUS_SCENARIOS)
    unknown = sorted(scenarios - set(SCENARIO_NAMES))
    if unknown:
        raise ValueError(f"Unknown scenario IDs: {unknown}")
    selected = [run for run in all_runs if run.scenario_id in scenarios]
    if args.packages:
        selected = [run for run in selected if run.package_id in args.packages]
    if not selected:
        raise PerfLocFormatError("No runs matched the audit selection")

    audit_root = output_root / "audits"
    plot_root = audit_root / "perfloc_plots"
    metadata_root = audit_root / "perfloc_metadata"
    audit_root.mkdir(parents=True, exist_ok=True)
    metadata_root.mkdir(parents=True, exist_ok=True)
    config_snapshot = save_config_snapshot(
        config, audit_root / "perfloc_paths_config_snapshot.yaml"
    )

    audits = [_audit_run(run) for run in selected]
    missing_pressure_scenarios = sorted(
        scenario_id
        for scenario_id in scenarios
        if not any(
            audit.run.scenario_id == scenario_id
            and audit.sequence_row["pressure_present"]
            for audit in audits
        )
    )
    if missing_pressure_scenarios:
        raise PerfLocFormatError(
            "No pressure stream exists in any selected device for scenarios: "
            f"{missing_pressure_scenarios}"
        )
    _apply_collection_grouping(audits)

    if not args.skip_plots:
        for scenario_id in sorted(scenarios):
            representatives = [
                audit
                for audit in audits
                if audit.run.scenario_id == scenario_id
                and audit.run.package_id == "Google_Pixel"
            ]
            if representatives:
                _plot_run(
                    representatives[0],
                    plot_root / f"{scenario_id}_Google_Pixel_diagnostics.png",
                )

    for audit in audits:
        filename = (
            f"{audit.run.scenario_id}_{audit.run.collection_run_id}_"
            f"{audit.run.device_id}.json"
        )
        _write_metadata(audit, metadata_root / filename)

    sequence_report = pd.DataFrame(
        [audit.sequence_row for audit in audits]
    ).sort_values(["scenario_id", "collection_run_id", "device_id"])
    stream_report = pd.DataFrame(
        [row for audit in audits for row in audit.stream_rows]
    ).sort_values(
        ["scenario_id", "collection_run_id", "device_id", "sensor_type"]
    )
    anchor_report = pd.DataFrame(
        [row for audit in audits for row in audit.anchor_rows]
    ).sort_values(
        ["scenario_id", "collection_run_id", "device_id", "dot_message_index"]
    )
    inventory_report = pd.DataFrame(
        [
            {
                **asdict(run),
                "run_directory": str(run.run_directory),
                "sensors": str(run.sensors),
                "dots": str(run.dots),
                "metadata": str(run.metadata),
                "scenario_description": str(run.scenario_description),
            }
            for run in all_runs
        ]
    ).sort_values(["scenario_id", "collection_run_id", "device_id"])
    scenario_report = _scenario_report(sequence_report)

    output_paths = {
        "sequence_report": audit_root / "perfloc_sequence_report.csv",
        "stream_report": audit_root / "perfloc_stream_report.csv",
        "anchor_report": audit_root / "perfloc_anchor_report.csv",
        "inventory_report": audit_root / "perfloc_inventory_report.csv",
        "scenario_report": audit_root / "perfloc_scenario_report.csv",
    }
    sequence_report.to_csv(output_paths["sequence_report"], index=False)
    stream_report.to_csv(output_paths["stream_report"], index=False)
    anchor_report.to_csv(output_paths["anchor_report"], index=False)
    inventory_report.to_csv(output_paths["inventory_report"], index=False)
    scenario_report.to_csv(output_paths["scenario_report"], index=False)

    raw_root = data_root.parent
    archive_root = raw_root / "archives"
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": DATASET_ID,
        "data_root": str(data_root),
        "raw_access_policy": "read_only",
        "available_scenarios": sorted({run.scenario_id for run in all_runs}),
        "available_run_device_records": len(all_runs),
        "audited_scenarios": sorted(scenarios),
        "audited_run_device_records": len(audits),
        "collection_run_ids": sorted(
            {audit.run.collection_run_id for audit in audits}
        ),
        "seed_count": 0,
        "resampling_applied": False,
        "forced_timestamp_alignment_applied": False,
        "pseudo_labels_generated": False,
        "archive_sha256": {
            path.name: _sha256(path) for path in sorted(archive_root.glob("*.zip"))
        },
        "official_schema_sha256": {
            path.name: _sha256(path) for path in sorted(schema_root.glob("*.proto"))
        },
        "protobuf_tools": _protoc_versions(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "git": _git_state(Path.cwd()),
        "config_snapshot": str(config_snapshot),
        "outputs": {key: str(value) for key, value in output_paths.items()},
        "metadata_root": str(metadata_root),
        "plot_root": None if args.skip_plots else str(plot_root),
    }
    manifest_path = audit_root / "perfloc_audit_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(_json_ready(manifest), stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(_json_ready(manifest), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

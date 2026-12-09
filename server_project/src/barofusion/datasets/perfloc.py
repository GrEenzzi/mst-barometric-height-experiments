"""Strict readers for the observed NIST PerfLoc Additional Training Data."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Sequence, TypeVar

import numpy as np
import pandas as pd
from google.protobuf.message import DecodeError, Message

from barofusion.datasets.perfloc_proto import (
    dot_data_pb2,
    meta_data_pb2,
    sensor_data_pb2,
)

DATASET_ID = "nist-perfloc-additional-training-2017"
SCENARIO_PATTERN = re.compile(r"AS\d+")
PBS_TYPE_PATTERN = re.compile(
    r"_(Sensors|Dots|Metadata)(?:_[^.]+)?\.pbs$", re.IGNORECASE
)
FOCUS_SENSOR_TYPES = (1, 2, 4, 6)
ANDROID_SENSOR_NAMES = {
    1: "accelerometer",
    2: "magnetometer",
    4: "gyroscope",
    6: "pressure",
}
ANDROID_SENSOR_UNITS = {
    1: "m/s2",
    2: "uT",
    4: "rad/s",
    6: "hPa",
}
PRESSURE_HPA_TO_PA = 100.0
PRESSURE_QUALITY_MIN_HPA = 300.0
PRESSURE_QUALITY_MAX_HPA = 1100.0
MAX_DELIMITED_MESSAGE_BYTES = 16 * 1024 * 1024

MessageT = TypeVar("MessageT", bound=Message)


class PerfLocFormatError(ValueError):
    """Raised when observed files violate the official-schema contract."""


@dataclass(frozen=True)
class PerfLocRunPaths:
    """Files and stable identifiers for one physical device collection."""

    dataset_id: str
    building_id: str
    scenario_id: str
    collection_run_id: str
    device_id: str
    sensor_file_id: str
    package_id: str
    run_directory: Path
    sensors: Path
    dots: Path
    metadata: Path
    scenario_description: Path
    measurement_id: int
    device_model: str
    device_manufacturer: str
    device_brand: str


@dataclass(frozen=True)
class TimestampStats:
    """Audit summary for one timestamp clock without repairing its order."""

    sample_count: int
    start: float
    end: float
    duration: float
    rate_hz: float
    dt_median: float
    dt_p95: float
    dt_max: float
    duplicate_count: int
    rollback_count: int
    long_gap_threshold: float
    long_gap_count: int


def _require_file(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve(strict=False)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _read_varint(stream: BinaryIO) -> int | None:
    value = 0
    shift = 0
    for _ in range(10):
        raw = stream.read(1)
        if not raw:
            if shift == 0:
                return None
            raise PerfLocFormatError("Truncated size-delimiting varint")
        byte = raw[0]
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value
        shift += 7
    raise PerfLocFormatError("Size-delimiting varint exceeds 10 bytes")


def iter_delimited_messages(
    path: str | Path,
    message_type: type[MessageT],
    *,
    max_message_bytes: int = MAX_DELIMITED_MESSAGE_BYTES,
) -> Iterator[MessageT]:
    """Read Java writeDelimitedTo messages using an official message type."""

    source = _require_file(path)
    with source.open("rb") as stream:
        message_index = 0
        while True:
            offset = stream.tell()
            size = _read_varint(stream)
            if size is None:
                return
            if size > max_message_bytes:
                raise PerfLocFormatError(
                    f"Delimited message {message_index} in {source} declares "
                    f"{size} bytes at offset {offset}; limit is {max_message_bytes}"
                )
            payload = stream.read(size)
            if len(payload) != size:
                raise PerfLocFormatError(
                    f"Truncated message {message_index} in {source}: "
                    f"expected {size} bytes, got {len(payload)}"
                )
            message = message_type()
            try:
                consumed = message.ParseFromString(payload)
            except DecodeError as exc:
                raise PerfLocFormatError(
                    f"Official-schema decode failed for message "
                    f"{message_index} in {source}"
                ) from exc
            if consumed != size:
                raise PerfLocFormatError(
                    f"Message {message_index} in {source} consumed "
                    f"{consumed} of {size} bytes"
                )
            yield message
            message_index += 1


def read_metadata(path: str | Path) -> meta_data_pb2.Metadata:
    """Read the observed single, non-delimited Metadata message."""

    source = _require_file(path)
    message = meta_data_pb2.Metadata()
    try:
        consumed = message.ParseFromString(source.read_bytes())
    except DecodeError as exc:
        raise PerfLocFormatError(
            f"Official-schema Metadata decode failed: {source}"
        ) from exc
    if consumed != source.stat().st_size:
        raise PerfLocFormatError(
            f"Metadata parser consumed {consumed} of {source.stat().st_size} "
            f"bytes: {source}"
        )
    for field in ("measurement_id", "time_created", "device"):
        if not message.HasField(field):
            raise PerfLocFormatError(f"Metadata missing {field}: {source}")
    return message


def read_dots(path: str | Path) -> pd.DataFrame:
    """Read official DotReading messages while retaining raw milliseconds."""

    rows: list[dict[str, int]] = []
    for message_index, message in enumerate(
        iter_delimited_messages(path, dot_data_pb2.DotReading)
    ):
        if not message.HasField("dot_nr") or not message.HasField("timestamp"):
            raise PerfLocFormatError(
                f"Dot message {message_index} lacks index or timestamp: {path}"
            )
        rows.append(
            {
                "dot_message_index": message_index,
                "dot_index": int(message.dot_nr),
                "application_timestamp_ms": int(message.timestamp),
            }
        )
    if not rows:
        raise PerfLocFormatError(f"No DotReading messages found: {path}")
    return pd.DataFrame(rows)


def read_sensor_stream(
    path: str | Path,
    *,
    sensor_types: Sequence[int] | None = None,
    max_messages: int | None = None,
) -> pd.DataFrame:
    """Read selected SensorReading messages without resampling or time shifts."""

    selected = None if sensor_types is None else set(sensor_types)
    rows: list[dict[str, object]] = []
    for message_index, message in enumerate(
        iter_delimited_messages(path, sensor_data_pb2.SensorReading)
    ):
        if max_messages is not None and message_index >= max_messages:
            break
        if not message.HasField("sensor_event"):
            raise PerfLocFormatError(
                f"Sensor message {message_index} lacks sensor_event: {path}"
            )
        event = message.sensor_event
        sensor_type = int(event.sensor_type)
        if selected is not None and sensor_type not in selected:
            continue
        rows.append(
            {
                "message_index": message_index,
                "sequence_nr": int(message.sequence_nr),
                "application_timestamp_ms": int(message.timestamp),
                "last_dot_index": int(message.last_dot_nr),
                "sensor_type": sensor_type,
                "sensor_timestamp_ns": int(event.timestamp),
                "accuracy": int(event.accuracy),
                "values": tuple(float(item) for item in event.values.value),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "message_index",
            "sequence_nr",
            "application_timestamp_ms",
            "last_dot_index",
            "sensor_type",
            "sensor_timestamp_ns",
            "accuracy",
            "values",
        ],
    )


def read_scenario_description(path: str | Path) -> pd.DataFrame:
    """Read the observed scenario table and assign explicit metric columns."""

    source = _require_file(path)
    frame = pd.read_csv(source)
    required = {
        "Index",
        "Change in Direction of Motion",
        "Turn of the Body",
        "Notes",
        "Easting (m)",
        "Northing (m)",
        "Elevation (m)",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise PerfLocFormatError(
            f"Scenario table is missing columns {missing}: {source}"
        )
    result = frame.rename(
        columns={
            "Index": "dot_index",
            "Change in Direction of Motion": "change_in_direction_code",
            "Turn of the Body": "turn_of_body_code",
            "Notes": "scenario_notes",
            "Easting (m)": "easting_m",
            "Northing (m)": "northing_m",
            "Elevation (m)": "elevation_m",
        }
    ).copy()
    numeric = [
        "dot_index",
        "change_in_direction_code",
        "turn_of_body_code",
        "easting_m",
        "northing_m",
        "elevation_m",
    ]
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors="raise")
    result["dot_index"] = result["dot_index"].astype(int)
    if result["dot_index"].duplicated().any():
        raise PerfLocFormatError(f"Duplicate scenario dot index: {source}")
    return result


def join_dots_to_scenario(
    dots: pd.DataFrame, scenario: pd.DataFrame
) -> pd.DataFrame:
    """Map every timestamped dot to its official scenario coordinate row."""

    dot_indices = set(dots["dot_index"].astype(int))
    scenario_indices = set(scenario["dot_index"].astype(int))
    if dot_indices != scenario_indices:
        missing_coordinates = sorted(dot_indices - scenario_indices)
        missing_timestamps = sorted(scenario_indices - dot_indices)
        raise PerfLocFormatError(
            "Dots and scenario coordinates are not one-to-one; "
            f"missing_coordinates={missing_coordinates}, "
            f"missing_timestamps={missing_timestamps}"
        )
    return dots.merge(
        scenario,
        on="dot_index",
        how="inner",
        validate="one_to_one",
        sort=False,
    ).sort_values("dot_message_index", ignore_index=True)


def timestamp_stats(
    values: Sequence[int | float], *, scale_to_seconds: float
) -> TimestampStats:
    """Summarize timestamp order and gaps without changing the time axis."""

    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not array.size:
        return TimestampStats(
            sample_count=0,
            start=float("nan"),
            end=float("nan"),
            duration=float("nan"),
            rate_hz=float("nan"),
            dt_median=float("nan"),
            dt_p95=float("nan"),
            dt_max=float("nan"),
            duplicate_count=0,
            rollback_count=0,
            long_gap_threshold=float("nan"),
            long_gap_count=0,
        )
    seconds = array * scale_to_seconds
    differences = np.diff(seconds)
    positive = differences[differences > 0]
    duration = float(seconds[-1] - seconds[0])
    median = float(np.median(positive)) if positive.size else float("nan")
    threshold = 5.0 * median if math.isfinite(median) else float("nan")
    return TimestampStats(
        sample_count=int(array.size),
        start=float(seconds[0]),
        end=float(seconds[-1]),
        duration=duration,
        rate_hz=(
            float((array.size - 1) / duration)
            if array.size > 1 and duration > 0
            else float("nan")
        ),
        dt_median=median,
        dt_p95=(
            float(np.percentile(positive, 95))
            if positive.size
            else float("nan")
        ),
        dt_max=float(np.max(positive)) if positive.size else float("nan"),
        duplicate_count=int(np.count_nonzero(differences == 0)),
        rollback_count=int(np.count_nonzero(differences < 0)),
        long_gap_threshold=threshold,
        long_gap_count=(
            int(np.count_nonzero(positive > threshold))
            if positive.size and math.isfinite(threshold)
            else 0
        ),
    )


def pressure_hpa_to_pa(values: Sequence[float]) -> np.ndarray:
    """Apply the verified Android hPa-to-Pa factor without changing samples."""

    return np.asarray(values, dtype=float) * PRESSURE_HPA_TO_PA


def pressure_event_hpa(values: Sequence[float]) -> float:
    """Return Android TYPE_PRESSURE values[0], preserving extra raw slots."""

    if not values:
        raise PerfLocFormatError("TYPE_PRESSURE event has no values[0]")
    return float(values[0])


def pressure_quality_flag(value_hpa: float) -> str:
    """Classify a raw pressure value without repairing or replacing it."""

    value = float(value_hpa)
    if not math.isfinite(value):
        return "nonfinite"
    if value < PRESSURE_QUALITY_MIN_HPA:
        return "below_audit_range"
    if value > PRESSURE_QUALITY_MAX_HPA:
        return "above_audit_range"
    return "ok"


def _stable_device_id(metadata: meta_data_pb2.Metadata) -> str:
    fields = (
        metadata.device.manufacturer,
        metadata.device.model,
        metadata.device.brand,
    )
    tokens = [re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_") for value in fields]
    if any(not token for token in tokens):
        raise PerfLocFormatError("Metadata cannot identify manufacturer/model/brand")
    return "_".join(tokens)


def _classify_pbs(path: Path) -> str | None:
    match = PBS_TYPE_PATTERN.search(path.name)
    return None if match is None else match.group(1).lower()


def discover_runs(data_root: str | Path) -> list[PerfLocRunPaths]:
    """Discover actual run files recursively, then identify them from Metadata."""

    root = Path(data_root).expanduser().resolve(strict=False)
    if not root.is_dir():
        raise FileNotFoundError(f"PerfLoc root is not a directory: {root}")

    grouped: dict[Path, dict[str, Path]] = {}
    for path in sorted(root.rglob("*.pbs")):
        kind = _classify_pbs(path)
        if kind is not None:
            grouped.setdefault(path.parent, {})[kind] = path

    runs: list[PerfLocRunPaths] = []
    for directory, files in sorted(grouped.items()):
        missing = sorted({"sensors", "dots", "metadata"} - files.keys())
        if missing:
            raise PerfLocFormatError(
                f"Incomplete collection directory {directory}; missing {missing}"
            )
        relative_parts = directory.relative_to(root).parts
        scenario_positions = [
            index
            for index, value in enumerate(relative_parts)
            if SCENARIO_PATTERN.fullmatch(value)
        ]
        if len(scenario_positions) != 1 or scenario_positions[0] == 0:
            raise PerfLocFormatError(
                f"Cannot identify package/scenario from {directory}"
            )
        scenario_position = scenario_positions[0]
        package_id = relative_parts[scenario_position - 1]
        scenario_id = relative_parts[scenario_position]
        scenario_directory = root.joinpath(*relative_parts[: scenario_position + 1])
        scenario_tables = sorted(scenario_directory.glob("*.csv"))
        if len(scenario_tables) != 1:
            raise PerfLocFormatError(
                f"Expected one scenario table in {scenario_directory}; "
                f"found {len(scenario_tables)}"
            )
        metadata = read_metadata(files["metadata"])
        building_id = metadata.environment_description.strip()
        if not building_id:
            raise PerfLocFormatError(f"Missing building metadata: {files['metadata']}")
        measurement_id = int(metadata.measurement_id)
        device_id = _stable_device_id(metadata)
        collection_run_id = (
            f"perfloc-additional-{scenario_id.lower()}-{measurement_id}"
        )
        runs.append(
            PerfLocRunPaths(
                dataset_id=DATASET_ID,
                building_id=building_id,
                scenario_id=scenario_id,
                collection_run_id=collection_run_id,
                device_id=device_id,
                sensor_file_id=files["sensors"].stem,
                package_id=package_id,
                run_directory=directory,
                sensors=files["sensors"],
                dots=files["dots"],
                metadata=files["metadata"],
                scenario_description=scenario_tables[0],
                measurement_id=measurement_id,
                device_model=metadata.device.model,
                device_manufacturer=metadata.device.manufacturer,
                device_brand=metadata.device.brand,
            )
        )
    if not runs:
        raise PerfLocFormatError(f"No complete PerfLoc runs found under {root}")
    return sorted(
        runs,
        key=lambda item: (
            int(item.scenario_id[2:]),
            item.collection_run_id,
            item.device_id,
        ),
    )

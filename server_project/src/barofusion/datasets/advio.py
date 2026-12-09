"""Strict, non-mutating readers for the observed ADVIO distribution.

The distributed CSV files are headerless. This module assigns names from the
official ADVIO documentation and helper scripts, while retaining source units
and order. It never sorts, de-duplicates, interpolates, or writes raw data:
those actions would hide audit findings.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SEQUENCE_PATTERN = re.compile(r"^advio-(\d{2})$")
REQUIRED_ANNOTATION_COLUMNS = (
    "segment_id",
    "sequence_id",
    "start_s",
    "end_s",
    "manual_label",
    "annotation_status",
)
ALLOWED_MANUAL_LABELS = {
    "elevator",
    "escalator",
    "stairs",
    "transition_or_walk",
    "unknown",
}


class AdvioFormatError(ValueError):
    """Raised when observed ADVIO content violates its explicit schema."""


@dataclass(frozen=True)
class AdvioSequencePaths:
    """Resolved source files for one ADVIO sequence."""

    sequence_id: int
    sequence_name: str
    sequence_dir: Path
    accelerometer: Path
    gyroscope: Path
    barometer: Path
    arkit: Path
    ground_truth_pose: Path
    ground_truth_fixpoints: Path
    magnetometer: Path | None = None
    iphone_frames: Path | None = None
    platform_locations: Path | None = None
    pixel_arcore: Path | None = None

    def source_files(self) -> dict[str, Path | None]:
        """Return a stable mapping of modality names to paths."""

        return {
            "accelerometer": self.accelerometer,
            "gyroscope": self.gyroscope,
            "barometer": self.barometer,
            "arkit": self.arkit,
            "ground_truth_pose": self.ground_truth_pose,
            "ground_truth_fixpoints": self.ground_truth_fixpoints,
            "magnetometer": self.magnetometer,
            "iphone_frames": self.iphone_frames,
            "platform_locations": self.platform_locations,
            "pixel_arcore": self.pixel_arcore,
        }


@dataclass(frozen=True)
class StreamTimingStats:
    """Audit statistics calculated without repairing a timestamp stream."""

    sample_count: int
    valid_timestamp_count: int
    start_s: float
    end_s: float
    duration_s: float
    rate_hz: float
    dt_median_s: float
    dt_p95_s: float
    dt_max_s: float
    duplicate_timestamp_count: int
    out_of_order_count: int
    nan_cell_count: int
    nonfinite_cell_count: int
    long_gap_threshold_s: float
    long_gap_count: int


def _require_directory(path: str | Path) -> Path:
    resolved = Path(path).expanduser().resolve(strict=False)
    if not resolved.is_dir():
        raise FileNotFoundError(f"ADVIO root is not a directory: {resolved}")
    return resolved


def discover_sequence_ids(data_root: str | Path) -> list[int]:
    """List numeric sequence IDs from directories named advio-XX."""

    root = _require_directory(data_root)
    ids: list[int] = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        match = SEQUENCE_PATTERN.fullmatch(path.name)
        if match:
            ids.append(int(match.group(1)))
    return sorted(ids)


def _first_existing(
    root: Path, candidates: Sequence[str], *, required: bool
) -> Path | None:
    matches = [
        root / candidate
        for candidate in candidates
        if (root / candidate).is_file()
    ]
    if matches:
        return matches[0]
    if required:
        rendered = ", ".join(str(root / candidate) for candidate in candidates)
        raise FileNotFoundError(f"None of the required ADVIO files exists: {rendered}")
    return None


def resolve_sequence_paths(
    data_root: str | Path, sequence_id: int
) -> AdvioSequencePaths:
    """Resolve observed filenames, including official singular/plural aliases."""

    if isinstance(sequence_id, bool) or not isinstance(sequence_id, int):
        raise TypeError("sequence_id must be an integer")
    if sequence_id < 1 or sequence_id > 99:
        raise ValueError("sequence_id must be between 1 and 99")

    root = _require_directory(data_root)
    name = f"advio-{sequence_id:02d}"
    sequence_dir = root / name
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"ADVIO sequence directory not found: {sequence_dir}")

    iphone = sequence_dir / "iphone"
    ground_truth = sequence_dir / "ground-truth"
    return AdvioSequencePaths(
        sequence_id=sequence_id,
        sequence_name=name,
        sequence_dir=sequence_dir,
        accelerometer=_first_existing(
            iphone, ("accelerometer.csv", "acc.csv"), required=True
        ),
        gyroscope=_first_existing(
            iphone, ("gyro.csv", "gyroscope.csv"), required=True
        ),
        barometer=_first_existing(iphone, ("barometer.csv",), required=True),
        arkit=_first_existing(iphone, ("arkit.csv",), required=True),
        ground_truth_pose=_first_existing(
            ground_truth, ("pose.csv", "poses.csv"), required=True
        ),
        ground_truth_fixpoints=_first_existing(
            ground_truth, ("fixpoints.csv",), required=True
        ),
        magnetometer=_first_existing(
            iphone, ("magnetometer.csv",), required=False
        ),
        iphone_frames=_first_existing(iphone, ("frames.csv",), required=False),
        platform_locations=_first_existing(
            iphone,
            ("platform-locations.csv", "platform-location.csv"),
            required=False,
        ),
        pixel_arcore=_first_existing(
            sequence_dir / "pixel", ("arcore.csv",), required=False
        ),
    )


def _read_numeric_csv(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Read a headerless numeric CSV with an exact column-count contract."""

    frame = pd.read_csv(path, header=None)
    if frame.shape[1] != len(columns):
        raise AdvioFormatError(
            f"{path} has {frame.shape[1]} columns; expected {len(columns)}"
        )
    frame.columns = list(columns)
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.empty:
        raise AdvioFormatError(f"ADVIO CSV is empty: {path}")
    if not np.isfinite(frame["timestamp_s"].iloc[0]):
        raise AdvioFormatError(
            f"First timestamp is not numeric; unexpected header or corruption: {path}"
        )
    return frame


def read_accelerometer(path: str | Path) -> pd.DataFrame:
    """Read observed acceleration values in metres per second squared.

    The official paper/README says CoreMotion reports g, but the distributed
    values have magnitude near 9.81 and the official ROS conversion publishes
    them directly as linear acceleration. Phase 1 therefore preserves them as
    m/s² and records the documentation conflict.
    """

    return _read_numeric_csv(
        Path(path),
        ("timestamp_s", "acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2"),
    )


def read_gyroscope(path: str | Path) -> pd.DataFrame:
    """Read raw Apple-device-frame angular rates in radians per second."""

    return _read_numeric_csv(
        Path(path),
        (
            "timestamp_s",
            "gyro_x_rad_s",
            "gyro_y_rad_s",
            "gyro_z_rad_s",
        ),
    )


def read_barometer(path: str | Path) -> pd.DataFrame:
    """Read pressure in kPa and vendor relative altitude in metres.

    An explicit pressure-in-pascals column is added for the canonical unit
    boundary. The source kPa column is retained.
    """

    frame = _read_numeric_csv(
        Path(path),
        ("timestamp_s", "pressure_kpa", "vendor_relative_altitude_m"),
    )
    frame["pressure_pa"] = frame["pressure_kpa"] * 1000.0
    return frame


def read_pose(path: str | Path) -> pd.DataFrame:
    """Read metric translation and a scalar-first quaternion."""

    return _read_numeric_csv(
        Path(path),
        (
            "timestamp_s",
            "position_x_m",
            "position_y_m",
            "position_z_m",
            "quaternion_w",
            "quaternion_x",
            "quaternion_y",
            "quaternion_z",
        ),
    )


def read_fixpoints(path: str | Path) -> pd.DataFrame:
    """Read fixpoints while preserving opaque columns from the distribution.

    The official visualization helper maps the first three values after time
    into pose order as raw1, raw3, raw2. The remaining three values are kept
    opaque because the public documentation does not define their CSV fields.
    """

    frame = _read_numeric_csv(
        Path(path),
        (
            "timestamp_s",
            "raw_value_1",
            "raw_value_2",
            "raw_value_3",
            "raw_value_4",
            "raw_value_5",
            "raw_value_6",
        ),
    )
    frame["position_x_m_official_mapping"] = frame["raw_value_1"]
    frame["position_y_m_official_mapping"] = frame["raw_value_3"]
    frame["position_z_m_official_mapping"] = frame["raw_value_2"]
    return frame


def load_sequence(
    data_root: str | Path, sequence_id: int
) -> tuple[AdvioSequencePaths, dict[str, pd.DataFrame]]:
    """Load all modalities required by Phase 1 without repairing them."""

    paths = resolve_sequence_paths(data_root, sequence_id)
    streams = {
        "accelerometer": read_accelerometer(paths.accelerometer),
        "gyroscope": read_gyroscope(paths.gyroscope),
        "barometer": read_barometer(paths.barometer),
        "arkit": read_pose(paths.arkit),
        "ground_truth_pose": read_pose(paths.ground_truth_pose),
        "ground_truth_fixpoints": read_fixpoints(paths.ground_truth_fixpoints),
    }
    return paths, streams


def stream_timing_stats(frame: pd.DataFrame) -> StreamTimingStats:
    """Calculate timing and missing-value statistics in original row order."""

    if "timestamp_s" not in frame:
        raise AdvioFormatError("stream has no timestamp_s column")

    numeric = frame.select_dtypes(include=[np.number])
    values = numeric.to_numpy(dtype=float)
    timestamp = frame["timestamp_s"].to_numpy(dtype=float)
    finite_t = timestamp[np.isfinite(timestamp)]
    if finite_t.size:
        start = float(np.min(finite_t))
        end = float(np.max(finite_t))
        duration = end - start
    else:
        start = end = duration = float("nan")

    adjacent = np.diff(timestamp)
    positive_dt = adjacent[np.isfinite(adjacent) & (adjacent > 0)]
    if positive_dt.size:
        median_dt = float(np.median(positive_dt))
        p95_dt = float(np.percentile(positive_dt, 95))
        max_dt = float(np.max(positive_dt))
        rate_hz = 1.0 / median_dt
        long_gap_threshold = 5.0 * median_dt
        long_gap_count = int(np.count_nonzero(positive_dt > long_gap_threshold))
    else:
        median_dt = p95_dt = max_dt = rate_hz = float("nan")
        long_gap_threshold = float("nan")
        long_gap_count = 0

    duplicate_count = int(pd.Series(finite_t).duplicated().sum())
    out_of_order_count = int(
        np.count_nonzero(np.isfinite(adjacent) & (adjacent < 0))
    )

    return StreamTimingStats(
        sample_count=len(frame),
        valid_timestamp_count=int(finite_t.size),
        start_s=start,
        end_s=end,
        duration_s=duration,
        rate_hz=rate_hz,
        dt_median_s=median_dt,
        dt_p95_s=p95_dt,
        dt_max_s=max_dt,
        duplicate_timestamp_count=duplicate_count,
        out_of_order_count=out_of_order_count,
        nan_cell_count=int(np.isnan(values).sum()),
        nonfinite_cell_count=int((~np.isfinite(values)).sum()),
        long_gap_threshold_s=long_gap_threshold,
        long_gap_count=long_gap_count,
    )


def stream_timing_dict(frame: pd.DataFrame) -> dict[str, Any]:
    """Return timing statistics as a regular mapping."""

    return asdict(stream_timing_stats(frame))


def common_time_overlap(
    streams: Mapping[str, pd.DataFrame],
    *,
    names: Iterable[str] | None = None,
) -> tuple[float, float, float]:
    """Return start, end, and duration of the common valid time interval."""

    selected = list(streams) if names is None else list(names)
    if not selected:
        raise ValueError("at least one stream is required")
    starts: list[float] = []
    ends: list[float] = []
    for name in selected:
        stats = stream_timing_stats(streams[name])
        if not np.isfinite(stats.start_s) or not np.isfinite(stats.end_s):
            return float("nan"), float("nan"), 0.0
        starts.append(stats.start_s)
        ends.append(stats.end_s)
    start = max(starts)
    end = min(ends)
    return start, end, max(0.0, end - start)


def quaternion_norms(frame: pd.DataFrame) -> np.ndarray:
    """Return quaternion norms for finite pose rows."""

    columns = [
        "quaternion_w",
        "quaternion_x",
        "quaternion_y",
        "quaternion_z",
    ]
    return np.linalg.norm(frame[columns].to_numpy(dtype=float), axis=1)


def read_manual_annotations(path: str | Path) -> pd.DataFrame:
    """Read and validate the user's manual candidate-interval annotations."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"ADVIO annotation file not found: {source}")
    frame = pd.read_csv(source)
    missing = [
        column for column in REQUIRED_ANNOTATION_COLUMNS if column not in frame
    ]
    if missing:
        raise AdvioFormatError(
            f"Annotation file is missing columns: {', '.join(missing)}"
        )
    for column in ("sequence_id", "start_s", "end_s"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    required_values = ["sequence_id", "start_s", "end_s", "manual_label"]
    if frame["segment_id"].duplicated().any():
        raise AdvioFormatError("Annotation segment_id values must be unique")
    if frame[required_values].isna().any().any():
        raise AdvioFormatError("Annotation keys, bounds, and labels cannot be NaN")
    if (frame["end_s"] <= frame["start_s"]).any():
        raise AdvioFormatError("Every annotation must have end_s > start_s")
    unknown = sorted(set(frame["manual_label"]) - ALLOWED_MANUAL_LABELS)
    if unknown:
        raise AdvioFormatError(f"Unsupported manual labels: {', '.join(unknown)}")
    if ((frame["sequence_id"] % 1) != 0).any():
        raise AdvioFormatError("Annotation sequence_id values must be integers")
    frame["sequence_id"] = frame["sequence_id"].astype(int)
    return frame


def source_file_metadata(paths: AdvioSequencePaths) -> dict[str, Any]:
    """Record source-relative names and sizes without hashing large videos."""

    metadata: dict[str, Any] = {}
    for name, path in paths.source_files().items():
        if path is None:
            metadata[name] = None
        else:
            metadata[name] = {
                "relative_path": str(path.relative_to(paths.sequence_dir)),
                "size_bytes": path.stat().st_size,
            }
    return metadata

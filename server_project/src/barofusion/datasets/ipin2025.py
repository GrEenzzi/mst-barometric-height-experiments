"""Strict, target-blind readers for IPIN 2025 Competition Track 3."""

from __future__ import annotations

import hashlib
import math
import re
import stat
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd

DATASET_ID = "ipin2025-track3"
ZENODO_RECORD_ID = "17087349"
ZENODO_DOI = "10.5281/zenodo.17087349"
ARCHIVE_NAME = "2025_IPIN_Competition_Track03.zip"
ARCHIVE_SIZE_BYTES = 148_299_059
ARCHIVE_MD5 = "e2d7c6101e9565d857abf228d52c93f4"
PRESSURE_RAW_UNIT = "mbar"
PRESSURE_MBAR_TO_PA = 100.0

TRAINING_PATTERN = re.compile(
    r"IPIN2025_T3_TrainingTrial(?P<trial>\d+)(?P<fixed>FIXED)?_"
    r"session(?P<session>\d+)_(?P<device>SA52|SG24)\.txt$"
)
OTHER_PATTERN = re.compile(
    r"IPIN2025_T3_(?P<split>Testing|Scoring)Trial(?P<trial>\d+)"
    r"(?P<suffix>sorted)?\.txt$"
)

SENSOR_SCHEMAS: dict[str, tuple[str, ...]] = {
    "ACCE": ("application_timestamp_s", "sensor_timestamp_s", "x", "y", "z", "accuracy"),
    "GYRO": ("application_timestamp_s", "sensor_timestamp_s", "x", "y", "z", "accuracy"),
    "MAGN": ("application_timestamp_s", "sensor_timestamp_s", "x", "y", "z", "accuracy"),
    "PRES": ("application_timestamp_s", "sensor_timestamp_s", "pressure_mbar", "accuracy"),
}


class IPIN2025FormatError(ValueError):
    """Raised when the official archive or logfile violates its contract."""


@dataclass(frozen=True)
class LogIdentity:
    """Stable identifiers inferred from official filenames only."""

    split: str
    trial_id: str
    session_id: str
    device_id: str
    collection_run_id: str


@dataclass
class LogAudit:
    """Target-blind audit payload for one official logfile."""

    identity: LogIdentity
    source_path: Path
    header: dict[str, str]
    sensor_rows: dict[str, list[tuple[float, ...]]]
    references: list[dict[str, float | int]]
    sensor_counts: Counter[str]


def file_hash(path: str | Path, algorithm: str = "sha256") -> str:
    """Hash a file without loading it into memory."""

    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_official_archive(path: str | Path) -> dict[str, str | int | bool]:
    """Require the exact Zenodo size and MD5 before extraction."""

    archive = Path(path)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    size = archive.stat().st_size
    md5 = file_hash(archive, "md5")
    sha256 = file_hash(archive, "sha256")
    valid = size == ARCHIVE_SIZE_BYTES and md5 == ARCHIVE_MD5
    if not valid:
        raise IPIN2025FormatError(
            "Official IPIN archive integrity failure: "
            f"size={size} expected={ARCHIVE_SIZE_BYTES}, "
            f"md5={md5} expected={ARCHIVE_MD5}"
        )
    return {"size_bytes": size, "md5": md5, "sha256": sha256, "valid": True}


def _safe_member_destination(root: Path, member: ZipInfo) -> Path:
    name = PurePosixPath(member.filename)
    if name.is_absolute() or ".." in name.parts:
        raise IPIN2025FormatError(f"Unsafe ZIP member path: {member.filename}")
    unix_mode = member.external_attr >> 16
    if stat.S_ISLNK(unix_mode):
        raise IPIN2025FormatError(f"ZIP symlink is not allowed: {member.filename}")
    destination = (root / Path(*name.parts)).resolve(strict=False)
    resolved_root = root.resolve(strict=False)
    if destination != resolved_root and resolved_root not in destination.parents:
        raise IPIN2025FormatError(f"ZIP member escapes destination: {member.filename}")
    return destination


def validate_zip_members(path: str | Path, destination: str | Path) -> list[ZipInfo]:
    """Validate every member before any extraction occurs."""

    root = Path(destination)
    with ZipFile(path) as archive:
        members = archive.infolist()
        for member in members:
            _safe_member_destination(root, member)
    return members


def safe_extract_zip(path: str | Path, destination: str | Path) -> Path:
    """Extract only after a complete path-traversal and symlink check."""

    root = Path(destination)
    members = validate_zip_members(path, root)
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        archive.extractall(root, members=members)
    return root


def pressure_mbar_to_pa(values: Iterable[float]) -> np.ndarray:
    """Convert official PRES mbar values to SI Pa."""

    return np.asarray(list(values), dtype=np.float64) * PRESSURE_MBAR_TO_PA


def parse_log_identity(path: str | Path) -> LogIdentity:
    """Parse official trial/session/device identifiers without guessing."""

    name = Path(path).name
    training = TRAINING_PATTERN.fullmatch(name)
    if training:
        trial = training.group("trial")
        session = training.group("session")
        return LogIdentity(
            split="training",
            trial_id=f"training-{trial}",
            session_id=f"session-{session}",
            device_id=training.group("device"),
            collection_run_id=f"training-{trial}-session-{session}",
        )
    other = OTHER_PATTERN.fullmatch(name)
    if other:
        split = other.group("split").lower()
        trial = other.group("trial")
        return LogIdentity(
            split=split,
            trial_id=f"{split}-{trial}",
            session_id="official-stream",
            device_id="from-log-header",
            collection_run_id=f"{split}-{trial}",
        )
    raise IPIN2025FormatError(f"Unrecognized official logfile name: {name}")


def discover_logfiles(root: str | Path) -> list[Path]:
    """Recursively enumerate official logfiles in deterministic order."""

    paths = sorted(
        path
        for path in Path(root).rglob("IPIN2025_T3_*.txt")
        if any("Logfiles" in part for part in path.parts)
    )
    if not paths:
        raise IPIN2025FormatError(f"No official IPIN 2025 logfiles below {root}")
    return paths


def _header_pair(line: str) -> tuple[str, str] | None:
    body = line.lstrip("%").strip()
    if ":" not in body:
        return None
    key, value = body.split(":", 1)
    key = key.strip().lower().replace(" ", "_")
    value = value.strip()
    return (key, value) if key and value else None


def _float_fields(fields: list[str], count: int, source: Path, line_number: int) -> tuple[float, ...]:
    if len(fields) < count + 1:
        raise IPIN2025FormatError(
            f"Short {fields[0]} row at {source}:{line_number}: {len(fields)} fields"
        )
    try:
        values = tuple(float(item.strip()) for item in fields[1 : count + 1])
    except ValueError as exc:
        raise IPIN2025FormatError(
            f"Non-numeric {fields[0]} row at {source}:{line_number}"
        ) from exc
    if not all(math.isfinite(value) for value in values):
        raise IPIN2025FormatError(
            f"Non-finite {fields[0]} row at {source}:{line_number}"
        )
    return values


def audit_logfile(path: str | Path) -> LogAudit:
    """Read pressure/IMU timing and floor references without deriving height."""

    source = Path(path)
    identity = parse_log_identity(source)
    header: dict[str, str] = {}
    rows: dict[str, list[tuple[float, ...]]] = defaultdict(list)
    references: list[dict[str, float | int]] = []
    counts: Counter[str] = Counter()
    with source.open("r", encoding="utf-8-sig", errors="strict") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("%"):
                pair = _header_pair(line)
                if pair:
                    header[pair[0]] = pair[1]
                continue
            fields = [item.strip() for item in line.split(";")]
            kind = fields[0]
            counts[kind] += 1
            if kind in SENSOR_SCHEMAS:
                rows[kind].append(
                    _float_fields(fields, len(SENSOR_SCHEMAS[kind]), source, line_number)
                )
            elif kind == "POSI":
                values = _float_fields(fields, 6, source, line_number)
                references.append(
                    {
                        "timestamp_s": values[0],
                        "reference_id": int(values[1]),
                        "latitude_deg": values[2],
                        "longitude_deg": values[3],
                        "floor_id": int(values[4]),
                        "building_id": int(values[5]),
                    }
                )
    if "PRES" not in rows:
        raise IPIN2025FormatError(f"No raw PRES stream in {source}")
    return LogAudit(identity, source, header, dict(rows), references, counts)


def timestamp_statistics(values: Iterable[float]) -> dict[str, float | int | bool]:
    """Summarize a raw clock without sorting or repairing it."""

    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {
            "sample_count": 0,
            "start_s": math.nan,
            "end_s": math.nan,
            "duration_s": math.nan,
            "median_rate_hz": math.nan,
            "dt_median_s": math.nan,
            "dt_p95_s": math.nan,
            "dt_max_s": math.nan,
            "duplicate_count": 0,
            "rollback_count": 0,
            "long_gap_count": 0,
            "monotonic_non_decreasing": True,
        }
    delta = np.diff(array)
    positive = delta[delta > 0]
    median = float(np.median(positive)) if positive.size else math.nan
    return {
        "sample_count": int(array.size),
        "start_s": float(array[0]),
        "end_s": float(array[-1]),
        "duration_s": float(array[-1] - array[0]),
        "median_rate_hz": float(1.0 / median) if median > 0 else math.nan,
        "dt_median_s": median,
        "dt_p95_s": float(np.percentile(positive, 95)) if positive.size else math.nan,
        "dt_max_s": float(positive.max()) if positive.size else math.nan,
        "duplicate_count": int(np.count_nonzero(delta == 0)),
        "rollback_count": int(np.count_nonzero(delta < 0)),
        "long_gap_count": int(np.count_nonzero(delta > max(5.0, 10.0 * median)))
        if positive.size
        else 0,
        "monotonic_non_decreasing": bool(np.all(delta >= 0)),
    }


def reference_time_compatible(audit: LogAudit) -> bool:
    """Check POSI timestamps against the common application clock."""

    if not audit.references:
        return False
    pressure = audit.sensor_rows["PRES"]
    start = min(row[0] for row in pressure)
    end = max(row[0] for row in pressure)
    return all(start <= float(row["timestamp_s"]) <= end for row in audit.references)


def has_metric_vertical_reference(columns: Iterable[str]) -> bool:
    """Floor identifiers are categorically forbidden as metric height."""

    lowered = {str(column).lower() for column in columns}
    return bool(lowered & {"z_m", "elevation_m", "height_m", "altitude_m"})


def assess_eligibility(
    *,
    raw_pressure_available: bool,
    raw_pressure_timestamps_available: bool,
    native_event_stream_available: bool,
    metric_vertical_reference_available: bool,
    reference_timebase_compatible: bool,
    independent_cross_floor_runs: int,
    valid_non_overlapping_metric_intervals: int,
    license_allows_research: bool,
) -> tuple[str, list[str]]:
    """Apply the preregistered gate exactly, without softening failures."""

    reasons: list[str] = []
    if not raw_pressure_available:
        reasons.append("no_raw_pressure")
    if not raw_pressure_timestamps_available:
        reasons.append("no_pressure_timestamp")
    if not native_event_stream_available:
        reasons.append("pressure_irreversibly_resampled")
    if not metric_vertical_reference_available:
        reasons.append("no_trustworthy_metric_vertical_reference")
    if not reference_timebase_compatible:
        reasons.append("reference_pressure_timebase_incompatible")
    if independent_cross_floor_runs < 2:
        reasons.append("fewer_than_two_independent_cross_floor_runs")
    if valid_non_overlapping_metric_intervals < 10:
        reasons.append("fewer_than_ten_metric_intervals")
    if not license_allows_research:
        reasons.append("license_not_eligible")
    if reasons:
        return "Not Eligible", reasons
    if independent_cross_floor_runs >= 3 and valid_non_overlapping_metric_intervals >= 20:
        return "Full Eligible", []
    return "Limited Eligible", []


def require_model_stage(verdict: str) -> None:
    """Hard stop that prevents inference after a failed Stage A gate."""

    if verdict not in {"Full Eligible", "Limited Eligible"}:
        raise RuntimeError(
            "IPIN 2025 Stage B/model evaluation is forbidden because "
            f"Stage A verdict is {verdict!r}"
        )

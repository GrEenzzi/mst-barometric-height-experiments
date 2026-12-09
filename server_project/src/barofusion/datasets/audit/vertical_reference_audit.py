"""Strict inventories for possible metric vertical references."""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.io import loadmat, whosmat


FORBIDDEN_REFERENCE_NAMES = {
    "floor",
    "floor_id",
    "floorid",
    "floor_name",
    "stairs_up",
    "stairs_down",
    "activity",
    "barometric_altitude",
    "pressure_altitude",
}

METRIC_VERTICAL_NAMES = {
    "z",
    "z_m",
    "h",
    "height_m",
    "elevation_m",
    "altitude_m",
}


def has_metric_vertical_field(columns: Iterable[str]) -> bool:
    normalized = {str(item).strip().lower() for item in columns}
    if normalized & FORBIDDEN_REFERENCE_NAMES and not normalized & METRIC_VERTICAL_NAMES:
        return False
    return bool(normalized & METRIC_VERTICAL_NAMES)


def floor_or_activity_to_height(*_: object, **__: object) -> float:
    raise ValueError("Floor IDs and activity labels cannot be converted to metric height")


def barometer_altitude_is_reference(source: str) -> bool:
    if any(term in source.lower() for term in ("barometer", "pressure", "barometric")):
        return False
    return False


def indoor_phone_gnss_is_reference(*_: object, **__: object) -> bool:
    """Ordinary deep-indoor handset GNSS altitude is never accepted as GT."""

    return False


def posi_frame_is_ground_truth(*_: object, **__: object) -> bool:
    """A device POSI output is not an independent reference by its label alone."""

    return False


def audit_kml(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    root = ET.parse(source).getroot()
    altitude_modes = [
        (element.text or "").strip()
        for element in root.iter()
        if element.tag.endswith("altitudeMode")
    ]
    coordinates: list[tuple[float, float, float]] = []
    for element in root.iter():
        if not element.tag.endswith("coordinates") or not element.text:
            continue
        for token in re.split(r"\s+", element.text.strip()):
            parts = token.split(",")
            if len(parts) >= 3:
                coordinates.append(tuple(float(value) for value in parts[:3]))
    altitude = np.asarray([row[2] for row in coordinates], dtype=np.float64)
    clamp = any(mode.lower() == "clamptoground" for mode in altitude_modes)
    all_zero = bool(len(altitude) == 0 or np.allclose(altitude, 0.0))
    return {
        "source_file": str(source),
        "reference_type": "KML",
        "coordinate_count": len(coordinates),
        "altitude_modes": ";".join(altitude_modes) or "unspecified",
        "clamp_to_ground": clamp,
        "z_min": float(altitude.min()) if len(altitude) else np.nan,
        "z_max": float(altitude.max()) if len(altitude) else np.nan,
        "unique_z": int(len(np.unique(altitude))) if len(altitude) else 0,
        "z_constant": bool(len(altitude) and np.allclose(altitude, altitude[0])),
        "z_zero_filled": all_zero,
        "metric_z_candidate": bool(len(altitude) and not clamp and not all_zero),
        "reference_independence": "unknown",
    }


def audit_mat(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        variables = whosmat(source)
        payload = loadmat(source, squeeze_me=True, struct_as_record=False)
    except (NotImplementedError, ValueError) as exc:
        return [{"source_file": str(source), "error": str(exc), "format": "v7.3_or_unknown"}]
    def numeric_row(name: str, value: np.ndarray, dtype: str) -> dict[str, Any]:
        finite = value[np.isfinite(value)]
        tail = name.split(".")[-1].lower()
        return {
            "source_file": str(source),
            "variable": name,
            "shape": "x".join(str(item) for item in value.shape),
            "dtype": dtype,
            "min": float(finite.min()) if finite.size else np.nan,
            "max": float(finite.max()) if finite.size else np.nan,
            "unique_values": int(len(np.unique(finite))) if finite.size < 1_000_000 else -1,
            "metric_z_candidate": tail in METRIC_VERTICAL_NAMES,
            "coordinate_triplet_candidate": bool(value.ndim == 2 and value.shape[-1] == 3),
        }

    def struct_rows(prefix: str, value: object) -> list[dict[str, Any]]:
        nested: list[dict[str, Any]] = []
        for field in getattr(value, "_fieldnames", []) or []:
            field_value = getattr(value, field)
            array = np.asarray(field_value)
            name = f"{prefix}.{field}"
            if np.issubdtype(array.dtype, np.number):
                nested.append(numeric_row(name, array, str(array.dtype)))
            elif getattr(field_value, "_fieldnames", None):
                nested.extend(struct_rows(name, field_value))
        return nested

    for name, shape, dtype in variables:
        value = payload.get(name)
        row: dict[str, Any] = {
            "source_file": str(source),
            "variable": name,
            "shape": "x".join(str(item) for item in shape),
            "dtype": dtype,
        }
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            row = numeric_row(name, value, dtype)
        elif getattr(value, "_fieldnames", None):
            row["struct_fields"] = ";".join(value._fieldnames)
        rows.append(row)
        if getattr(value, "_fieldnames", None):
            rows.extend(struct_rows(name, value))
    return rows


def audit_delimited(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    sample = source.read_text(encoding="utf-8-sig", errors="replace")[:65536]
    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    rows = list(csv.reader(sample.splitlines(), dialect))
    first = rows[0] if rows else []

    def is_number(value: str) -> bool:
        try:
            float(value)
        except ValueError:
            return False
        return True

    has_header = bool(first and not all(is_number(value.strip()) for value in first))
    columns = first if has_header else [f"unnamed_column_{index + 1}" for index in range(len(first))]
    data = rows[1:] if has_header else rows
    numeric = np.asarray(
        [[float(value.strip()) for value in row] for row in data if len(row) == len(columns)],
        dtype=np.float64,
    ) if data and columns else np.empty((0, len(columns)), dtype=np.float64)
    return {
        "source_file": str(source),
        "reference_type": source.suffix.lower().lstrip("."),
        "has_header": has_header,
        "field_count": len(columns),
        "columns": ";".join(columns),
        "sample_row": ";".join(first) if first else "",
        "sampled_row_count": int(len(numeric)),
        "timestamp_min": float(numeric[:, 0].min()) if numeric.size else np.nan,
        "timestamp_max": float(numeric[:, 0].max()) if numeric.size else np.nan,
        "metric_z_candidate": has_metric_vertical_field(columns),
    }

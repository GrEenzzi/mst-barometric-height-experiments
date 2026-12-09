#!/usr/bin/env python3
"""Archive-level, audit-only inspection of one downloaded IPIN Track 4 candidate."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from pypdf import PdfReader

from barofusion.datasets.audit.eligibility import (
    CandidateEvidence,
    IndependenceLevel,
    evaluate_eligibility,
)
from barofusion.datasets.audit.pressure_audit import pressure_statistics
from barofusion.datasets.audit.reference_provenance import assess_reference_independence
from barofusion.datasets.audit.timebase_audit import assess_timebase
from barofusion.datasets.audit.vertical_reference_audit import (
    audit_delimited,
    audit_kml,
    audit_mat,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("candidate_id")
    result.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/audits/phase11_6_candidate_datasets.yaml",
    )
    result.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs")
    return result


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def append_dataset_rows(rows: list[dict[str, Any]], path: Path, dataset_id: str) -> None:
    existing = pd.read_csv(path).to_dict("records") if path.is_file() else []
    existing = [row for row in existing if row.get("dataset_id") != dataset_id]
    write_csv(existing + rows, path)


def document_texts(raw_root: Path, audit_root: Path) -> list[dict[str, Any]]:
    target = audit_root / "document_text"
    target.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for source in sorted(raw_root.rglob("*")):
        if not source.is_file() or source.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        if "Logfiles" in source.parts or source.stat().st_size > 10_000_000:
            continue
        if "Supplementary Materials" in source.parts:
            continue
        if source.suffix.lower() == ".pdf" and not any(
            token in source.name.lower() for token in ("callforcompetition", "technical", "annex")
        ):
            continue
        destination = target / f"{len(rows):04d}_{source.stem}.txt"
        if source.suffix.lower() == ".pdf":
            try:
                reader = PdfReader(source)
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
                destination.write_text(text, encoding="utf-8")
                status = 0
            except Exception as exc:
                text = f"PDF extraction error: {exc}"
                destination.write_text(text, encoding="utf-8")
                status = 1
        else:
            text = source.read_text(encoding="utf-8-sig", errors="replace")
            destination.write_text(text)
            status = 0
        rows.append(
            {
                "source_file": str(source.relative_to(raw_root)),
                "extracted_text": str(destination),
                "status": status,
                "characters": len(text),
                "pressure_mentions": len(re.findall(r"pressure|\bPRES\b", text, re.I)),
                "altitude_mentions": len(re.findall(r"altitude|elevation|height|\bz\b", text, re.I)),
                "reference_mentions": len(re.findall(r"ground truth|reference trajectory|survey", text, re.I)),
            }
        )
    return rows


def archive_inventory(raw_root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(item for item in raw_root.rglob("*") if item.is_file()):
        rows.append(
            {
                "relative_path": path.relative_to(raw_root).as_posix(),
                "extension": path.suffix.lower() or "none",
                "size_bytes": path.stat().st_size,
            }
        )
    return rows


def _numeric_columns(rows: list[list[str]]) -> dict[int, np.ndarray]:
    width = max(len(row) for row in rows)
    result: dict[int, np.ndarray] = {}
    for column in range(1, width):
        values: list[float] = []
        valid = True
        for row in rows:
            if column >= len(row):
                valid = False
                break
            try:
                values.append(float(row[column].strip()))
            except ValueError:
                valid = False
                break
        if valid:
            result[column] = np.asarray(values, dtype=np.float64)
    return result


def infer_pressure_columns(rows: list[list[str]]) -> tuple[int, int, str, str]:
    columns = _numeric_columns(rows)
    pressure: list[tuple[int, str]] = []
    timestamps: list[int] = []
    for index, values in columns.items():
        finite = values[np.isfinite(values)]
        if not len(finite):
            continue
        median = float(np.median(finite))
        if 800.0 <= median <= 1200.0:
            pressure.append((index, "mbar"))
        elif 80_000.0 <= median <= 120_000.0:
            pressure.append((index, "Pa"))
        delta = np.diff(values)
        if len(delta) and np.all(delta >= 0) and np.count_nonzero(delta > 0) >= 0.9 * len(delta):
            timestamps.append(index)
    if not pressure:
        raise ValueError("Could not identify raw pressure column")
    pressure_index, unit = pressure[-1]
    time_candidates = [index for index in timestamps if index != pressure_index]
    if not time_candidates:
        raise ValueError("Could not identify native pressure timestamp column")
    timestamp_index = time_candidates[0]
    timestamp_type = "application_or_common_log_time" if timestamp_index == 1 else "sensor_time"
    return timestamp_index, pressure_index, unit, timestamp_type


def audit_pressure_log(path: Path, dataset_id: str, raw_root: Path) -> dict[str, Any] | None:
    pressure_rows: list[list[str]] = []
    headers: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for raw in stream:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("%") and ":" in line:
                key, value = line.lstrip("%").split(":", 1)
                headers[key.strip().lower()] = value.strip()
                continue
            delimiter = ";" if ";" in line else ","
            fields = [item.strip() for item in line.split(delimiter)]
            if fields and fields[0].upper() == "PRES":
                pressure_rows.append(fields)
    if len(pressure_rows) < 2:
        return None
    timestamp_index, pressure_index, unit, timestamp_type = infer_pressure_columns(pressure_rows)
    time = [float(row[timestamp_index]) for row in pressure_rows]
    pressure = [float(row[pressure_index]) for row in pressure_rows]
    scale = 100.0 if unit == "mbar" else 1.0
    stats = pressure_statistics(time, pressure, raw_unit=unit, canonical_scale_to_pa=scale)
    relative = path.relative_to(raw_root).as_posix()
    identity = path.stem
    stats.update(
        dataset_id=dataset_id,
        trial_id=identity,
        run_id=identity,
        device_id=headers.get("model", headers.get("device", "unknown")),
        source_file=relative,
        timestamp_field_name=f"column_{timestamp_index}",
        pressure_field_name=f"column_{pressure_index}",
        timestamp_type=timestamp_type,
        whether_resampled=False,
    )
    return stats


def vertical_inventory(raw_root: Path, dataset_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(item for item in raw_root.rglob("*") if item.is_file()):
        suffix = path.suffix.lower()
        relative = path.relative_to(raw_root).as_posix()
        lower = relative.lower()
        is_gt_path = "/gt/" in f"/{lower}" or path.stem.lower().startswith("gt")
        if not (
            is_gt_path
            or any(token in lower for token in ("ground", "truth", "evaluation", "kml", "reference"))
        ):
            continue
        if suffix == ".kml":
            row = audit_kml(path)
            row.update(dataset_id=dataset_id, source_file=relative)
            rows.append(row)
        elif suffix == ".mat":
            for row in audit_mat(path):
                row.update(dataset_id=dataset_id, source_file=relative, reference_type="MAT")
                rows.append(row)
        elif suffix in {".csv", ".txt"}:
            try:
                row = audit_delimited(path)
            except (csv.Error, UnicodeError, StopIteration):
                continue
            row.update(dataset_id=dataset_id, source_file=relative)
            rows.append(row)
    return rows


def combined_docs_text(document_rows: list[dict[str, Any]]) -> str:
    parts = []
    for row in document_rows:
        path = Path(row["extracted_text"])
        if path.is_file():
            parts.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def categorical_cross_floor_files(raw_root: Path) -> set[str]:
    """Inventory cross-floor GT files without ever converting floor ID to height."""

    result: set[str] = set()
    for source in sorted(raw_root.rglob("*.csv")):
        relative = source.relative_to(raw_root).as_posix()
        lower = relative.lower()
        if "/gt/" not in f"/{lower}" or "track4" not in source.name.lower():
            continue
        floors: list[int] = []
        with source.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            for row in csv.reader(stream):
                # The official 2022 annex defines fields as time, lon, lat,
                # categorical floor number, point index.  The floor is used
                # only to establish cross-floor motion, never as metric z.
                if len(row) != 5:
                    continue
                try:
                    floors.append(int(float(row[3])))
                except ValueError:
                    continue
        if floors and max(floors) > min(floors):
            result.add(relative)
    return result


def main() -> int:
    arguments = parser().parse_args()
    config = yaml.safe_load(arguments.config.read_text())
    candidate = next(
        item for item in config["candidates"] if item["id"] == arguments.candidate_id
    )
    if candidate["kind"] != "ipin_track4":
        raise ValueError("This auditor is restricted to IPIN Track 4")
    candidate_root = Path(config["candidate_root"]) / candidate["id"]
    raw_root = candidate_root / "raw"
    if not raw_root.is_dir():
        raise FileNotFoundError(raw_root)
    audit_root = candidate_root / "audit"
    audit_root.mkdir(parents=True, exist_ok=True)

    files = archive_inventory(raw_root)
    write_csv(files, audit_root / "archive_file_manifest.csv")
    extension_counts = Counter(row["extension"] for row in files)
    (audit_root / "extension_counts.json").write_text(
        json.dumps(extension_counts, indent=2, sort_keys=True)
    )
    documents = document_texts(raw_root, audit_root)
    write_csv(documents, audit_root / "document_inventory.csv")

    pressure_rows = []
    for path in sorted(raw_root.rglob(f"IPIN*_T4_*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".csv"}:
            try:
                row = audit_pressure_log(path, candidate["id"], raw_root)
            except ValueError as exc:
                (audit_root / "pressure_parse_errors.log").open("a").write(f"{path}: {exc}\n")
                continue
            if row is not None:
                pressure_rows.append(row)
    write_csv(pressure_rows, audit_root / "pressure_streams.csv")
    append_dataset_rows(
        pressure_rows,
        arguments.output_root / "audits/phase11_6_pressure_streams.csv",
        candidate["id"],
    )

    vertical_rows = vertical_inventory(raw_root, candidate["id"])
    write_csv(vertical_rows, audit_root / "vertical_references.csv")
    append_dataset_rows(
        vertical_rows,
        arguments.output_root / "audits/phase11_6_vertical_references.csv",
        candidate["id"],
    )

    docs_text = combined_docs_text(documents)
    provenance = assess_reference_independence(
        docs_text[:200_000], evidence_source="official archive documentation"
    )
    provenance_row = {"dataset_id": candidate["id"], **asdict(provenance)}
    provenance_row["independence"] = provenance.independence.value
    provenance_row["official_description"] = (
        "Official annex describes a reference solution and publishes GT files, but the "
        "metric GT.h source, vertical accuracy, algorithm, and exclusion of evaluated PRES "
        "are not documented."
        if candidate["id"] in {"ipin2024_track4", "ipin2023_track4"}
        else "Official annex describes a reference solution, but published GT fields are "
        "timestamp, longitude, latitude, categorical floor and index; no metric z is provided."
    )
    append_dataset_rows(
        [provenance_row],
        arguments.output_root / "audits/phase11_6_reference_provenance.csv",
        candidate["id"],
    )

    pressure_start = min((float(row["start_timestamp"]) for row in pressure_rows), default=math.nan)
    pressure_end = max((float(row["end_timestamp"]) for row in pressure_rows), default=math.nan)
    gt_time_rows = [
        row
        for row in vertical_rows
        if str(row.get("variable", "")).lower().endswith(".time")
    ]
    delimited_gt_time_rows = [
        row
        for row in vertical_rows
        if row.get("reference_type") in {"csv", "txt"}
        and pd.notna(row.get("timestamp_min"))
        and pd.notna(row.get("timestamp_max"))
        and "/gt/" in f"/{str(row.get('source_file', '')).lower()}"
    ]
    time_ranges_overlap = bool(
        (gt_time_rows or delimited_gt_time_rows)
        and pressure_rows
        and any(
            float(row.get("max", -math.inf)) >= pressure_start
            and float(row.get("min", math.inf)) <= pressure_end
            for row in gt_time_rows
        )
    )
    if not time_ranges_overlap and pressure_rows:
        time_ranges_overlap = any(
            float(row.get("timestamp_max", -math.inf)) >= pressure_start
            and float(row.get("timestamp_min", math.inf)) <= pressure_end
            for row in delimited_gt_time_rows
        )
    common_gps_tow_documented = "GPS Time of Week" in docs_text
    timebase = assess_timebase(
        "same_log_common_timestamp"
        if time_ranges_overlap and common_gps_tow_documented
        else None,
        "Official annex defines PRES/POSI in GPS Time of Week; dense GT.time ranges overlap trial logs"
        if time_ranges_overlap and common_gps_tow_documented
        else "Official clock mapping for the dense vertical candidate was not established",
    )
    timebase_rows = []
    for pressure_row in pressure_rows:
        trial_id = str(pressure_row["trial_id"])
        lacks_public_trial_reference = (
            "testing" in trial_id.lower()
            and candidate["id"] in {"ipin2023_track4", "ipin2022_track4"}
        )
        trial_timebase = (
            assess_timebase(
                None,
                "Official archive does not publish a separate evaluation reference for this testing trial",
            )
            if lacks_public_trial_reference
            else timebase
        )
        timebase_rows.append(
            {
                "dataset_id": candidate["id"],
                "trial_id": trial_id,
                **asdict(trial_timebase),
            }
        )
    append_dataset_rows(
        timebase_rows,
        arguments.output_root / "audits/phase11_6_timebase_compatibility.csv",
        candidate["id"],
    )

    metric_candidate = any(bool(row.get("metric_z_candidate")) for row in vertical_rows)
    cross_floor_files = {
        str(row.get("source_file"))
        for row in vertical_rows
        if str(row.get("variable", "")).lower().endswith(".floor")
        and float(row.get("max", 0)) > float(row.get("min", 0))
    }
    cross_floor_files.update(categorical_cross_floor_files(raw_root))
    rates = [float(row["median_event_rate_hz"]) for row in pressure_rows]
    evidence = CandidateEvidence(
        dataset_id=candidate["id"],
        raw_pressure=bool(pressure_rows),
        raw_pressure_timestamp=bool(pressure_rows),
        pressure_unit_known=bool(pressure_rows),
        native_event_stream=bool(pressure_rows),
        metric_vertical_reference=None if metric_candidate else False,
        reference_independence=provenance.independence,
        timebase_compatible=timebase.compatible,
        independent_runs=len(cross_floor_files),
        nonoverlap_nonzero_intervals=0,
        independent_scenes=(
            1 if candidate["id"] == "ipin2022_track4" and cross_floor_files
            else 2 if len(cross_floor_files) >= 2
            else len(cross_floor_files)
        ),
        event_rate_analyzable=(
            len({round(rate, 3) for rate in rates}) > 1 or float(np.median(rates)) > 2.0
            if rates
            else False
        ),
        license_allows_research=True,
        cross_floor_motion=bool(cross_floor_files),
    )
    result = evaluate_eligibility(evidence)
    summary = result.as_row()
    summary.update(
        archive_file_count=len(files),
        pressure_log_count=len(pressure_rows),
        vertical_inventory_rows=len(vertical_rows),
        extension_counts=json.dumps(extension_counts, sort_keys=True),
    )
    (audit_root / "candidate_evidence.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str)
    )
    append_dataset_rows(
        [summary],
        arguments.output_root / "audits/phase11_6_candidate_archive_evidence.csv",
        candidate["id"],
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

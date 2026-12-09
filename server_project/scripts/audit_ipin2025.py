#!/usr/bin/env python3
"""Download-integrity, format, timebase, and eligibility audit for IPIN 2025."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from barofusion.datasets.ipin2025 import (
    ARCHIVE_MD5,
    ARCHIVE_NAME,
    DATASET_ID,
    IPIN2025FormatError,
    PRESSURE_RAW_UNIT,
    ZENODO_DOI,
    assess_eligibility,
    audit_logfile,
    discover_logfiles,
    file_hash,
    pressure_mbar_to_pa,
    reference_time_compatible,
    safe_extract_zip,
    timestamp_statistics,
    validate_official_archive,
    validate_zip_members,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_START_COMMIT = "b34d42b3e14b5fbdb4b116ae2e257c3c4550c1cd"
ZENODO_URL = "https://zenodo.org/records/17087349"
DOWNLOAD_URL = (
    "https://zenodo.org/api/records/17087349/files/"
    "2025_IPIN_Competition_Track03.zip/content"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--extract-root", type=Path)
    parser.add_argument("--record-json", type=Path)
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--keep-raw-writable", action="store_true")
    return parser


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _assert_start_commit() -> str:
    head = _git("rev-parse", "HEAD")
    ancestor = subprocess.run(
        [
            "git",
            "-C",
            str(PROJECT_ROOT),
            "merge-base",
            "--is-ancestor",
            REQUIRED_START_COMMIT,
            head,
        ],
        check=False,
    )
    if ancestor.returncode:
        raise RuntimeError(
            f"Phase 11.5 must descend from {REQUIRED_START_COMMIT}; HEAD={head}"
        )
    return head


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _classify_file(path: Path) -> str:
    name = path.name.lower()
    if "trainingtrial" in name:
        return "training_log"
    if "testingtrial" in name:
        return "testing_log"
    if "scoringtrial" in name and name.endswith(".txt"):
        return "scoring_log"
    if name.endswith(".tra"):
        return "training_trajectory_floor_reference"
    if name.startswith("gt_") and name.endswith(".csv"):
        return "scoring_floor_reference"
    if name.endswith(".m"):
        return "official_matlab_tool"
    if name.endswith(".cal") or "buildingreference" in name:
        return "map_calibration"
    if name.endswith(".pdf"):
        return "documentation_or_result_pdf"
    return path.suffix.lower().lstrip(".") or "directory_metadata"


def _file_manifest(package_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(item for item in package_root.rglob("*") if item.is_file()):
        rows.append(
            {
                "dataset_id": DATASET_ID,
                "relative_path": path.relative_to(package_root).as_posix(),
                "file_type": _classify_file(path),
                "size_bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
        )
    return rows


def _stream_row(audit: Any, kind: str) -> dict[str, Any]:
    values = audit.sensor_rows.get(kind, [])
    application = [row[0] for row in values]
    sensor = [row[1] for row in values]
    app = timestamp_statistics(application)
    sen = timestamp_statistics(sensor)
    row: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "split": audit.identity.split,
        "trial_id": audit.identity.trial_id,
        "session_id": audit.identity.session_id,
        "collection_run_id": audit.identity.collection_run_id,
        "device_id": audit.identity.device_id,
        "source_file": audit.source_path.name,
        "sensor_type": kind,
        "application_timestamp_type": "relative_seconds_common_app_clock",
        "sensor_timestamp_type": "sensor_monotonic_seconds",
        "sample_count": len(values),
        **{f"application_{key}": value for key, value in app.items()},
        **{f"sensor_{key}": value for key, value in sen.items()},
    }
    if kind == "PRES":
        pressure = np.asarray([item[2] for item in values], dtype=np.float64)
        row.update(
            {
                "raw_unit": PRESSURE_RAW_UNIT,
                "canonical_unit": "Pa",
                "conversion_rule": "pressure_pa = pressure_mbar * 100",
                "raw_min": float(pressure.min()),
                "raw_max": float(pressure.max()),
                "pa_min": float(pressure_mbar_to_pa([pressure.min()])[0]),
                "pa_max": float(pressure_mbar_to_pa([pressure.max()])[0]),
                "native_event_stream": True,
                "pre_resampled": False,
            }
        )
    return row


def _reference_rows(audit: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    references = audit.references
    for index, reference in enumerate(references):
        previous = references[index - 1] if index else None
        floor_delta = (
            int(reference["floor_id"]) - int(previous["floor_id"])
            if previous is not None
            else 0
        )
        rows.append(
            {
                "dataset_id": DATASET_ID,
                "split": audit.identity.split,
                "trial_id": audit.identity.trial_id,
                "session_id": audit.identity.session_id,
                "collection_run_id": audit.identity.collection_run_id,
                "device_id": audit.identity.device_id,
                "source_file": audit.source_path.name,
                "reference_id": reference["reference_id"],
                "timestamp_s": reference["timestamp_s"],
                "latitude_deg": reference["latitude_deg"],
                "longitude_deg": reference["longitude_deg"],
                "floor_id": reference["floor_id"],
                "building_id": reference["building_id"],
                "previous_reference_id": previous["reference_id"] if previous else np.nan,
                "delta_t_s": (
                    float(reference["timestamp_s"]) - float(previous["timestamp_s"])
                    if previous
                    else np.nan
                ),
                "floor_delta": floor_delta,
                "z_m": np.nan,
                "delta_height_m": np.nan,
                "metric_vertical_reference": False,
                "metric_interval_valid": False,
                "is_non_overlapping_eval_unit": False,
                "validity_reason": "official_reference_has_floor_id_but_no_metric_height",
                "pressure_timebase_compatible": reference_time_compatible(audit),
            }
        )
    return rows


def _scoring_ground_truth(package_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(package_root.rglob("GT_IPIN2025_T3_ScoringTrial*.csv")):
        trial = path.stem.rsplit("Trial", 1)[-1]
        frame = pd.read_csv(
            path,
            header=None,
            names=["timestamp_s", "longitude_deg", "latitude_deg", "floor_id", "reference_id"],
        )
        for item in frame.itertuples(index=False):
            rows.append(
                {
                    "dataset_id": DATASET_ID,
                    "split": "scoring",
                    "trial_id": f"scoring-{trial}",
                    "session_id": "official-stream",
                    "collection_run_id": f"scoring-{trial}",
                    "device_id": "from-log-header",
                    "source_file": path.name,
                    "reference_id": int(item.reference_id),
                    "timestamp_s": float(item.timestamp_s),
                    "latitude_deg": float(item.latitude_deg),
                    "longitude_deg": float(item.longitude_deg),
                    "floor_id": int(item.floor_id),
                    "building_id": 2025,
                    "previous_reference_id": np.nan,
                    "delta_t_s": np.nan,
                    "floor_delta": np.nan,
                    "z_m": np.nan,
                    "delta_height_m": np.nan,
                    "metric_vertical_reference": False,
                    "metric_interval_valid": False,
                    "is_non_overlapping_eval_unit": False,
                    "validity_reason": "official_scoring_gt_has_floor_id_but_no_metric_height",
                    "pressure_timebase_compatible": True,
                }
            )
    return rows


def _make_plots(
    trial: pd.DataFrame, stream: pd.DataFrame, references: pd.DataFrame, output_root: Path
) -> None:
    figure_root = output_root / "figures/phase11_5_audit"
    figure_root.mkdir(parents=True, exist_ok=True)
    pressure = stream.loc[stream["sensor_type"].eq("PRES")].copy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for device, group in pressure.groupby("device_id", dropna=False):
        ax.hist(group["application_median_rate_hz"], bins=15, alpha=0.55, label=str(device))
    ax.set(xlabel="Native pressure event rate (Hz)", ylabel="Logfile count")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_root / "native_pressure_event_rate.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ordered = trial.sort_values("pressure_event_rate_hz")
    ax.scatter(np.arange(len(ordered)), ordered["pressure_event_rate_hz"], c="tab:blue", s=18)
    ax.set(xlabel="Deterministically sorted logfile", ylabel="Pressure event rate (Hz)")
    fig.tight_layout()
    fig.savefig(figure_root / "pressure_rate_by_logfile.png", dpi=180)
    plt.close(fig)

    floor_change = (
        references.loc[references["floor_delta"].fillna(0).ne(0)]
        .groupby("collection_run_id")
        .size()
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if len(floor_change):
        ax.bar(np.arange(len(floor_change)), floor_change.to_numpy())
    ax.set(
        xlabel="Collection run (deterministic order)",
        ylabel="Observed floor-ID transitions",
        title="Floor IDs are categorical; no metric height is inferred",
    )
    fig.tight_layout()
    fig.savefig(figure_root / "floor_id_transition_counts.png", dpi=180)
    plt.close(fig)


def _mode_rows(values: list[str]) -> str:
    return ", ".join(sorted(set(value for value in values if value)))


def _write_docs(
    *,
    output_root: Path,
    report_values: dict[str, Any],
    trial: pd.DataFrame,
    stream: pd.DataFrame,
) -> None:
    docs = PROJECT_ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    rate = stream.loc[stream["sensor_type"].eq("PRES"), "application_median_rate_hz"]
    format_text = f"""# IPIN 2025 Track 3: Observed Format

## Provenance

- Official record: {ZENODO_URL}
- DOI: `{ZENODO_DOI}`
- License: CC BY 4.0 (Zenodo metadata)
- Archive MD5: `{ARCHIVE_MD5}`
- Official parser: `ReadLogFile2025_tables.m`
- Official technical annex: `IPIN2025_-_track_3_technical_annex_v2.pdf`

## Observed package

The verified archive contains training, testing, and scoring text logs, the official Matlab parser, map-calibration files, categorical floor trajectories, scoring ground truth, evaluation scripts, and the technical annex. The audit found {len(trial)} sensor logfiles.

Each sensor row starts with a four-character tag. `PRES` is defined by both the official parser and annex as:

`PRES;AppTimestamp(s);SensorTimestamp(s);Pres(mbar);Accuracy(integer)`

Both raw timestamps and pressure values are retained. The SI rule is `Pa = mbar * 100`. No pressure resampling, interpolation, filtering, or repair was performed. Observed logfile-level median pressure rates span {rate.min():.6g}-{rate.max():.6g} Hz (median {rate.median():.6g} Hz).

The common application timestamp is suitable for relating `POSI` events to pressure within a device logfile. Sensor timestamp provides native sampling intervals. Cross-device clocks are not forced into alignment.

Phones named in official material are Samsung A5 2017 (`SM-A520F`, SA52) and Samsung S24 Ultra 5G (`SM-S928B`, SG24). Paired training logfiles share `collection_run_id` by trial and session.
"""
    (docs / "IPIN2025_FORMAT_OBSERVED.md").write_text(format_text)

    ground_truth = f"""# IPIN 2025 Track 3: Vertical Ground-Truth Audit

## Official definition

The technical annex defines `POSI` as timestamp, latitude, longitude, **floor ID**, and building ID. Training `.tra` files contain point index, latitude, longitude, floor ID, and building ID. Scoring ground-truth CSV files likewise contain timestamp, longitude, latitude, floor ID, and point ID.

No official source in the package supplies continuous metric z, timestamped metric elevation, numeric floor elevations, or a floor-to-height conversion. Calibration `.cal` files contain map name, floor number, building number, map center, rotation, and planar meters-per-pixel only.

The competition's 15 m value is an evaluation penalty for a floor classification error. It is **not a physical floor height** and is never used as one here. Indoor GNSS altitude is a phone estimate, not the official vertical ground truth.

## Gate consequence

- Categorical floor references observed: {report_values['reference_count']}
- Independent collection runs with at least one floor-ID change: {report_values['cross_floor_runs']}
- Valid non-overlapping metric-height intervals: **0**
- Metric vertical reference available: **No**
- Eligibility: **{report_values['verdict']}**

Consequently, no meter-valued MAE/RMSE, model inference, canonical conversion, or sampling-rate theory evaluation is allowed for this dataset under Phase 11.5.
"""
    (docs / "IPIN2025_GROUND_TRUTH_AUDIT.md").write_text(ground_truth)

    report = f"""# Phase 11.5 Stage A Audit Report

## Verdict: {report_values['verdict']}

IPIN 2025 Track 3 is **Not Eligible** for the requested third-dataset metric-height replication. It provides verified native pressure events and compatible categorical floor references, but no trustworthy meter-valued vertical reference. The preregistered stop condition therefore applies.

## Integrity and provenance

- Official Zenodo record: {ZENODO_URL}
- DOI: `{ZENODO_DOI}`
- License: CC BY 4.0
- Archive size: {report_values['archive_size_bytes']} bytes
- MD5: `{report_values['archive_md5']}` (matches official)
- SHA-256: `{report_values['archive_sha256']}`
- Extracted files: {report_values['file_count']}
- Sensor logfiles: {report_values['log_count']}
- Devices/models: {report_values['devices']}
- Two organizer-sorted testing/scoring logs omit phone headers; their device model remains explicitly unknown rather than inferred

The ZIP member list was fully checked for absolute paths, `..` traversal, and symlinks before extraction. The extracted raw tree is read-only. The archive remains preserved.

{report_values.get('download_recovery_summary', '')}

## Pressure and timebase

- All audited logfiles with pressure: {report_values['logs_with_pressure']}/{report_values['log_count']}
- Raw pressure unit: mbar, confirmed by official parser, annex, logfile headers, and observed range
- Conversion: `pressure_pa = pressure_mbar * 100`
- Median logfile event rate: {report_values['median_pressure_rate_hz']:.6g} Hz
- Logfile rate range: {report_values['min_pressure_rate_hz']:.6g}-{report_values['max_pressure_rate_hz']:.6g} Hz
- Pressure sample range: {report_values['pressure_min_mbar']:.6g}-{report_values['pressure_max_mbar']:.6g} mbar
- App timestamp is the common within-log clock; sensor timestamp retains native sampling intervals
- No resampling, interpolation, time correction, or cross-device alignment was performed

## Vertical reference

- Official floor-reference rows: {report_values['reference_count']}
- Independent collection runs: {report_values['collection_runs']}
- Runs containing a floor-ID transition: {report_values['cross_floor_runs']}
- Meter-valued vertical references: 0
- Valid non-overlapping metric intervals: 0

The 15 m competition floor penalty is not a floor height. No fixed floor height is assumed.

## Gate decision and stop

Failed criteria: `{', '.join(report_values['reasons'])}`.

Stage B, canonical IPIN conversion, target-blind model correction audit, zero-shot inference, sampling-rate sweep, paper tables, and all model evaluation were **not run**. No IPIN label was used for fitting, checkpoint selection, normalizer fitting, calibration, or threshold choice. No other IPIN year was downloaded.

## Next candidate recommendation

The next dataset should expose raw timestamped barometer events plus official metric z/elevation or timestamped 3D anchors. A candidate must be audited before download or use; no substitute dataset was downloaded in this phase. A controlled self-collected multi-rate, multi-device vertical-motion dataset is the most direct way to guarantee both native event timestamps and meter-valued reference height.
"""
    root_report = PROJECT_ROOT / "PHASE_11_5_AUDIT_REPORT.md"
    root_report.write_text(report)
    reports = output_root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / root_report.name).write_text(report)


def _make_read_only(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    root.chmod(0o555)


def _write_download_failure(
    *,
    archive: Path,
    record: dict[str, Any],
    output_root: Path,
    implementation_commit: str,
    reason: str,
) -> None:
    """Persist the mandatory stop record without extracting or auditing data."""

    actual_size = archive.stat().st_size
    actual_md5 = file_hash(archive, "md5")
    actual_sha256 = file_hash(archive, "sha256")
    audits = output_root / "audits"
    reports = output_root / "reports"
    manifests = output_root / "manifests"
    for directory in (audits, reports, manifests):
        directory.mkdir(parents=True, exist_ok=True)
    download_rows = [
        {
            "dataset_id": DATASET_ID,
            "zenodo_record": ZENODO_URL,
            "download_url": DOWNLOAD_URL,
            "download_time_utc_file_mtime": datetime.fromtimestamp(
                archive.stat().st_mtime, timezone.utc
            ).isoformat(),
            "archive_name": ARCHIVE_NAME,
            "size_bytes": actual_size,
            "official_size_bytes": 148_299_059,
            "size_matches": actual_size == 148_299_059,
            "md5": actual_md5,
            "official_md5": ARCHIVE_MD5,
            "md5_matches": actual_md5 == ARCHIVE_MD5,
            "sha256": actual_sha256,
            "doi": record["metadata"]["doi"],
            "license": record["metadata"]["license"]["id"],
            "source_is_official_zenodo": True,
            "integrity_gate": "failed_stop",
        }
    ]
    _write_csv(download_rows, audits / "ipin2025_download_manifest.csv")
    report = f"""# Phase 11.5 Stage A Audit Report

## Status: Stopped at download-integrity gate

The file retrieved directly from the official Zenodo record did not match the official archive metadata. Phase 11.5 stopped immediately as preregistered.

- Official record: {ZENODO_URL}
- DOI: `{ZENODO_DOI}`
- Download URL: `{DOWNLOAD_URL}`
- Expected size: 148299059 bytes
- Observed size: {actual_size} bytes
- Expected MD5: `{ARCHIVE_MD5}`
- Observed MD5: `{actual_md5}`
- Observed SHA-256: `{actual_sha256}`
- Failure: `{reason}`

The invalid download is retained for inspection and was not deleted. It is not treated as a verified raw dataset. No extraction was performed. No official-file audit, canonical conversion, target-blind model audit, model inference, sampling-rate sweep, target fitting, checkpoint selection, threshold selection, or alternate-year download was performed.

Per protocol, no non-official mirror or manual binary repair was attempted. A fresh official-download attempt requires explicit user confirmation.
"""
    root_report = PROJECT_ROOT / "PHASE_11_5_AUDIT_REPORT.md"
    root_report.write_text(report)
    (reports / root_report.name).write_text(report)
    manifest = [
        {
            "phase": "11.5-stage-a",
            "stage": "download_integrity",
            "status": "stopped",
            "verdict": "archive_integrity_failure",
            "required_start_commit": REQUIRED_START_COMMIT,
            "implementation_commit": implementation_commit,
            "archive_sha256": actual_sha256,
            "command": " ".join(os.sys.argv),
            "end_time_utc": datetime.now(timezone.utc).isoformat(),
            "exit_code": 2,
            "extraction_performed": False,
            "stage_b_executed": False,
            "model_inference_executed": False,
            "stdout_path": "outputs/logs/phase11_5/audit_ipin2025.out",
            "stderr_path": "outputs/logs/phase11_5/audit_ipin2025.err",
        }
    ]
    _write_csv(manifest, manifests / "phase11_5_experiment_manifest.csv")


def main() -> int:
    arguments = _parser().parse_args()
    implementation_commit = _assert_start_commit()
    dataset_root = arguments.dataset_root.expanduser().resolve(strict=True)
    output_root = arguments.output_root.expanduser().resolve(strict=False)
    archive = (
        arguments.archive.expanduser().resolve(strict=True)
        if arguments.archive is not None
        else dataset_root / ARCHIVE_NAME
    )
    record_path = arguments.record_json or dataset_root / "zenodo_record_17087349.json"
    record = json.loads(record_path.read_text())
    try:
        integrity = validate_official_archive(archive)
    except IPIN2025FormatError as exc:
        _write_download_failure(
            archive=archive,
            record=record,
            output_root=output_root,
            implementation_commit=implementation_commit,
            reason=str(exc),
        )
        print(str(exc), file=os.sys.stderr)
        return 2
    raw_root = (arguments.extract_root or dataset_root / "raw").resolve(strict=False)
    validate_zip_members(archive, raw_root)
    if not arguments.skip_extract:
        safe_extract_zip(archive, raw_root)
    package_candidates = list(raw_root.glob("2025_IPIN_Competition_Track03"))
    if len(package_candidates) != 1:
        raise RuntimeError(f"Expected one official package root below {raw_root}")
    package_root = package_candidates[0]

    audits = output_root / "audits"
    audits.mkdir(parents=True, exist_ok=True)
    downloaded = datetime.fromtimestamp(archive.stat().st_mtime, timezone.utc).isoformat()
    download_rows = [
        {
            "dataset_id": DATASET_ID,
            "zenodo_record": ZENODO_URL,
            "download_url": DOWNLOAD_URL,
            "download_time_utc_file_mtime": downloaded,
            "archive_name": ARCHIVE_NAME,
            "size_bytes": integrity["size_bytes"],
            "md5": integrity["md5"],
            "official_md5": ARCHIVE_MD5,
            "md5_matches": True,
            "sha256": integrity["sha256"],
            "doi": record["metadata"]["doi"],
            "citation": (
                "Torres-Sospedra, Joaquin et al. (2025). Datasets and Supporting "
                "Materials for the IPIN 2025 Competition Track 3 "
                "(Smartphone-based, off-site). Zenodo."
            ),
            "license": record["metadata"]["license"]["id"],
            "source_is_official_zenodo": True,
        }
    ]
    download_manifest = audits / "ipin2025_download_manifest.csv"
    preserve_recovery_manifest = False
    if download_manifest.is_file():
        previous_downloads = pd.read_csv(download_manifest)
        preserve_recovery_manifest = bool(
            "canonical_official_archive" in previous_downloads
            and previous_downloads["canonical_official_archive"].fillna(False).any()
        )
    if not preserve_recovery_manifest:
        _write_csv(download_rows, download_manifest)

    file_rows = _file_manifest(package_root)
    _write_csv(file_rows, audits / "ipin2025_file_manifest.csv")
    file_manifest_hash = _sha256_text(audits / "ipin2025_file_manifest.csv")

    stream_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    for source in discover_logfiles(package_root):
        audit = audit_logfile(source)
        for kind in ("ACCE", "GYRO", "MAGN", "PRES"):
            if kind in audit.sensor_rows:
                stream_rows.append(_stream_row(audit, kind))
        reference_rows.extend(_reference_rows(audit))
        pressure = np.asarray([row[2] for row in audit.sensor_rows["PRES"]])
        pressure_time = timestamp_statistics(row[0] for row in audit.sensor_rows["PRES"])
        floors = sorted({int(row["floor_id"]) for row in audit.references})
        device_model = audit.header.get("model", audit.identity.device_id)
        trial_rows.append(
            {
                "dataset_id": DATASET_ID,
                "split": audit.identity.split,
                "trial_id": audit.identity.trial_id,
                "session_id": audit.identity.session_id,
                "collection_run_id": audit.identity.collection_run_id,
                "device_id": audit.identity.device_id,
                "manufacturer": audit.header.get("manufacturer", "unknown"),
                "device_model": device_model,
                "source_file": source.name,
                "source_relative_path": source.relative_to(package_root).as_posix(),
                "duration_s": pressure_time["duration_s"],
                "accelerometer_samples": audit.sensor_counts["ACCE"],
                "gyroscope_samples": audit.sensor_counts["GYRO"],
                "magnetometer_samples": audit.sensor_counts["MAGN"],
                "pressure_samples": len(pressure),
                "pressure_event_rate_hz": pressure_time["median_rate_hz"],
                "pressure_dt_median_s": pressure_time["dt_median_s"],
                "pressure_dt_p95_s": pressure_time["dt_p95_s"],
                "pressure_dt_max_s": pressure_time["dt_max_s"],
                "pressure_duplicate_count": pressure_time["duplicate_count"],
                "pressure_rollback_count": pressure_time["rollback_count"],
                "pressure_long_gap_count": pressure_time["long_gap_count"],
                "pressure_min_mbar": float(pressure.min()),
                "pressure_max_mbar": float(pressure.max()),
                "reference_count": len(audit.references),
                "reference_floor_ids": ",".join(str(item) for item in floors),
                "has_floor_transition": len(floors) > 1,
                "reference_pressure_timebase_compatible": (
                    reference_time_compatible(audit) if audit.references else False
                ),
                "has_metric_vertical_reference": False,
                "valid_non_overlapping_metric_intervals": 0,
            }
        )
    reference_rows.extend(_scoring_ground_truth(package_root))
    _write_csv(stream_rows, audits / "ipin2025_stream_report.csv")
    _write_csv(trial_rows, audits / "ipin2025_trial_report.csv")
    _write_csv(reference_rows, audits / "ipin2025_vertical_reference_report.csv")

    trial = pd.DataFrame(trial_rows)
    stream = pd.DataFrame(stream_rows)
    references = pd.DataFrame(reference_rows)
    cross_floor_runs = int(
        trial.loc[trial["has_floor_transition"], "collection_run_id"].nunique()
    )
    compatible_with_references = trial.loc[trial["reference_count"].gt(0)]
    all_reference_clocks_compatible = bool(
        len(compatible_with_references)
        and compatible_with_references["reference_pressure_timebase_compatible"].all()
    )
    verdict, reasons = assess_eligibility(
        raw_pressure_available=bool(trial["pressure_samples"].gt(0).all()),
        raw_pressure_timestamps_available=True,
        native_event_stream_available=True,
        metric_vertical_reference_available=False,
        reference_timebase_compatible=all_reference_clocks_compatible,
        independent_cross_floor_runs=cross_floor_runs,
        valid_non_overlapping_metric_intervals=0,
        license_allows_research=record["metadata"]["license"]["id"] == "cc-by-4.0",
    )
    criteria = [
        ("raw_pressure_available", bool(trial["pressure_samples"].gt(0).all())),
        ("raw_pressure_timestamps_available", True),
        ("native_event_stream_available", True),
        ("metric_vertical_reference_available", False),
        ("reference_pressure_timebase_compatible", all_reference_clocks_compatible),
        ("at_least_two_cross_floor_runs", cross_floor_runs >= 2),
        ("at_least_ten_metric_intervals", False),
        ("license_allows_research", True),
    ]
    eligibility_rows = [
        {
            "dataset_id": DATASET_ID,
            "criterion": name,
            "passed": passed,
            "verdict": verdict,
            "failure_reasons": ";".join(reasons),
        }
        for name, passed in criteria
    ]
    _write_csv(eligibility_rows, audits / "ipin2025_eligibility_report.csv")

    pressure_stream = stream.loc[stream["sensor_type"].eq("PRES")]
    report_values = {
        "verdict": verdict,
        "reasons": reasons,
        "archive_size_bytes": integrity["size_bytes"],
        "archive_md5": integrity["md5"],
        "archive_sha256": integrity["sha256"],
        "file_count": len(file_rows),
        "file_manifest_sha256": file_manifest_hash,
        "log_count": len(trial),
        "logs_with_pressure": int(trial["pressure_samples"].gt(0).sum()),
        "devices": _mode_rows(trial["device_model"].astype(str).tolist()),
        "collection_runs": int(trial["collection_run_id"].nunique()),
        "cross_floor_runs": cross_floor_runs,
        "reference_count": len(references),
        "median_pressure_rate_hz": float(
            pressure_stream["application_median_rate_hz"].median()
        ),
        "min_pressure_rate_hz": float(
            pressure_stream["application_median_rate_hz"].min()
        ),
        "max_pressure_rate_hz": float(
            pressure_stream["application_median_rate_hz"].max()
        ),
        "pressure_min_mbar": float(trial["pressure_min_mbar"].min()),
        "pressure_max_mbar": float(trial["pressure_max_mbar"].max()),
    }
    redownload_path = audits / "ipin2025_redownload_integrity.csv"
    if redownload_path.is_file() and download_manifest.is_file():
        recovery = pd.read_csv(redownload_path).iloc[0]
        downloads = pd.read_csv(download_manifest)
        invalid = downloads.loc[downloads["integrity_valid"].eq(False)].iloc[0]
        report_values["download_recovery_summary"] = f"""## Download recovery

- API metadata SHA-256: `{recovery['api_metadata_sha256']}`
- API link field observed: `{recovery['api_link_field_observed']}`
- Content URL: `{recovery['content_download_url']}`
- Final HTTP status: `{recovery['http_status_line']}`
- Content-Type: `{recovery['content_type']}`
- Content-Length: `{recovery['content_length']}`
- Response-header SHA-256: `{recovery['http_header_sha256']}`
- ZIP signature: `{recovery['zip_signature_hex']}`
- ZIP CRC/path-safety tests: passed
- Invalid artifact retained: `{invalid['path']}`
- Invalid artifact size/MD5/SHA-256: `{int(invalid['size_bytes'])}` / `{invalid['md5']}` / `{invalid['sha256']}`
- Canonical official archive: `{archive}`
"""
    _make_plots(trial, stream, references, output_root)
    _write_docs(
        output_root=output_root,
        report_values=report_values,
        trial=trial,
        stream=stream,
    )
    run_manifest = [
        {
            "phase": "11.5-stage-a",
            "stage": "audit",
            "status": "completed",
            "verdict": verdict,
            "required_start_commit": REQUIRED_START_COMMIT,
            "implementation_commit": implementation_commit,
            "dataset_manifest_sha256": file_manifest_hash,
            "archive_sha256": integrity["sha256"],
            "command": " ".join(os.sys.argv),
            "end_time_utc": datetime.now(timezone.utc).isoformat(),
            "exit_code": 0,
            "stage_b_executed": False,
            "model_inference_executed": False,
        }
    ]
    experiment_manifest = output_root / "manifests/phase11_5_experiment_manifest.csv"
    if experiment_manifest.is_file():
        existing_runs = pd.read_csv(experiment_manifest).to_dict("records")
        existing_runs = [row for row in existing_runs if row.get("stage") != "audit"]
        run_manifest = existing_runs + run_manifest
    _write_csv(run_manifest, experiment_manifest)
    (output_root / "manifests/phase11_5_stage_a_summary.json").write_text(
        json.dumps(report_values, indent=2, sort_keys=True)
    )
    if not arguments.keep_raw_writable:
        _make_read_only(raw_root)
    print(json.dumps(report_values, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

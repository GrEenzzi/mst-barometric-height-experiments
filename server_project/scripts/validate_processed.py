#!/usr/bin/env python3
"""Aggregate and independently validate canonical Phase 3 processed data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from barofusion.datasets.canonical import (
    REQUIRED_METADATA_FIELDS,
    TABLE_REQUIRED_COLUMNS,
    git_state,
    sha256_file,
    validate_metadata,
)
from barofusion.utils.config import load_yaml_config, save_config_snapshot


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths-config", type=Path, default=Path("configs/paths.yaml")
    )
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--docs-manifest", type=Path)
    return parser


def _human_size(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    raise AssertionError


def _validation_row(
    *,
    dataset_id: str,
    sequence_id: str,
    check_name: str,
    passed: bool,
    expected: Any,
    observed: Any,
    details: str = "",
) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "sequence_id": sequence_id,
        "check_name": check_name,
        "passed": bool(passed),
        "expected": expected,
        "observed": observed,
        "details": details,
    }


def _load_reports(audit_root: Path, stem: str) -> tuple[pd.DataFrame, ...]:
    return (
        pd.read_csv(audit_root / f"processed_{stem}_sequence_report.csv"),
        pd.read_csv(audit_root / f"processed_{stem}_file_manifest.csv"),
        pd.read_csv(audit_root / f"processed_{stem}_validation_report.csv"),
    )


def _metadata_paths(processed_root: Path) -> list[Path]:
    return sorted(processed_root.glob("*/*/metadata.json"))


def _write_docs_manifest(
    path: Path,
    *,
    sequences: pd.DataFrame,
    files: pd.DataFrame,
    processed_size: int,
    raw_unique_size: int,
    git: dict[str, Any],
) -> None:
    table_summary = (
        files.groupby("table_name", dropna=False)
        .agg(
            file_count=("relative_path", "size"),
            row_count=("row_count", "sum"),
            size_bytes=("size_bytes", "sum"),
        )
        .reset_index()
    )
    lines = [
        "# Processed Data Manifest",
        "",
        "This is the deterministic Phase 3 canonical-data manifest. Machine-",
        "specific paths remain in the ignored path configuration and output CSVs.",
        "No model, pseudo-label, final split, pressure resampling, or Phase 4",
        "artifact is included.",
        "",
        "## Summary",
        "",
        "- Processing code commit: recorded in every sequence metadata file and",
        "  the ignored processed manifest",
        f"- ADVIO device sequences: {int((sequences['dataset_id'] == 'ADVIO').sum())}",
        f"- PerfLoc AS4/AS5 device sequences: {int((sequences['dataset_id'] != 'ADVIO').sum())}",
        f"- Canonical files: {len(files)}",
        f"- Total processed size: {_human_size(processed_size)} ({processed_size:,} bytes)",
        f"- Unique consumed raw-source size: {_human_size(raw_unique_size)} ({raw_unique_size:,} bytes)",
        f"- Processed/raw ratio: {processed_size / raw_unique_size:.3f}",
        "- Compression: Parquet Zstandard; JSON metadata uncompressed",
        "- Seed count: 0",
        "",
        "## Table totals",
        "",
        "| Table | Files | Rows | Size |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in table_summary.itertuples(index=False):
        lines.append(
            f"| `{row.table_name}` | {int(row.file_count):,} | "
            f"{int(row.row_count):,} | {_human_size(int(row.size_bytes))} |"
        )
    lines.extend(
        [
            "",
            "## Authoritative machine-readable manifests",
            "",
            "- `outputs/audits/processed_sequence_report.csv`",
            "- `outputs/audits/processed_file_manifest.csv`",
            "- `outputs/audits/processed_validation_report.csv`",
            "- `outputs/audits/processed_manifest.json`",
            "",
            "Every file row records its sequence, table, row/column count, byte",
            "size, compression, and SHA-256. Every sequence metadata file records",
            "the hashes of the raw files actually consumed.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_yaml_config(args.paths_config)
    processed_root = (
        args.processed_root or Path(config["processed_root"])
    ).resolve(strict=True)
    output_root = (
        args.output_root or Path(config["output_root"])
    ).resolve(strict=False)
    audit_root = output_root / "audits"
    audit_root.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(
        config, audit_root / "phase3_validation_paths_config_snapshot.yaml"
    )
    advio_sequence, advio_files, advio_validation = _load_reports(
        audit_root, "advio"
    )
    perfloc_sequence, perfloc_files, perfloc_validation = _load_reports(
        audit_root, "perfloc"
    )
    sequences = pd.concat(
        [advio_sequence, perfloc_sequence], ignore_index=True, sort=False
    )
    files = pd.concat([advio_files, perfloc_files], ignore_index=True, sort=False)
    validations = pd.concat(
        [advio_validation, perfloc_validation], ignore_index=True, sort=False
    )
    extra: list[dict[str, Any]] = []

    expected_sequences = {"ADVIO": 23, "perfloc": 10}
    observed_advio = int((sequences["dataset_id"] == "ADVIO").sum())
    observed_perfloc = len(sequences) - observed_advio
    extra.append(
        _validation_row(
            dataset_id="ALL",
            sequence_id="ALL",
            check_name="processed_sequence_counts",
            passed=(observed_advio == 23 and observed_perfloc == 10),
            expected=json.dumps(expected_sequences, sort_keys=True),
            observed=json.dumps(
                {"ADVIO": observed_advio, "perfloc": observed_perfloc},
                sort_keys=True,
            ),
        )
    )

    metadata_payloads: dict[str, dict[str, Any]] = {}
    unique_sources: dict[str, int] = {}
    for metadata_path in _metadata_paths(processed_root):
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        validate_metadata(metadata)
        missing = sorted(set(REQUIRED_METADATA_FIELDS) - set(metadata))
        if missing:
            raise ValueError(f"Metadata missing fields: {metadata_path}: {missing}")
        metadata_payloads[metadata["sequence_id"]] = metadata
        for source in metadata["source_file_manifest"].values():
            unique_sources[source["sha256"]] = int(source["size_bytes"])
        extra.append(
            _validation_row(
                dataset_id=metadata["dataset_id"],
                sequence_id=metadata["sequence_id"],
                check_name="metadata_schema_and_coordinate_determinant",
                passed=True,
                expected="required fields; det=+1; quaternion order=wxyz",
                observed=(
                    f"fields={len(metadata)};det={metadata['transform_determinant']}"
                ),
            )
        )

    if len(metadata_payloads) != 33:
        raise ValueError(f"Expected 33 metadata files, found {len(metadata_payloads)}")

    file_failures = 0
    for row in files.itertuples(index=False):
        dataset_key = "advio" if row.dataset_id == "ADVIO" else "perfloc"
        path = processed_root / dataset_key / row.sequence_id / row.relative_path
        passed = (
            path.is_file()
            and path.stat().st_size == int(row.size_bytes)
            and sha256_file(path) == row.sha256
        )
        file_failures += not passed
    extra.append(
        _validation_row(
            dataset_id="ALL",
            sequence_id="ALL",
            check_name="processed_file_size_and_sha256_manifest",
            passed=file_failures == 0,
            expected="all file hashes and sizes match",
            observed=f"failures={file_failures};files={len(files)}",
        )
    )

    smoke_sequences = [
        "advio-01",
        next(
            value
            for value in sequences.loc[
                sequences["scenario_id"] == "AS4", "sequence_id"
            ]
        ),
        next(
            value
            for value in sequences.loc[
                sequences["scenario_id"] == "AS5", "sequence_id"
            ]
        ),
    ]
    for sequence_id in smoke_sequences:
        sequence_file_rows = files.loc[
            (files["sequence_id"] == sequence_id)
            & (files["table_name"] != "metadata")
        ]
        dataset_id = str(sequence_file_rows.iloc[0]["dataset_id"])
        dataset_key = "advio" if dataset_id == "ADVIO" else "perfloc"
        failures: list[str] = []
        for row in sequence_file_rows.itertuples(index=False):
            path = processed_root / dataset_key / sequence_id / row.relative_path
            parquet_file = pq.ParquetFile(path)
            if parquet_file.metadata.num_rows != int(row.row_count):
                failures.append(f"{row.table_name}:row_count")
            missing = sorted(
                set(TABLE_REQUIRED_COLUMNS[row.table_name])
                - set(parquet_file.schema_arrow.names)
            )
            if missing:
                failures.append(f"{row.table_name}:columns={missing}")
            table = pq.read_table(
                path, columns=list(TABLE_REQUIRED_COLUMNS[row.table_name])
            )
            if table.num_rows != int(row.row_count):
                failures.append(f"{row.table_name}:round_trip")
        extra.append(
            _validation_row(
                dataset_id=dataset_id,
                sequence_id=sequence_id,
                check_name="real_data_parquet_round_trip_smoke",
                passed=not failures,
                expected="row counts and required columns preserved",
                observed="pass" if not failures else ";".join(failures),
            )
        )

    oneplus = [
        metadata
        for metadata in metadata_payloads.values()
        if metadata["device_id"] == "OnePlus_ONE_A2001_OnePlus"
    ]
    oneplus_pass = len(oneplus) == 2 and all(
        not metadata["has_barometer"]
        and not metadata["table_inventory"]["barometer"]["present"]
        for metadata in oneplus
    )
    extra.append(
        _validation_row(
            dataset_id="perfloc",
            sequence_id="OnePlus_AS4_AS5",
            check_name="oneplus_no_pseudo_pressure_table",
            passed=oneplus_pass,
            expected="2 sequences; has_barometer=false; no table",
            observed=f"sequences={len(oneplus)}",
        )
    )
    nexus_anomalies = int(
        perfloc_sequence["pressure_anomaly_count"].fillna(0).sum()
    )
    extra.append(
        _validation_row(
            dataset_id="perfloc",
            sequence_id="AS4_Nexus",
            check_name="nexus_four_raw_anomaly_flags",
            passed=nexus_anomalies == 4,
            expected=4,
            observed=nexus_anomalies,
        )
    )
    events_total = int(advio_sequence["event_row_count"].sum())
    extra.append(
        _validation_row(
            dataset_id="ADVIO",
            sequence_id="ALL",
            check_name="candidate_annotation_count_and_status",
            passed=events_total == 121,
            expected="121 candidate QA rows; ground_truth=false",
            observed=events_total,
        )
    )
    advio23_vio = pd.read_parquet(
        processed_root / "advio" / "advio-23" / "vio.parquet",
        columns=["tracking_valid", "raw_y_m", "y_m", "z_m"],
    )
    extra.append(
        _validation_row(
            dataset_id="ADVIO",
            sequence_id="advio-23",
            check_name="advio23_raw_vio_retained_but_tracking_invalid",
            passed=(len(advio23_vio) > 0 and not advio23_vio["tracking_valid"].any()),
            expected="rows retained; all tracking_valid=false",
            observed=f"rows={len(advio23_vio)};valid={int(advio23_vio['tracking_valid'].sum())}",
        )
    )

    validations = pd.concat(
        [validations, pd.DataFrame(extra)], ignore_index=True, sort=False
    )
    passed_values = validations["passed"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    if passed_values.isna().any() or not bool(passed_values.all()):
        failed = validations.loc[~passed_values.fillna(False)]
        raise ValueError(f"Processed validations failed:\n{failed}")

    sequences.to_csv(audit_root / "processed_sequence_report.csv", index=False)
    files.to_csv(audit_root / "processed_file_manifest.csv", index=False)
    validations.to_csv(
        audit_root / "processed_validation_report.csv", index=False
    )
    processed_size = int(files["size_bytes"].sum())
    raw_unique_size = int(sum(unique_sources.values()))
    repository = Path(__file__).resolve().parents[1]
    git = git_state(repository)
    manifest = {
        "phase": 3,
        "canonical_schema": "barofusion_canonical_v1",
        "sequence_count": len(sequences),
        "advio_sequence_count": observed_advio,
        "perfloc_sequence_count": observed_perfloc,
        "file_count": len(files),
        "validation_count": len(validations),
        "validation_failure_count": 0,
        "processed_size_bytes": processed_size,
        "unique_consumed_raw_size_bytes": raw_unique_size,
        "processed_to_consumed_raw_ratio": processed_size / raw_unique_size,
        "table_row_counts": {
            str(key): int(value)
            for key, value in files.groupby("table_name")["row_count"].sum().items()
        },
        "git": git,
        "seed_count": 0,
        "model_training_performed": False,
        "pseudo_labels_generated": False,
        "final_split_frozen": False,
        "phase_4_started": False,
    }
    with (audit_root / "processed_manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if args.docs_manifest:
        _write_docs_manifest(
            args.docs_manifest,
            sequences=sequences,
            files=files,
            processed_size=processed_size,
            raw_unique_size=raw_unique_size,
            git=git,
        )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

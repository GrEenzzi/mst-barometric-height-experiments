#!/usr/bin/env python3
"""Build Phase-5 index-only supervision tables from canonical Parquet."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.preprocessing.baro_events import (
    build_advio_event_horizons,
    build_advio_time_horizons,
    build_baro_event_index,
    build_perfloc_anchor_supervision,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def source_signature(processed_root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    total = 0
    for dataset in ("advio", "perfloc"):
        for path in sorted(
            item for item in (processed_root / dataset).rglob("*") if item.is_file()
        ):
            relative = path.relative_to(processed_root).as_posix()
            file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            size = path.stat().st_size
            digest.update(f"{relative}\t{size}\t{file_digest}\n".encode())
            count += 1
            total += size
    return {"file_count": count, "total_bytes": total, "sha256": digest.hexdigest()}


def current_git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def hierarchical_sparse_weights(frame: pd.DataFrame) -> pd.Series:
    weight = pd.Series(0.0, index=frame.index)
    eligible = frame["eligible_for_sparse_training"].fillna(False)
    subset = frame.loc[eligible]
    scenario_count = max(1, subset["scenario_id"].nunique())
    for scenario, scenario_frame in subset.groupby("scenario_id"):
        run_count = max(1, scenario_frame["collection_run_id"].nunique())
        for run, run_frame in scenario_frame.groupby("collection_run_id"):
            device_count = max(1, run_frame["device_id"].nunique())
            for device, device_frame in run_frame.groupby("device_id"):
                per_row = 1.0 / (
                    scenario_count * run_count * device_count * len(device_frame)
                )
                weight.loc[device_frame.index] = per_row
    if weight.loc[eligible].sum() > 0:
        weight.loc[eligible] *= eligible.sum() / weight.loc[eligible].sum()
    return weight


def main() -> int:
    args = parse_args()
    machine = paths()
    processed_root = (args.processed_root or Path(machine["processed_root"])).resolve()
    output_root = (args.output_root or Path(machine["output_root"])).resolve()
    index_root = processed_root / "indexes"
    audit_root = output_root / "audits"
    index_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)
    before = source_signature(processed_root)

    event_frames = []
    event_horizon_frames = []
    time_horizon_frames = []
    sparse_frames = []
    eligibility_rows = []

    for sequence_dir in sorted((processed_root / "advio").iterdir()):
        metadata = json.loads((sequence_dir / "metadata.json").read_text())
        barometer = pd.read_parquet(sequence_dir / "barometer.parquet")
        imu = pd.read_parquet(sequence_dir / "imu.parquet")
        reference = pd.read_parquet(sequence_dir / "dense_reference.parquet")
        relative_path = sequence_dir.relative_to(processed_root).as_posix()
        events = build_baro_event_index(
            metadata,
            barometer,
            imu,
            sequence_relative_path=relative_path,
            dense_reference=reference,
        )
        event_frames.append(events)
        event_horizon_frames.append(build_advio_event_horizons(events))
        time_horizon_frames.append(build_advio_time_horizons(events))
        valid_count = int(events["event_training_valid"].sum())
        eligibility_rows.append(
            {
                "dataset_id": "ADVIO",
                "sequence_id": metadata["sequence_id"],
                "scenario_id": metadata["scenario_id"],
                "collection_run_id": metadata["collection_run_id"],
                "device_id": metadata["device_id"],
                "eligible_for_advio_dense_training": valid_count > 0,
                "eligible_for_perfloc_sparse_training": False,
                "eligible_for_zero_shot_test": bool(metadata["has_barometer"]),
                "eligible_for_nonoverlap_eval": False,
                "eligible_for_vio_fusion_later": bool(
                    metadata["has_vio"] and metadata["sequence_id"] != "advio-23"
                ),
                "valid_event_count": valid_count,
                "valid_adjacent_anchor_count": 0,
                "valid_nonoverlap_anchor_count": 0,
                "exclusion_reason": (
                    "ARKit_tracking_failure_excluded_from_main_vio_only"
                    if metadata["sequence_id"] == "advio-23"
                    else ""
                ),
            }
        )

    for sequence_dir in sorted((processed_root / "perfloc").iterdir()):
        metadata = json.loads((sequence_dir / "metadata.json").read_text())
        imu = pd.read_parquet(sequence_dir / "imu.parquet")
        barometer_path = sequence_dir / "barometer.parquet"
        barometer = pd.read_parquet(barometer_path) if barometer_path.exists() else None
        relative_path = sequence_dir.relative_to(processed_root).as_posix()
        if barometer is not None:
            events = build_baro_event_index(
                metadata,
                barometer,
                imu,
                sequence_relative_path=relative_path,
            )
            event_frames.append(events)
        anchors = pd.read_parquet(sequence_dir / "anchors.parquet")
        intervals = pd.read_parquet(sequence_dir / "anchor_intervals.parquet")
        sparse = build_perfloc_anchor_supervision(
            metadata,
            anchors,
            intervals,
            barometer,
            sequence_relative_path=relative_path,
        )
        sparse_frames.append(sparse)
        adjacent_count = int(
            (
                (sparse["interval_type"] == "adjacent_anchor_interval")
                & sparse["eligible_for_core_dataloader"]
            ).sum()
        )
        nonoverlap_count = int(
            (
                (sparse["interval_type"] == "non_overlapping_eval_interval")
                & sparse["eligible_for_core_dataloader"]
            ).sum()
        )
        eligibility_rows.append(
            {
                "dataset_id": "PerfLoc",
                "sequence_id": metadata["sequence_id"],
                "scenario_id": metadata["scenario_id"],
                "collection_run_id": metadata["collection_run_id"],
                "device_id": metadata["device_id"],
                "eligible_for_advio_dense_training": False,
                "eligible_for_perfloc_sparse_training": adjacent_count > 0,
                "eligible_for_zero_shot_test": bool(metadata["has_barometer"]),
                "eligible_for_nonoverlap_eval": nonoverlap_count > 0,
                "eligible_for_vio_fusion_later": False,
                "valid_event_count": len(barometer) - 1 if barometer is not None else 0,
                "valid_adjacent_anchor_count": adjacent_count,
                "valid_nonoverlap_anchor_count": nonoverlap_count,
                "exclusion_reason": (
                    "missing_barometer_core_exclusion_metadata_retained"
                    if not metadata["has_barometer"]
                    else ""
                ),
            }
        )

    events = pd.concat(event_frames, ignore_index=True)
    event_horizons = pd.concat(event_horizon_frames, ignore_index=True)
    time_horizons = pd.concat(time_horizon_frames, ignore_index=True)
    sparse = pd.concat(sparse_frames, ignore_index=True)
    sparse["sample_weight"] = hierarchical_sparse_weights(sparse)

    events.to_parquet(
        index_root / "baro_events.parquet", index=False, compression="zstd"
    )
    event_horizons.to_parquet(
        index_root / "advio_event_horizons.parquet",
        index=False,
        compression="zstd",
    )
    time_horizons.to_parquet(
        index_root / "advio_time_horizons.parquet",
        index=False,
        compression="zstd",
    )
    sparse.to_parquet(
        index_root / "perfloc_anchor_intervals.parquet",
        index=False,
        compression="zstd",
    )
    eligibility = pd.DataFrame(eligibility_rows)
    eligibility.to_csv(audit_root / "sample_eligibility.csv", index=False)

    manifest_rows = []
    for path in sorted(index_root.glob("*.parquet")):
        frame = pd.read_parquet(path)
        manifest_rows.append(
            {
                "path": str(path),
                "row_count": len(frame),
                "column_count": len(frame.columns),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    pd.DataFrame(manifest_rows).to_csv(
        audit_root / "phase5_index_manifest.csv", index=False
    )

    after = source_signature(processed_root)
    integrity = {"before": before, "after": after, "identical": before == after}
    (audit_root / "phase5_canonical_source_integrity.json").write_text(
        json.dumps(integrity, indent=2)
    )
    if not integrity["identical"]:
        raise RuntimeError("canonical sequence files changed while building indexes")

    summary = {
        "processing_code_commit": current_git_commit(),
        "paths_config_sha256": hashlib.sha256(
            (PROJECT_ROOT / "configs/paths.yaml").read_bytes()
        ).hexdigest(),
        "baro_event_rows": len(events),
        "advio_event_horizon_rows": len(event_horizons),
        "advio_time_horizon_rows": len(time_horizons),
        "perfloc_anchor_interval_rows": len(sparse),
        "oneplus_event_rows": int(
            events["device_id"].astype(str).str.contains("OnePlus").sum()
        ),
        "candidate_annotations_used": False,
        "physics_calibration_used": False,
        "canonical_sources_unchanged": True,
    }
    (audit_root / "phase5_index_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

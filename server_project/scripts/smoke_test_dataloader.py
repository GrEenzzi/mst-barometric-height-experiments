#!/usr/bin/env python3
"""CPU smoke test for all Phase-5 lazy asynchronous datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.datasets.samplers import GroupedSampler
from barofusion.datasets.sequence_dataset import (
    ADVIOEventSequenceDataset,
    ADVIOMultiHorizonDataset,
    PerfLocSparseAnchorDataset,
    collate_asynchronous_batch,
)
from barofusion.preprocessing.normalization import NormalizerState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def current_git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def inspect_two_batches(
    name: str, loader: DataLoader
) -> list[dict[str, Any]]:
    rows = []
    iterator = iter(loader)
    for batch_index in range(2):
        batch = next(iterator)
        tensor_keys = [
            "imu_values",
            "imu_mask",
            "baro_features",
            "event_delta_t",
            "physics_event_delta_h",
            "event_history_mask",
            "physics_delta_h",
            "target_delta_h",
            "target_residual",
            "target_available_mask",
            "missing_modality_mask",
            "sample_weight",
        ]
        if any(batch[key].device.type != "cpu" for key in tensor_keys):
            raise RuntimeError("smoke test unexpectedly used a non-CPU tensor")
        if batch["imu_values"].shape[-1] != 6:
            raise RuntimeError("canonical six-channel IMU tensor is missing")
        if not batch["event_history_mask"].any():
            raise RuntimeError("batch has no valid event history")
        rows.append(
            {
                "dataset_class": name,
                "batch_index": batch_index,
                "batch_size": int(batch["imu_values"].shape[0]),
                "max_event_history": int(batch["imu_values"].shape[1]),
                "max_imu_interval_rows": int(batch["imu_values"].shape[2]),
                "imu_channel_count": int(batch["imu_values"].shape[3]),
                "target_available_count": int(
                    batch["target_available_mask"].sum()
                ),
                "missing_barometer_count": int(
                    batch["missing_modality_mask"][:, 0].sum()
                ),
                "device": batch["imu_values"].device.type,
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    machine = machine_paths()
    processed_root = (args.processed_root or Path(machine["processed_root"])).resolve()
    output_root = (args.output_root or Path(machine["output_root"])).resolve()
    index_root = processed_root / "indexes"
    audit_root = output_root / "audits"

    events = pd.read_parquet(index_root / "baro_events.parquet")
    horizons = pd.read_parquet(index_root / "advio_event_horizons.parquet")
    sparse = pd.read_parquet(index_root / "perfloc_anchor_intervals.parquet")
    advio_split = yaml.safe_load(
        (PROJECT_ROOT / "splits/advio_grouped_cv.yaml").read_text()
    )
    perfloc_split = yaml.safe_load(
        (PROJECT_ROOT / "splits/perfloc_leave_one_run_out.yaml").read_text()
    )
    advio_fold = advio_split["folds"][0]
    perfloc_fold = perfloc_split["folds"][0]

    advio_normalizer = NormalizerState.load(
        audit_root / "normalizers" / f"{advio_fold['fold_id']}.json"
    )
    perfloc_normalizer = NormalizerState.load(
        audit_root / "normalizers" / f"{perfloc_fold['fold_id']}.json"
    )

    event_dataset = ADVIOEventSequenceDataset(
        events,
        processed_root,
        allowed_sequence_ids=advio_fold["train_groups"],
        normalizer=advio_normalizer,
    )
    event_sampler = GroupedSampler(
        event_dataset.frame,
        mode="sequence_balanced",
        num_samples=16,
        seed=20260728,
        allowed_groups=advio_fold["train_groups"],
        boundary_group_column="sequence_id",
    )
    event_loader = DataLoader(
        event_dataset,
        batch_size=4,
        sampler=event_sampler,
        num_workers=0,
        collate_fn=collate_asynchronous_batch,
    )

    horizon_dataset = ADVIOMultiHorizonDataset(
        horizons,
        events,
        processed_root,
        allowed_sequence_ids=advio_fold["train_groups"],
        normalizer=advio_normalizer,
    )
    horizon_sampler = GroupedSampler(
        horizon_dataset.frame,
        mode="sequence_balanced",
        num_samples=16,
        seed=20260728,
        allowed_groups=advio_fold["train_groups"],
        boundary_group_column="sequence_id",
    )
    horizon_loader = DataLoader(
        horizon_dataset,
        batch_size=4,
        sampler=horizon_sampler,
        num_workers=0,
        collate_fn=collate_asynchronous_batch,
    )

    sparse_dataset = PerfLocSparseAnchorDataset(
        sparse,
        events,
        processed_root,
        allowed_collection_runs=perfloc_fold["train_groups"],
        interval_types=("adjacent_anchor_interval",),
        core_barometer_only=True,
        normalizer=perfloc_normalizer,
    )
    sparse_sampler = GroupedSampler(
        sparse_dataset.frame,
        mode="hierarchical_run_scenario_device",
        num_samples=16,
        seed=20260728,
        allowed_groups=perfloc_fold["train_groups"],
        boundary_group_column="collection_run_id",
    )
    sparse_loader = DataLoader(
        sparse_dataset,
        batch_size=4,
        sampler=sparse_sampler,
        num_workers=0,
        collate_fn=collate_asynchronous_batch,
    )

    rows = []
    rows.extend(inspect_two_batches("ADVIOEventSequenceDataset", event_loader))
    rows.extend(inspect_two_batches("ADVIOMultiHorizonDataset", horizon_loader))
    rows.extend(inspect_two_batches("PerfLocSparseAnchorDataset", sparse_loader))
    report = pd.DataFrame(rows)
    report.to_csv(audit_root / "dataloader_smoke_report.csv", index=False)
    summary = {
        "processing_code_commit": current_git_commit(),
        "paths_config_sha256": hashlib.sha256(
            (PROJECT_ROOT / "configs/paths.yaml").read_bytes()
        ).hexdigest(),
        "sampler_seed": 20260728,
        "device": "cpu",
        "gpu_required": False,
        "dataset_class_count": report["dataset_class"].nunique(),
        "batches_per_dataset": 2,
        "total_batches": len(report),
        "advio_fold_id": advio_fold["fold_id"],
        "perfloc_fold_id": perfloc_fold["fold_id"],
        "oneplus_in_core_batches": False,
    }
    (audit_root / "dataloader_smoke_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(report.to_string(index=False))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

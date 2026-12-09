#!/usr/bin/env python3
"""Build isolated ADVIO fixed-window caches and lazy IMU stores."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, load_folds, machine_paths, write_json
from window_data import (
    LABEL_COLUMNS,
    build_advio_windows,
    build_perfloc_windows,
    cache_sequence_imu,
    write_role_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("dev", "final_locked"), default="dev")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    paths = machine_paths()
    processed_root = Path(paths["processed_root"])
    cache_root = EXPERIMENT_ROOT / "cache"
    if args.scope == "final_locked":
        from common import require_final_lock

        require_final_lock(require_absent_results=False)
    marker = cache_root / args.scope / "cache_manifest.json"
    if marker.exists() and not args.force:
        raise FileExistsError(f"cache already built: {marker}")
    events = pd.read_parquet(
        processed_root / "indexes/baro_events.parquet",
        columns=["dataset_id", "sequence_id", "sequence_relative_path"],
    )
    advio = events.loc[events["dataset_id"].eq("ADVIO")].drop_duplicates("sequence_id")
    sensor_root = cache_root / "sensors"
    for row in advio.itertuples(index=False):
        cache_sequence_imu(
            processed_root,
            str(row.sequence_relative_path),
            sensor_root / f"{row.sequence_id}.npz",
        )
    windows = build_advio_windows(
        processed_root, train_stride_s=float(config["train_stride_s"])
    )
    folds = load_folds(config)
    for index, fold in enumerate(folds):
        write_role_cache(
            windows,
            fold=fold,
            fold_index=index,
            cache_root=cache_root,
            final=args.scope == "final_locked",
        )
    perfloc_interval_count = 0
    perfloc_run_count = 0
    if args.scope == "final_locked":
        all_events = pd.read_parquet(
            processed_root / "indexes/baro_events.parquet",
            columns=["dataset_id", "sequence_id", "sequence_relative_path"],
        )
        perfloc_sequences = all_events.loc[
            ~all_events["dataset_id"].eq("ADVIO")
        ].drop_duplicates("sequence_id")
        for row in perfloc_sequences.itertuples(index=False):
            cache_sequence_imu(
                processed_root,
                str(row.sequence_relative_path),
                sensor_root / f"{row.sequence_id}.npz",
            )
        perfloc = build_perfloc_windows(processed_root)
        root = cache_root / "final_locked/perfloc"
        root.mkdir(parents=True, exist_ok=True)
        feature_columns = [column for column in perfloc.columns if column not in LABEL_COLUMNS]
        perfloc[feature_columns].to_parquet(root / "features.parquet", index=False)
        perfloc[
            [
                "window_id",
                "sampling_view",
                "collection_run_id",
                "device_id",
                "scenario_id",
                *LABEL_COLUMNS,
            ]
        ].to_parquet(root / "labels.parquet", index=False)
        perfloc_interval_count = int(perfloc["window_id"].nunique())
        perfloc_run_count = int(perfloc["collection_run_id"].nunique())
    manifest = {
        "schema_version": 1,
        "scope": args.scope,
        "window_rows_before_role_export": len(windows),
        "unique_windows": int(windows["window_id"].nunique()),
        "sequences": sorted(windows["sequence_id"].unique().tolist()),
        "views": sorted(windows["sampling_view"].unique().tolist()),
        "labels_in_final_feature_files": False,
        "perfLoc_loaded": args.scope == "final_locked",
        "perfloc_interval_count": perfloc_interval_count,
        "perfloc_run_count": perfloc_run_count,
        "frozen_split_sha256": config["frozen_split_sha256"],
    }
    write_json(marker, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

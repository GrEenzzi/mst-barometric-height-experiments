#!/usr/bin/env python3
"""Build one label-free deployment-feature lookup for repeated training jobs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, write_json
from window_data import SensorStore, raw_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_config()
    cache_root = EXPERIMENT_ROOT / "cache"
    destination = cache_root / "dev/deployment_feature_lookup.parquet"
    if destination.exists() and not args.force:
        raise FileExistsError(destination)
    pieces = []
    for fold in range(5):
        root = cache_root / f"dev/fold_{fold}"
        for role in ("train", "validation"):
            pieces.append(pd.read_parquet(root / f"{role}_windows.parquet"))
    frame = (
        pd.concat(pieces, ignore_index=True)
        .drop_duplicates(["sequence_id", "window_id", "sampling_view"])
        .sort_values(["sequence_id", "window_start", "window_id", "sampling_view"])
        .reset_index(drop=True)
    )
    sensor_store = SensorStore(cache_root / "sensors")
    scalar_values = []
    event_values = []
    for _, row in frame.iterrows():
        scalar, event = raw_features(row, sensor_store)
        scalar_values.append(scalar.tolist())
        event_values.append(event.tolist())
    lookup = frame[["sequence_id", "window_id", "sampling_view"]].copy()
    lookup["scalar_feature_values"] = scalar_values
    lookup["event_feature_values"] = event_values
    if lookup.isna().any().any():
        raise RuntimeError("feature materialization produced a missing value")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_parquet(destination, index=False)
    write_json(
        cache_root / "dev/deployment_feature_lookup_manifest.json",
        {
            "schema_version": 1,
            "rows": len(lookup),
            "unique_windows": int(lookup["window_id"].nunique()),
            "label_columns_present": False,
            "perfloc_loaded": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


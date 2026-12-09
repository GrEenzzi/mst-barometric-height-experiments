#!/usr/bin/env python3
"""Build frozen ADVIO pressure-rate views and train-rate-only normalizers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.data.causal_rate_views import (
    RATE_VIEW_NAMES,
    annotate_interval_rate_support,
    build_advio_rate_view,
    build_frozen_advio_intervals,
    build_rate_horizons,
)
from barofusion.preprocessing.normalization import fit_normalizer_from_processed

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_7_rate_transfer.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paths() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = _paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    index_root = processed_root / "indexes"
    canonical_paths = [
        index_root / "baro_events.parquet",
        index_root / "advio_event_horizons.parquet",
        index_root / "advio_time_horizons.parquet",
        index_root / "perfloc_anchor_intervals.parquet",
    ]
    before = {str(path): _sha256(path) for path in canonical_paths}
    all_events = pd.read_parquet(index_root / "baro_events.parquet")
    native = all_events.loc[all_events["dataset_id"].eq("ADVIO")].copy()
    native_time = pd.read_parquet(index_root / "advio_time_horizons.parquet")
    destination = output_root / "phase11_7/rate_views"
    destination.mkdir(parents=True, exist_ok=True)
    audit_rows, view_frames, support_parts = [], {}, []
    for view_name, rate_hz in RATE_VIEW_NAMES.items():
        parts = []
        for sequence, group in native.groupby("sequence_id", sort=True):
            controlled = build_advio_rate_view(
                group, rate_hz=rate_hz, view_name=view_name
            )
            parts.append(controlled)
            audit_rows.append(
                {
                    "sequence_id": sequence,
                    "rate_view": view_name,
                    "target_rate_hz": "native" if rate_hz is None else rate_hz,
                    "native_event_count": len(group),
                    "view_event_count": len(controlled),
                    "upsampled": len(controlled) > len(group),
                    "synthetic_pressure_events": int(
                        (~controlled["source_baro_event_index"].isin(group["baro_event_index"])).sum()
                    ),
                    "duplicate_source_events": int(
                        controlled["source_baro_event_index"].duplicated().sum()
                    ),
                    "future_pressure_used": False,
                    "pressure_interpolation_used": False,
                    "timestamps_strictly_increasing": bool(
                        (np.diff(controlled["timestamp_s"]) > 0).all()
                    ),
                }
            )
        view = pd.concat(parts, ignore_index=True)
        view_frames[view_name] = view
        view.to_parquet(destination / f"{view_name}_events.parquet", index=False)
        event_horizons, time_horizons = build_rate_horizons(view)
        event_horizons.to_parquet(
            destination / f"{view_name}_event_horizons.parquet", index=False
        )
        time_horizons.to_parquet(
            destination / f"{view_name}_time_horizons.parquet", index=False
        )

    intervals = build_frozen_advio_intervals(
        native,
        native_time,
        durations_s=tuple(map(float, config["time_horizons_s"])),
    )
    intervals.to_parquet(destination / "frozen_intervals.parquet", index=False)
    for view_name, view in view_frames.items():
        support_parts.append(
            annotate_interval_rate_support(intervals, view, view_name=view_name)
        )
    support = pd.concat(support_parts, ignore_index=True)
    support.to_parquet(destination / "interval_support.parquet", index=False)

    split_path = PROJECT_ROOT / config["frozen_split"]
    if _sha256(split_path) != config["frozen_split_sha256"]:
        raise RuntimeError("frozen split hash mismatch")
    split = yaml.safe_load(split_path.read_text())
    normalizer_root = output_root / "audits/normalizers_phase11_7/causal_0p5hz"
    normalizer_rows = []
    for fold in split["folds"]:
        state = fit_normalizer_from_processed(
            view_frames["causal_0p5hz"],
            processed_root,
            train_sequence_ids=fold["train_groups"],
        )
        path = normalizer_root / f"{fold['fold_id']}.json"
        state.save(path)
        normalizer_rows.append(
            {
                "fold": fold["fold_id"],
                "train_rate": "causal_0p5hz",
                "normalizer_path": str(path),
                "normalizer_state_hash": state.state_hash,
                "normalizer_file_sha256": _sha256(path),
                "train_groups": "|".join(state.train_groups),
                "fit_event_row_count": state.fit_event_row_count,
                "test_groups_used": False,
            }
        )

    audit_root = output_root / "audits"
    audit_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(
        audit_root / "phase11_7_rate_view_integrity.csv", index=False
    )
    pd.DataFrame(normalizer_rows).to_csv(
        audit_root / "phase11_7_normalizer_isolation.csv", index=False
    )
    fixed = support[
        [
            "interval_id",
            "test_rate",
            "start_pressure_pa",
            "end_pressure_pa",
            "physical_prediction_m",
        ]
    ].copy()
    reference = fixed.groupby("interval_id")["physical_prediction_m"].transform("first")
    fixed["absolute_difference_m"] = (fixed["physical_prediction_m"] - reference).abs()
    fixed["within_tolerance"] = fixed["absolute_difference_m"].le(
        float(config["fixed_physics_tolerance_m"])
    )
    fixed.to_csv(audit_root / "phase11_7_fixed_physics_invariance.csv", index=False)
    if not fixed["within_tolerance"].all():
        raise RuntimeError("fixed physics changed across rate views")
    after = {str(path): _sha256(path) for path in canonical_paths}
    if before != after:
        raise RuntimeError("canonical processed indexes changed")
    integrity = {
        "canonical_hashes_before": before,
        "canonical_hashes_after": after,
        "canonical_modification_count": sum(before[key] != after[key] for key in before),
        "native_raw_frame_modified": False,
        "fixed_physics_max_absolute_difference_m": float(
            fixed["absolute_difference_m"].max()
        ),
        "fixed_physics_tolerance_m": float(config["fixed_physics_tolerance_m"]),
        "view_rows": {key: len(value) for key, value in view_frames.items()},
        "frozen_interval_rows": len(intervals),
        "primary_nonoverlap_intervals": int(
            intervals["is_primary_nonoverlap_interval"].sum()
        ),
        "unsupported_by_rate": support.groupby("test_rate")["supported"]
        .apply(lambda values: int((~values).sum()))
        .to_dict(),
    }
    (audit_root / "phase11_7_data_integrity.json").write_text(
        json.dumps(integrity, indent=2, sort_keys=True)
    )
    print(json.dumps(integrity, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

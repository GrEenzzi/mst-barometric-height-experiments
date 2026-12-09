#!/usr/bin/env python3
"""Materialize verbatim outer/inner split audit files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, PROJECT_ROOT, load_config, load_folds, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_ROOT / "splits")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for index, fold in enumerate(load_folds(config)):
        outer = {
            "schema_version": 1,
            "fold_index": index,
            "fold_id": fold["fold_id"],
            "group_column": "sequence_id",
            "outer_test_sequences": list(fold["test_groups"]),
            "source_sequences": list(fold["train_groups"])
            + list(fold["validation_groups"]),
            "source": str(PROJECT_ROOT / str(config["frozen_split"])),
            "source_sha256": config["frozen_split_sha256"],
            "immutable": True,
        }
        inner = {
            "schema_version": 1,
            "fold_index": index,
            "fold_id": fold["fold_id"],
            "group_column": "sequence_id",
            "inner_training_sequences": list(fold["train_groups"]),
            "inner_validation_sequences": list(fold["validation_groups"]),
            "split_method": "verbatim_frozen_complete_sequence_roles",
            "random_window_split": False,
            "source": str(PROJECT_ROOT / str(config["frozen_split"])),
            "source_sha256": config["frozen_split_sha256"],
            "immutable": True,
        }
        write_json(args.output_root / f"outer_fold_{index}.json", outer)
        write_json(args.output_root / f"inner_validation_fold_{index}.json", inner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


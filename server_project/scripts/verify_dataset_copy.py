#!/usr/bin/env python3
"""Hash two dataset trees and record an exact copy-verification report."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from barofusion.utils.tree_manifest import (
    TreeInventory,
    compare_inventories,
    inventory_tree,
    write_manifest,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--name", default="dataset")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _summary(inventory: TreeInventory) -> dict[str, object]:
    values = asdict(inventory)
    values.pop("entries")
    values.pop("directories")
    values["directory_count"] = len(inventory.directories)
    return values


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output_root = args.output_root.expanduser().resolve(strict=False)
    output_root.mkdir(parents=True, exist_ok=True)

    source = inventory_tree(args.source)
    destination = inventory_tree(args.destination)
    source_manifest = write_manifest(
        source.entries, output_root / f"{args.name}_source_sha256.tsv"
    )
    destination_manifest = write_manifest(
        destination.entries,
        output_root / f"{args.name}_destination_sha256.tsv",
    )
    mismatches = compare_inventories(source, destination)
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "verification_method": (
            "independent SHA-256 of every regular file; symlink targets and "
            "directory sets also compared"
        ),
        "source": _summary(source),
        "destination": _summary(destination),
        "manifests": {
            "source": str(source_manifest),
            "source_manifest_sha256": _sha256(source_manifest),
            "destination": str(destination_manifest),
            "destination_manifest_sha256": _sha256(destination_manifest),
        },
        "mismatches": mismatches,
        "exact_match": not mismatches,
    }
    report_path = output_root / f"{args.name}_copy_verification.json"
    temporary = report_path.with_name(f".{report_path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(report_path)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())

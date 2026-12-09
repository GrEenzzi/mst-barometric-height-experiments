#!/usr/bin/env python3
"""Verify that protected pre-Phase-12C inputs and results were not modified."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    paths = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    root = Path(paths["output_root"]) / "phase12c"
    source = root / "audits/protected_baseline_hashes.csv"
    manifest = pd.read_csv(source)
    rows = []
    for row in manifest.itertuples(index=False):
        path = Path(row.path)
        exists = path.is_file()
        current_hash = sha256_file(path) if exists else ""
        rows.append(
            {
                "path": str(path),
                "protected_sha256": str(row.sha256),
                "current_sha256": current_hash,
                "exists": exists,
                "unchanged": bool(exists and current_hash == str(row.sha256)),
            }
        )
    result = pd.DataFrame(rows)
    destination = root / "audits/protected_baseline_verification.csv"
    result.to_csv(destination, index=False)
    if not result.unchanged.all():
        changed = result.loc[~result.unchanged, "path"].tolist()
        raise RuntimeError(f"protected baseline changed: {changed}")
    print(f"verified {len(result)} protected files unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Metadata pre-gate for Android/ULISS candidates; never downloads large archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/audits/phase11_6_candidate_datasets.yaml",
    )
    arguments = parser.parse_args()
    config = yaml.safe_load(arguments.config.read_text())
    root = Path(config["candidate_root"])
    results = []
    for candidate in config["candidates"]:
        if candidate["kind"] != "android_uliss":
            continue
        metadata_path = root / candidate["id"] / "metadata/metadata_audit.json"
        metadata = json.loads(metadata_path.read_text())
        description = metadata.get("description", "").lower()
        proven_metric_indoor_z = any(
            term in description
            for term in ("surveyed indoor elevation", "independent indoor metric z", "total station")
        )
        result = {
            "dataset_id": candidate["id"],
            "archive_size_bytes": metadata.get("archive_size_bytes", 0),
            "barometer_claimed": "barometer" in description,
            "indoor_claimed": "indoor" in description,
            "independent_metric_indoor_z_proven": proven_metric_indoor_z,
            "large_download_authorized": False,
            "decision": "Metadata Insufficient" if "barometer" in description else "Not Eligible",
            "reason": (
                "official metadata does not establish independent timestamped indoor metric z"
                if "barometer" in description
                else "official metadata establishes neither a barometer stream nor independent indoor metric z"
            ),
        }
        audit_dir = root / candidate["id"] / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        (audit_dir / "android_uliss_metadata_pregate.json").write_text(
            json.dumps(result, indent=2, sort_keys=True)
        )
        results.append(result)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

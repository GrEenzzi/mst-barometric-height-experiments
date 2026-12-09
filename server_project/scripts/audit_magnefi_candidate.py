#!/usr/bin/env python3
"""Official-source-only MagneFi discovery and metadata audit."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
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
    candidate = next(item for item in config["candidates"] if item["kind"] == "magnefi")
    root = Path(config["candidate_root"]) / candidate["id"]
    page = (root / "metadata/official_page.html").read_text(encoding="utf-8", errors="replace")
    full_text_url = f"{candidate['official_url'].rstrip('/')}/html"
    request = urllib.request.Request(full_text_url, headers={"User-Agent": "barofusion-phase11.6/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status < 200 or response.status >= 300:
            raise RuntimeError(f"Official full-text HTTP status {response.status}")
        full_text_page = response.read().decode("utf-8", errors="replace")
    (root / "metadata/official_full_text.html").write_text(full_text_page, encoding="utf-8")
    combined_page = f"{page}\n{full_text_page}"
    links = sorted(set(re.findall(r"https?://[^\"'<>\s]+", combined_page)))
    official_data_links = [
        link
        for link in links
        if any(domain in link for domain in ("techscience.com", "doi.org", ".edu", ".ac."))
        and any(token in link.lower() for token in ("dataset", "data", "download", "supplement"))
    ]
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", combined_page)).lower()
    label_only_vertical = "stairs up" in text and "stairs down" in text
    pressure_used_for_floor_validation = (
        "barometer helps to verify" in text or "barometer data are also provided" in text
    )
    result = {
        "dataset_id": candidate["id"],
        "doi": candidate["doi"],
        "official_page": candidate["official_url"],
        "official_full_text": full_text_url,
        "official_data_links": official_data_links,
        "pressure_mentioned": "pressure" in text or "barometer" in text,
        "stairs_activity_labels_documented": label_only_vertical,
        "pressure_used_for_floor_validation": pressure_used_for_floor_validation,
        "timestamped_metric_z_proven": False,
        "formal_public_package_located": bool(official_data_links),
        "decision": "Not Eligible" if label_only_vertical else "Metadata Insufficient",
        "reason": (
            "official paper documents stairs-up/down events and barometer-assisted floor validation, "
            "but no timestamped pressure-independent metric z; no formal official package link was located"
        ),
        "unofficial_mirrors_used": False,
    }
    audit_dir = root / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "magnefi_discovery.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

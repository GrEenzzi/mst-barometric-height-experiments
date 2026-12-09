#!/usr/bin/env python3
"""Download one policy-authorized Zenodo candidate and verify it before extraction."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

from barofusion.datasets.audit.archive_integrity import (
    assert_disk_space,
    download_official_file,
    extract_read_only,
    fetch_record,
    official_file,
    validate_zip_members,
    verify_file,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("candidate_id")
    result.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/audits/phase11_6_candidate_datasets.yaml",
    )
    result.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs")
    result.add_argument(
        "--verify-existing",
        action="store_true",
        help="Reverify an already downloaded official archive without network access or extraction",
    )
    return result


def append_csv(row: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    existing = [item for item in existing if item.get("dataset_id") != row["dataset_id"]]
    existing.append(row)
    columns = sorted({column for item in existing for column in item})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(existing)


def main() -> int:
    arguments = parser().parse_args()
    config = yaml.safe_load(arguments.config.read_text())
    matches = [item for item in config["candidates"] if item["id"] == arguments.candidate_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown candidate: {arguments.candidate_id}")
    candidate = matches[0]
    if candidate["kind"] != "ipin_track4":
        raise RuntimeError("Large/non-IPIN archives require a separate metadata pre-gate")
    if candidate["download_policy"] == "metadata_only":
        raise RuntimeError("Candidate policy forbids archive download")
    root = Path(config["candidate_root"]) / candidate["id"]
    record_path = root / "metadata" / f"zenodo_record_{candidate['record_id']}.json"
    record = json.loads(record_path.read_text()) if record_path.is_file() else fetch_record(
        candidate["record_id"], record_path
    )
    expected = official_file(record, candidate["expected_key"])
    if expected.size_bytes >= config["large_archive_threshold_bytes"]:
        assert_disk_space(
            root,
            expected.size_bytes,
            extra_safety_bytes=config["large_archive_extra_free_bytes"],
        )
    if arguments.verify_existing:
        archive = root / "archives" / expected.key
        if not archive.is_file():
            raise FileNotFoundError(archive)
        manifest = verify_file(archive, expected)
        headers_path = root / "metadata/download_response_headers.json"
        response_headers = json.loads(headers_path.read_text()) if headers_path.is_file() else {}
        manifest["http_status"] = response_headers.get("status", "previously_verified")
        manifest["content_type"] = response_headers.get("headers", {}).get("Content-Type", "")
    else:
        archive, manifest = download_official_file(
            expected,
            root / "archives",
            root / "metadata/download_response_headers.json",
        )
    members = validate_zip_members(archive, root / "raw")
    estimated_uncompressed = sum(int(item["uncompressed_bytes"]) for item in members)
    assert_disk_space(root, expected.size_bytes, estimated_uncompressed)
    if not arguments.verify_existing:
        extract_read_only(archive, root / "raw")
    raw_root = root / "raw"
    extracted_read_only = raw_root.is_dir() and all(
        item.stat().st_mode & 0o222 == 0 for item in [raw_root, *raw_root.rglob("*")]
    )
    if not extracted_read_only:
        raise PermissionError(f"Extracted raw tree is not read-only: {raw_root}")
    row = {
        "dataset_id": candidate["id"],
        **manifest,
        "zip_test_passed": True,
        "path_safety_passed": True,
        "member_count": len(members),
        "estimated_uncompressed_bytes": estimated_uncompressed,
        "extracted_read_only": extracted_read_only,
    }
    (root / "audit").mkdir(parents=True, exist_ok=True)
    (root / "audit/archive_integrity.json").write_text(
        json.dumps(row, indent=2, sort_keys=True), encoding="utf-8"
    )
    append_csv(row, arguments.output_root / "audits/phase11_6_archive_integrity.csv")
    append_csv(row, arguments.output_root / "audits/phase11_6_download_manifest.csv")
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

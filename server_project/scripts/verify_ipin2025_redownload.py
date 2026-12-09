#!/usr/bin/env python3
"""Verify the one authorized fresh Zenodo retry before any extraction."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pandas as pd

from barofusion.datasets.ipin2025 import (
    ARCHIVE_MD5,
    ARCHIVE_NAME,
    ARCHIVE_SIZE_BYTES,
    DATASET_ID,
    ZENODO_DOI,
    file_hash,
    validate_zip_members,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_START_COMMIT = "b34d42b3e14b5fbdb4b116ae2e257c3c4550c1cd"
INITIAL_ATTEMPT_URLS = (
    "https://zenodo.org/api/records/17087349/files/"
    "2025_IPIN_Competition_Track03.zip/content | "
    "https://zenodo.org/records/17087349/files/"
    "2025_IPIN_Competition_Track03.zip?download=1"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    return parser


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _content_item(record: dict[str, Any]) -> tuple[dict[str, Any], str, str]:
    matches = [item for item in record["files"] if item["key"] == ARCHIVE_NAME]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one official file, found {len(matches)}")
    item = matches[0]
    links = item["links"]
    link_field = "content" if "content" in links else "self"
    url = links.get(link_field)
    if not isinstance(url, str) or not url.endswith("/content"):
        raise ValueError(f"Invalid Zenodo content link: {url!r}")
    return item, url, link_field


def _response_headers(path: Path) -> dict[str, str]:
    blocks: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw in path.read_text(encoding="iso-8859-1").splitlines():
        line = raw.strip()
        if line.startswith("HTTP/"):
            current = {"http_status_line": line}
            blocks.append(current)
        elif current is not None and ":" in line:
            key, value = line.split(":", 1)
            current[key.strip().lower()] = value.strip()
    successful = [
        block
        for block in blocks
        if block["http_status_line"].split()[1].startswith("2")
    ]
    if not successful:
        raise ValueError(f"No successful HTTP response in {path}")
    result = successful[-1]
    result["all_status_lines"] = " | ".join(
        block["http_status_line"] for block in blocks
    )
    return result


def _zip_signature(path: Path) -> str:
    with path.open("rb") as stream:
        return stream.read(4).hex(" ")


def _file_description(path: Path) -> str:
    return subprocess.run(
        ["file", "--brief", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> int:
    arguments = _parser().parse_args()
    dataset_root = arguments.dataset_root.expanduser().resolve(strict=True)
    output_root = arguments.output_root.expanduser().resolve(strict=False)
    old = dataset_root / ARCHIVE_NAME
    retry = dataset_root / "2025_IPIN_Competition_Track03.retry1.zip"
    api = dataset_root / "zenodo_record_17087349.json"
    headers_path = dataset_root / "retry1_headers.txt"
    for path in (old, retry, api, headers_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    record = json.loads(api.read_text(encoding="utf-8"))
    item, content_url, link_field = _content_item(record)
    if record["id"] != 17087349 or record["doi"] != ZENODO_DOI:
        raise ValueError("Zenodo record identity changed")
    if item["size"] != ARCHIVE_SIZE_BYTES:
        raise ValueError(f"Zenodo size changed: {item['size']}")
    if item["checksum"] != f"md5:{ARCHIVE_MD5}":
        raise ValueError(f"Zenodo checksum changed: {item['checksum']}")

    response = _response_headers(headers_path)
    content_type = response.get("content-type", "")
    if "zip" not in content_type and "octet-stream" not in content_type:
        raise ValueError(f"Unexpected Content-Type: {content_type}")
    signature = _zip_signature(retry)
    if signature not in {"50 4b 03 04", "50 4b 05 06", "50 4b 07 08"}:
        raise ValueError(f"Not a ZIP signature: {signature}")
    description = _file_description(retry)
    if "zip archive" not in description.lower():
        raise ValueError(f"file(1) did not identify ZIP: {description}")

    retry_size = retry.stat().st_size
    retry_md5 = file_hash(retry, "md5")
    retry_sha256 = file_hash(retry, "sha256")
    if retry_size != item["size"] or retry_md5 != item["checksum"].split(":", 1)[1]:
        raise ValueError(
            "retry1 integrity mismatch: "
            f"size={retry_size}/{item['size']} md5={retry_md5}/{item['checksum']}"
        )
    members = validate_zip_members(retry, dataset_root / "raw")
    with ZipFile(retry) as archive:
        failed_member = archive.testzip()
    if failed_member is not None:
        raise ValueError(f"ZIP CRC failure: {failed_member}")

    old_size = old.stat().st_size
    old_md5 = file_hash(old, "md5")
    old_sha256 = file_hash(old, "sha256")
    api_sha256 = file_hash(api)
    headers_sha256 = file_hash(headers_path)
    uncompressed_size = sum(member.file_size for member in members)
    max_path_length = max(len(member.filename) for member in members)
    if max_path_length > 4096:
        raise ValueError(f"Abnormally long ZIP member path: {max_path_length}")
    content_length = response.get("content-length", "")
    content_disposition = response.get("content-disposition", "")
    now = datetime.now(timezone.utc).isoformat()
    redownload = {
        "dataset_id": DATASET_ID,
        "record_id": record["id"],
        "record_revision": record["revision"],
        "record_updated": record["updated"],
        "doi": record["doi"],
        "api_metadata_sha256": api_sha256,
        "api_link_field_observed": link_field,
        "content_download_url": content_url,
        "http_status_line": response["http_status_line"],
        "all_http_status_lines": response["all_status_lines"],
        "content_type": content_type,
        "content_length": content_length,
        "content_disposition": content_disposition,
        "http_header_sha256": headers_sha256,
        "archive_path": str(retry),
        "archive_size_bytes": retry_size,
        "api_size_bytes": item["size"],
        "archive_md5": retry_md5,
        "api_checksum": item["checksum"],
        "archive_sha256": retry_sha256,
        "zip_signature_hex": signature,
        "file_command_result": description,
        "zip_test_passed": True,
        "path_safety_passed": True,
        "archive_member_count": len(members),
        "estimated_uncompressed_bytes": uncompressed_size,
        "max_member_path_length": max_path_length,
        "verified_at_utc": now,
        "old_retained_path": str(old),
        "old_retained_size_bytes": old_size,
        "old_retained_md5": old_md5,
        "old_retained_sha256": old_sha256,
        "old_download_time_utc_file_mtime": datetime.fromtimestamp(
            old.stat().st_mtime, timezone.utc
        ).isoformat(),
    }
    _write_csv(
        [redownload], output_root / "audits/ipin2025_redownload_integrity.csv"
    )
    downloads = [
        {
            "dataset_id": DATASET_ID,
            "artifact_role": "invalid_retained_artifact",
            "path": str(old),
            "size_bytes": old_size,
            "md5": old_md5,
            "sha256": old_sha256,
            "download_url": INITIAL_ATTEMPT_URLS,
            "download_time_utc_file_mtime": datetime.fromtimestamp(
                old.stat().st_mtime, timezone.utc
            ).isoformat(),
            "http_header_path": "not_retained_from_initial_attempt",
            "integrity_valid": False,
            "failure_reason": "official_checksum_mismatch",
            "canonical_official_archive": False,
        },
        {
            "dataset_id": DATASET_ID,
            "artifact_role": "canonical_official_archive",
            "path": str(retry),
            "size_bytes": retry_size,
            "md5": retry_md5,
            "sha256": retry_sha256,
            "download_url": content_url,
            "download_time_utc_file_mtime": datetime.fromtimestamp(
                retry.stat().st_mtime, timezone.utc
            ).isoformat(),
            "http_header_path": str(headers_path),
            "integrity_valid": True,
            "failure_reason": "",
            "canonical_official_archive": True,
        },
    ]
    _write_csv(downloads, output_root / "audits/ipin2025_download_manifest.csv")
    experiment_path = output_root / "manifests/phase11_5_experiment_manifest.csv"
    previous = (
        pd.read_csv(experiment_path).to_dict("records")
        if experiment_path.is_file()
        else []
    )
    previous = [row for row in previous if row.get("stage") != "download_recovery"]
    previous.append(
        {
            "phase": "11.5-stage-a",
            "stage": "download_recovery",
            "status": "completed",
            "verdict": "retry1_integrity_valid",
            "required_start_commit": REQUIRED_START_COMMIT,
            "implementation_commit": _git("rev-parse", "HEAD"),
            "archive_sha256": retry_sha256,
            "command": " ".join(os.sys.argv),
            "end_time_utc": now,
            "exit_code": 0,
            "extraction_performed": False,
            "stage_b_executed": False,
            "model_inference_executed": False,
            "stdout_path": "outputs/logs/phase11_5/verify_redownload.out",
            "stderr_path": "outputs/logs/phase11_5/verify_redownload.err",
        }
    )
    _write_csv(previous, experiment_path)
    print(json.dumps(redownload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

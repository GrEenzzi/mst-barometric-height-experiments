#!/usr/bin/env python3
"""Phase 11.6 Stage A: official metadata-only audit for every candidate."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from barofusion.datasets.audit.archive_integrity import fetch_record, official_file
from barofusion.datasets.audit.eligibility import (
    CandidateEvidence,
    IndependenceLevel,
    evaluate_eligibility,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/audits/phase11_6_candidate_datasets.yaml",
    )
    result.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs")
    return result


def plain_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(value))).strip()


def git_head() -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={PROJECT_ROOT}",
            "-C",
            str(PROJECT_ROOT),
            "rev-parse",
            "HEAD",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def preliminary(candidate: dict[str, Any], description: str, license_id: str) -> CandidateEvidence:
    kind = candidate["kind"]
    text = description.lower()
    if kind == "ipin_track4":
        raw_pressure = "pres" in text or "pressure" in text
        timestamp = raw_pressure
        metric_z: bool | None = None if "ground truth" in text else False
        cross_floor: bool | None = None
    elif kind == "android_uliss":
        raw_pressure = "barometer" in text
        timestamp = None
        metric_z = None
        cross_floor = "deep indoor" in text or "indoor" in text
    else:
        raw_pressure = None
        timestamp = None
        metric_z = None
        cross_floor = None
    return CandidateEvidence(
        dataset_id=candidate["id"],
        raw_pressure=raw_pressure,
        raw_pressure_timestamp=timestamp,
        pressure_unit_known=None,
        native_event_stream=None,
        metric_vertical_reference=metric_z,
        reference_independence=IndependenceLevel.UNKNOWN,
        timebase_compatible=None,
        independent_runs=0,
        nonoverlap_nonzero_intervals=0,
        independent_scenes=0,
        event_rate_analyzable=None,
        license_allows_research=license_id.lower() == "cc-by-4.0" if license_id else None,
        cross_floor_motion=cross_floor,
    )


def fetch_html(url: str, destination: Path) -> tuple[int, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "barofusion-phase11.6/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read().decode("utf-8", errors="replace")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(payload, encoding="utf-8")
        return response.status, plain_text(payload)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({column for row in rows for column in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    arguments = parser().parse_args()
    config = yaml.safe_load(arguments.config.read_text())
    if not config.get("audit_only"):
        raise RuntimeError("Phase 11.6 config must remain audit-only")
    head = git_head()
    if head != config["required_start_commit"]:
        raise RuntimeError(f"Wrong Phase 11.6 start commit: {head}")
    candidate_root = Path(config["candidate_root"])
    rows: list[dict[str, Any]] = []
    for candidate in sorted(config["candidates"], key=lambda item: item["priority"]):
        directory = candidate_root / candidate["id"] / "metadata"
        directory.mkdir(parents=True, exist_ok=True)
        row: dict[str, Any] = {
            "dataset_id": candidate["id"],
            "priority": candidate["priority"],
            "kind": candidate["kind"],
            "metadata_only": True,
            "archive_downloaded": False,
            "download_policy": candidate["download_policy"],
        }
        if "record_id" in candidate:
            record_path = directory / f"zenodo_record_{candidate['record_id']}.json"
            record = fetch_record(candidate["record_id"], record_path)
            metadata = record.get("metadata", {})
            title = plain_text(str(metadata.get("title", "")))
            if candidate["expected_title_contains"].lower() not in title.lower():
                raise ValueError(f"Unexpected title for {candidate['id']}: {title}")
            item = official_file(record, candidate["expected_key"])
            description = plain_text(str(metadata.get("description", "")))
            row.update(
                record_id=item.record_id,
                title=title,
                doi=item.doi,
                version=item.version,
                license=item.license_id,
                archive_key=item.key,
                archive_size_bytes=item.size_bytes,
                archive_checksum_algorithm=item.checksum_algorithm,
                archive_checksum=item.checksum,
                content_url=item.content_url,
                description=description,
                metadata_sha256=__import__("hashlib").sha256(record_path.read_bytes()).hexdigest(),
            )
            evidence = preliminary(candidate, description, item.license_id)
        else:
            status, page_text = fetch_html(candidate["official_url"], directory / "official_page.html")
            row.update(
                record_id="",
                title="MagneFi official DOI discovery",
                doi=candidate["doi"],
                version="unknown",
                license="unknown",
                archive_key="",
                archive_size_bytes=0,
                archive_checksum_algorithm="",
                archive_checksum="",
                content_url=candidate["official_url"],
                description=page_text[:8000],
                official_page_http_status=status,
            )
            evidence = preliminary(candidate, page_text, "")
        result = evaluate_eligibility(evidence)
        row.update(
            preliminary_decision=result.decision.value,
            preliminary_reasons=";".join(result.reasons),
            raw_pressure_metadata=evidence.raw_pressure,
            pressure_timestamp_metadata=evidence.raw_pressure_timestamp,
            metric_z_metadata=evidence.metric_vertical_reference,
            reference_independence_metadata=evidence.reference_independence.value,
            timebase_metadata=evidence.timebase_compatible,
        )
        (directory / "metadata_audit.json").write_text(
            json.dumps(row, indent=2, sort_keys=True), encoding="utf-8"
        )
        rows.append(row)
    write_csv(rows, arguments.output_root / "audits/phase11_6_candidate_metadata.csv")
    print(json.dumps(rows, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

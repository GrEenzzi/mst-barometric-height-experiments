#!/usr/bin/env python3
"""Build Phase 11.6 audit tables/reports without running any model or inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from barofusion.datasets.audit.candidate_scoring import score_candidate
from barofusion.datasets.audit.eligibility import (
    CandidateEvidence,
    IndependenceLevel,
    evaluate_eligibility,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECOMMENDATION = "No eligible public dataset found; proceed to controlled collection"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/audits/phase11_6_candidate_datasets.yaml",
    )
    result.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs")
    result.add_argument("--verify-protected-only", action="store_true")
    return result


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(rows: list[dict[str, Any]], path: Path, columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = columns or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def optional_bool(value: Any) -> bool | None:
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return None


def display(value: bool | None) -> str:
    return "Yes" if value is True else "No" if value is False else "Unknown"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_signature(
    paths: list[Path], root: Path, *, include_files: bool = False
) -> dict[str, Any]:
    digest = hashlib.sha256()
    total = 0
    rows = []
    for path in sorted(paths):
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        checksum = sha256(path)
        digest.update(f"{relative}\t{size}\t{checksum}\n".encode())
        total += size
        rows.append({"path": relative, "size_bytes": size, "sha256": checksum})
    result: dict[str, Any] = {
        "file_count": len(paths),
        "total_bytes": total,
        "sha256": digest.hexdigest(),
    }
    if include_files:
        result["files"] = rows
    return result


def protected_state(output_root: Path) -> dict[str, Any]:
    phase11_integrity = json.loads(
        (output_root / "manifests/phase11_data_integrity.json").read_text()
    )
    expected_canonical = phase11_integrity["canonical_after_phase11"]
    paths_config = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    processed_root = Path(paths_config["processed_root"])
    canonical_files = [
        item
        for dataset in ("advio", "perfloc")
        for item in (processed_root / dataset).rglob("*")
        if item.is_file()
    ]
    current_canonical = tree_signature(canonical_files, processed_root)

    protected_outputs = [
        item
        for item in output_root.rglob("*")
        if item.is_file()
        and (
            item.name.startswith("phase11_")
            or item.name.startswith("PHASE_11")
        )
        and "phase11_6" not in item.name.lower()
        and "phase_11_6" not in item.name.lower()
    ]
    protected_outputs += [
        item
        for item in PROJECT_ROOT.glob("PHASE_11*.md")
        if "11_6" not in item.name
    ]
    phase11_signature = tree_signature(
        protected_outputs, PROJECT_ROOT, include_files=True
    )

    start = "50a8bf4a774a87323d72a6d27601db550188bdd7"
    changed = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "diff", "--name-only", start, "--"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    tracked_files = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    protected_tracked = [
        path
        for path in changed
        if path.startswith("configs/experiments/phase11")
        or path.startswith("scripts/run_phase11")
        or path.startswith("scripts/build_phase11")
        or path in {"PHASE_11_REPORT.md", "PHASE_11_STATISTICAL_VALIDATION.md"}
        or path.endswith("/main.tex")
        or path == "main.tex"
    ]
    return {
        "expected_canonical": expected_canonical,
        "current_canonical": current_canonical,
        "canonical_identical": current_canonical == expected_canonical,
        "phase11_protected_outputs": phase11_signature,
        "protected_tracked_changes": protected_tracked,
        "paper_main_tex_present_in_repository": any(Path(path).name == "main.tex" for path in tracked_files),
        "protected_ok": current_canonical == expected_canonical and not protected_tracked,
    }


def evidence_rows(config: dict[str, Any], output_root: Path) -> tuple[list[dict[str, Any]], dict[str, CandidateEvidence]]:
    metadata = {
        row["dataset_id"]: row
        for row in read_rows(output_root / "audits/phase11_6_candidate_metadata.csv")
    }
    archive = {
        row["dataset_id"]: row
        for row in read_rows(output_root / "audits/phase11_6_candidate_archive_evidence.csv")
    }
    pressure = read_rows(output_root / "audits/phase11_6_pressure_streams.csv")
    integrity_ids = {
        row["dataset_id"]
        for row in read_rows(output_root / "audits/phase11_6_archive_integrity.csv")
    }
    by_id: dict[str, CandidateEvidence] = {}
    comparison: list[dict[str, Any]] = []
    download_action = {
        "ipin2024_track4": "Downloaded first; API integrity and archive audit passed",
        "ipin2023_track4": "Downloaded after 2024 failed Full gate; integrity/audit passed",
        "ipin2022_track4": "Downloaded after 2023 failed Full gate and metadata remained promising; integrity/audit passed",
        "ipin2021_track4": "Metadata-only; no official evidence of independent metric z, so archive not downloaded",
        "android_uliss_2024": "5.60 GB archive suppressed: metadata pre-gate did not prove independent timestamped indoor metric z",
        "android_devices_2023": "Metadata-only policy; archive not downloaded",
        "magnefi": "Official DOI/full-text discovery only; no unofficial mirror used",
    }
    final_notes = {
        "ipin2024_track4": "Nonconstant GT.h exists in MAT, but its source and pressure independence are undocumented; KML altitude is zero and the official metric evaluates horizontal position plus floor penalty.",
        "ipin2023_track4": "Two scoring MAT files contain nonconstant GT.h, but the vertical source and pressure independence are undocumented; testing GT is not public.",
        "ipin2022_track4": "Official GT CSV is time/lon/lat/floor/index only; all GT KML altitude values are zero. Floor ID was not converted to height.",
        "ipin2021_track4": "Metadata advertises PRES frames and one CSV ground truth, but does not establish independent timestamped metric z; policy kept this metadata-only.",
        "android_uliss_2024": "Metadata confirms barometer and indoor surveys, but does not prove cross-floor independent metric z or a compatible reference clock.",
        "android_devices_2023": "Official metadata does not explicitly establish a barometer stream and provides no trustworthy indoor metric z.",
        "magnefi": "Official paper documents hPa pressure and stairs-up/down events; barometer is used for floor validation and no timestamped independent metric z or official package link was found.",
    }

    for candidate in sorted(config["candidates"], key=lambda item: item["priority"]):
        dataset_id = candidate["id"]
        meta = metadata[dataset_id]
        if dataset_id in archive:
            row = archive[dataset_id]
            evidence = CandidateEvidence(
                dataset_id=dataset_id,
                raw_pressure=optional_bool(row["raw_pressure"]),
                raw_pressure_timestamp=optional_bool(row["raw_pressure_timestamp"]),
                pressure_unit_known=optional_bool(row["pressure_unit_known"]),
                native_event_stream=optional_bool(row["native_event_stream"]),
                metric_vertical_reference=optional_bool(row["metric_vertical_reference"]),
                reference_independence=IndependenceLevel(row["reference_independence"]),
                timebase_compatible=optional_bool(row["timebase_compatible"]),
                independent_runs=int(row["independent_runs"]),
                nonoverlap_nonzero_intervals=int(row["nonoverlap_nonzero_intervals"]),
                independent_scenes=int(row["independent_scenes"]),
                event_rate_analyzable=optional_bool(row["event_rate_analyzable"]),
                license_allows_research=optional_bool(row["license_allows_research"]),
                cross_floor_motion=optional_bool(row["cross_floor_motion"]),
            )
        elif dataset_id == "ipin2021_track4":
            evidence = CandidateEvidence(dataset_id, True, True, None, None, None, IndependenceLevel.UNKNOWN, None, 0, 0, 0, None, True, None)
        elif dataset_id == "android_uliss_2024":
            evidence = CandidateEvidence(dataset_id, True, None, None, None, None, IndependenceLevel.UNKNOWN, None, 0, 0, 0, None, True, None)
        elif dataset_id == "android_devices_2023":
            evidence = CandidateEvidence(dataset_id, False, None, None, None, False, IndependenceLevel.UNKNOWN, None, 0, 0, 0, None, True, None)
        else:
            evidence = CandidateEvidence(dataset_id, None, None, True, None, False, IndependenceLevel.NOT_INDEPENDENT, None, 0, 0, 0, None, None, True)
        by_id[dataset_id] = evidence
        decision = evaluate_eligibility(evidence)
        rates = [
            item for item in pressure if item["dataset_id"] == dataset_id
        ]
        event_rate = (
            f"{min(float(item['event_rate_p05_hz']) for item in rates):.3f}–"
            f"{max(float(item['event_rate_p95_hz']) for item in rates):.3f} Hz "
            "(native ~50 Hz; differs strongly from ADVIO ~0.893 Hz)"
            if rates else "Unknown"
        )
        metric_text = display(evidence.metric_vertical_reference)
        if dataset_id in {"ipin2024_track4", "ipin2023_track4"}:
            metric_text = "Unverified nonconstant GT.h candidate; not accepted"
        elif dataset_id == "ipin2022_track4":
            metric_text = "No (floor ID only; KML z=0)"
        elif dataset_id == "magnefi":
            metric_text = "No timestamped independent z"
        comparison.append(
            {
                "priority": candidate["priority"],
                "dataset_id": dataset_id,
                "audit_scope": "archive" if dataset_id in integrity_ids else "metadata/discovery only",
                "raw_pressure": display(evidence.raw_pressure),
                "raw_pressure_timestamp": display(evidence.raw_pressure_timestamp),
                "pressure_unit_known": display(evidence.pressure_unit_known),
                "native_event_stream": display(evidence.native_event_stream),
                "metric_vertical_reference": metric_text,
                "reference_independence": evidence.reference_independence.value,
                "timebase_compatible": display(evidence.timebase_compatible),
                "independent_cross_floor_runs": evidence.independent_runs,
                "independent_scenes": evidence.independent_scenes,
                "nonoverlap_metric_intervals": evidence.nonoverlap_nonzero_intervals,
                "native_pressure_event_rate": event_rate,
                "license": meta["license"],
                "decision": decision.decision.value,
                "hard_gate_deficiency": ";".join(decision.reasons),
                "download_action": download_action[dataset_id],
                "evidence_note": final_notes[dataset_id],
            }
        )
    return comparison, by_id


def independence_rows(candidate_ids: list[str]) -> list[dict[str, str]]:
    rows = []
    for first in candidate_ids:
        for second in candidate_ids:
            if first == second:
                relation = "Near-duplicate or overlapping"
                evidence = "Same record; diagonal entry"
            elif first.startswith("ipin") and second.startswith("ipin"):
                relation = "Same platform, different year"
                evidence = "Same IPIN Track 4/ULISS family, organizers and parser pattern; collections differ by year/location"
            elif first.startswith("android") and second.startswith("android"):
                relation = "Same dataset family, new collection"
                evidence = "Related Android/Mimir multi-sensor records; different record/version and collection"
            elif "magnefi" in {first, second}:
                relation = "Independent dataset/domain"
                evidence = "Different smartphone fleet, institutions, buildings and geomagnetic-data purpose"
            elif "android_uliss_2024" in {first, second} and (first.startswith("ipin") or second.startswith("ipin")):
                relation = "Unknown"
                evidence = "ULISS name/team overlaps, but device serial identity and reference-generation overlap are not published"
            else:
                relation = "Independent dataset/domain"
                evidence = "Different official record, collection purpose and device domain; no overlap documented"
            rows.append({"dataset_a": first, "dataset_b": second, "relationship": relation, "evidence": evidence})
    return rows


def candidate_score_rows(comparison: list[dict[str, Any]], evidence: dict[str, CandidateEvidence]) -> list[dict[str, Any]]:
    decisions = {row["dataset_id"]: row["decision"] for row in comparison}
    rows = []
    for dataset_id, item in evidence.items():
        result = evaluate_eligibility(item)
        score = score_candidate(item, result.decision)
        strengths = []
        if item.raw_pressure and item.raw_pressure_timestamp:
            strengths.append("raw pressure with event timestamps")
        if item.timebase_compatible:
            strengths.append("official/common timebase")
        if item.event_rate_analyzable:
            strengths.append("event-rate contrast analyzable")
        if item.license_allows_research:
            strengths.append("research license")
        deficiencies = [reason.removeprefix("failed_").removeprefix("unknown_") for reason in result.reasons]
        clarification = (
            "Document GT.h source, vertical accuracy, and whether evaluated PRES was excluded"
            if dataset_id in {"ipin2024_track4", "ipin2023_track4"}
            else "None can create eligibility without new timestamped independent metric-z evidence"
        )
        row: dict[str, Any] = {
            "dataset_id": dataset_id,
            "total_score": score.total,
            "hard_gate_result": decisions[dataset_id],
            "strengths": "; ".join(strengths) or "none established",
            "deficiencies": "; ".join(deficiencies) or "none",
            "required_clarification": clarification,
            "recommended_next_action": "Do not run model; controlled collection" if result.decision.value != "Full Eligible" else "Proceed with archive-qualified dataset",
        }
        row.update(score.components)
        rows.append(row)
    return sorted(rows, key=lambda item: (-int(item["total_score"]), item["dataset_id"]))


def interval_rows(comparison: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "dataset_id": row["dataset_id"],
            "sequence_trial_run": "",
            "start_timestamp": "",
            "end_timestamp": "",
            "duration_s": "",
            "start_z_m": "",
            "end_z_m": "",
            "delta_height_m": "",
            "direction": "",
            "pressure_event_count": 0,
            "event_rate_hz": "",
            "pressure_coverage": "",
            "independence_group": "",
            "overlap_group": "",
            "valid": False,
            "validity_reason": (
                "metric z candidate not trusted because source/pressure-independence is undocumented"
                if row["dataset_id"] in {"ipin2024_track4", "ipin2023_track4"}
                else "no trustworthy timestamped independent metric z"
            ),
        }
        for row in comparison
    ]


def complete_auxiliary_audits(comparison: list[dict[str, Any]], output_root: Path) -> None:
    """Add explicit metadata-only rows to provenance and timebase outputs."""

    audits = output_root / "audits"
    provenance_path = audits / "phase11_6_reference_provenance.csv"
    provenance = read_rows(provenance_path)
    known = {row["dataset_id"] for row in provenance}
    additions = {
        "ipin2021_track4": {
            "system_name": "official GT CSV (metadata claim)",
            "hardware": "ULISS family; exact reference hardware not established",
            "algorithm": "not established",
            "official_description": "Metadata advertises one ground-truth CSV but no metric-z provenance.",
            "pressure_used": "",
            "surveyed_vertical": "",
            "independence": "unknown",
            "evidence_source": "Zenodo official metadata",
            "confidence": "low",
        },
        "android_uliss_2024": {
            "system_name": "GNSS fixes / unspecified indoor reference",
            "hardware": "Android smart devices and ULISS",
            "algorithm": "not established for indoor metric z",
            "official_description": "Metadata lists indoor surveys and GNSS fixes but no independent surveyed indoor z.",
            "pressure_used": "",
            "surveyed_vertical": "False",
            "independence": "unknown",
            "evidence_source": "Zenodo official metadata",
            "confidence": "low",
        },
        "android_devices_2023": {
            "system_name": "no qualifying metric vertical reference",
            "hardware": "Android devices",
            "algorithm": "not established",
            "official_description": "Official metadata does not establish a barometer stream or independent indoor metric z.",
            "pressure_used": "",
            "surveyed_vertical": "False",
            "independence": "unknown",
            "evidence_source": "Zenodo official metadata",
            "confidence": "low",
        },
        "magnefi": {
            "system_name": "stairs/floor-change validation",
            "hardware": "five smartphone models; on-device barometer",
            "algorithm": "barometer assists floor-change validation",
            "official_description": "Official paper documents stairs-up/down events and states that barometer helps verify floor changes; no timestamped independent metric z.",
            "pressure_used": "True",
            "surveyed_vertical": "False",
            "independence": "not_independent",
            "evidence_source": "official DOI full text",
            "confidence": "high",
        },
    }
    for dataset_id, row in additions.items():
        if dataset_id not in known:
            provenance.append({"dataset_id": dataset_id, **row})
    decisions = {row["dataset_id"]: row["decision"] for row in comparison}
    for row in provenance:
        row["eligibility_impact"] = (
            f"Cannot pass Full gate; final decision {decisions[row['dataset_id']]}"
        )
    write_rows(provenance, provenance_path)

    timebase_path = audits / "phase11_6_timebase_compatibility.csv"
    timebase = read_rows(timebase_path)
    known = {row["dataset_id"] for row in timebase}
    for row in comparison:
        if row["dataset_id"] in known:
            continue
        timebase.append(
            {
                "dataset_id": row["dataset_id"],
                "trial_id": "metadata-only",
                "compatible": "",
                "mapping_rule": "not_established",
                "evidence": "Official metadata/discovery did not establish a pressure-to-independent-metric-z clock mapping",
                "uncertainty_s": "",
                "rejection_reason": "no_official_metric_z_time_mapping",
            }
        )
    write_rows(timebase, timebase_path)


def latex_table(rows: list[dict[str, Any]]) -> str:
    def esc(value: Any) -> str:
        return str(value).replace("_", r"\_").replace("%", r"\%")

    lines = [
        r"\begin{tabular}{llllrr}",
        r"\toprule",
        r"Candidate & Pressure+time & Metric z & Decision & Runs & Intervals \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    esc(row["dataset_id"]),
                    esc(f"{row['raw_pressure']}/{row['raw_pressure_timestamp']}"),
                    esc(row["metric_vertical_reference"]),
                    esc(row["decision"]),
                    esc(row["independent_cross_floor_runs"]),
                    esc(row["nonoverlap_metric_intervals"]),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Candidate | Pressure + timestamp | Metric vertical reference | Independence | Timebase | Runs | Intervals | Decision |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['dataset_id']}` | {row['raw_pressure']} / {row['raw_pressure_timestamp']} | "
            f"{row['metric_vertical_reference']} | {row['reference_independence']} | "
            f"{row['timebase_compatible']} | {row['independent_cross_floor_runs']} | "
            f"{row['nonoverlap_metric_intervals']} | **{row['decision']}** |"
        )
    return "\n".join(lines)


def reports(comparison: list[dict[str, Any]], scores: list[dict[str, Any]], integrity: dict[str, Any]) -> tuple[str, str]:
    table = markdown_table(comparison)
    report = f"""# Phase 11.6 Candidate Third-Dataset Eligibility Audit

Generated: {datetime.now(timezone.utc).isoformat()}

## Outcome

No candidate passed the Full, Limited, or Mechanism-Only hard gates. The unique recommendation is:

> **{RECOMMENDATION}**

This phase performed metadata and archive eligibility auditing only. No model was trained, loaded, fine-tuned, or run; no zero-shot inference or sampling-rate sweep was executed; Phase 12 was not started.

## Candidate comparison

{table}

The IPIN 2024 and 2023 MAT files contain a nonconstant `GT.h` candidate and share GPS Time-of-Week with pressure. However, official documentation does not identify the vertical reference source, its accuracy, or whether the evaluated pressure stream participated in generating it. Their KML altitude is zero, and the official evaluation metric uses horizontal distance plus a categorical floor penalty. Consequently `GT.h` is inventoried but not accepted as ground truth, leaving zero eligible metric intervals.

IPIN 2022 is more decisive: its official GT CSV contains time, longitude, latitude, categorical floor and point index only; GT KML altitude is zero. Its two cross-floor runs remain categorical and were not converted to metres.

## Required questions

1. **Raw pressure and timestamps:** confirmed in the three downloaded IPIN archives; metadata-only evidence exists for IPIN 2021; Android+ULISS 2024 and MagneFi claim barometer data but do not expose enough official package-level timestamp evidence; Android 2023 does not explicitly establish a barometer stream.
2. **Trustworthy metric vertical reference:** none of the seven candidates establishes a usable timestamped, pressure-independent metric z.
3. **Reference independence:** IPIN 2024/2023 only reach `probably_independent`; the vertical channel remains undocumented. IPIN 2022 has no metric z. MagneFi uses barometer to help validate floor change and offers only activity/floor-style vertical evidence.
4. **Timebase:** IPIN 2024/2023/2022 pressure and published reference records use GPS ToW and overlap. Other candidates remain unconfirmed. Time compatibility alone does not create a metric reference.
5. **Independent cross-floor runs:** IPIN 2024: 3; IPIN 2023: 2; IPIN 2022: 2 categorical runs on one path/day; other candidates: not established for eligibility.
6. **Non-overlapping metric intervals:** 0 for every candidate because no trustworthy independent metric z passed the gate.
7. **Native event rate:** downloaded IPIN logs preserve one timestamp per pressure event at roughly 50 Hz (observed P05–P95 about 49.998–50.000 Hz). Within-dataset rate is nearly fixed, but its rate strongly differs from ADVIO (~0.893 Hz), so rate-related mechanisms would be analyzable only if a valid reference existed.
8. **IPIN 2024:** `Metadata Insufficient`, not Full Eligible.
9. **IPIN 2023/2022 independence:** they are the same IPIN Track 4/ULISS family, not three independent external domains. They are different-year collections; 2022 explicitly shares the ULISS equipment family with 2021.
10. **Android+ULISS large download:** no. The 5.60 GB archive failed the metadata pre-gate because independent timestamped indoor metric z was not established.
11. **MagneFi:** the official paper was located and confirms barometer plus stairs data, but no formal official data-package link and no timestamped independent metric z were found. No unofficial mirror was used.
12. **Full Eligible dataset:** none.
13. **Limited Eligible dataset:** none; therefore no candidate should be added to the main text as descriptive external replication.
14. **Shared failure:** the common missing condition is a timestamped metric vertical reference whose source and independence from the evaluated pressure stream are documented.
15. **Search vs collection:** stop this bounded public-dataset search and move to controlled collection with surveyed/mocap/total-station/independent-reference z.
16. **External reproduction next:** no third-dataset model experiment is warranted from these candidates.

## Download and integrity record

Only IPIN 2024, 2023, and 2022 were fully downloaded, in priority order. All three matched the Zenodo API byte size and MD5, received an independently computed SHA-256, passed ZIP signature/CRC/path-traversal/symlink checks, and were extracted read-only. IPIN 2021 and both Android candidates were kept metadata-only; MagneFi remained official-source discovery-only.

The protected ADVIO+PerfLoc canonical signature matches the frozen Phase 11 value: `{integrity['current_canonical']['sha256']}` ({integrity['current_canonical']['file_count']} files, {integrity['current_canonical']['total_bytes']} bytes). Protected tracked changes: `{integrity['protected_tracked_changes']}`. Repository `main.tex` present: `{integrity['paper_main_tex_present_in_repository']}`.

## Final recommendation

**{RECOMMENDATION}**
"""
    ranking_lines = [
        "# Phase 11.6 Candidate Ranking",
        "",
        "Scores are descriptive only and never override hard gates.",
        "",
        "| Rank | Candidate | Score / 100 | Hard gate | Main deficiency |",
        "|---:|---|---:|---|---|",
    ]
    for index, row in enumerate(scores, 1):
        ranking_lines.append(
            f"| {index} | `{row['dataset_id']}` | {row['total_score']} | {row['hard_gate_result']} | {row['deficiencies']} |"
        )
    ranking_lines += [
        "",
        "The top score does not identify an eligible dataset: IPIN 2024 scores for raw pressure, timebase, runs, event-rate contrast and license, but fails the independent metric-z gate.",
        "",
        f"**Recommendation: {RECOMMENDATION}.**",
        "",
    ]
    return report, "\n".join(ranking_lines)


def main() -> int:
    arguments = parser().parse_args()
    manifest_path = arguments.output_root / "manifests/phase11_6_protected_integrity.json"
    current = protected_state(arguments.output_root)
    if arguments.verify_protected_only:
        baseline = json.loads(manifest_path.read_text())
        if current["phase11_protected_outputs"] != baseline["phase11_protected_outputs"]:
            raise RuntimeError("Protected Phase 11 outputs changed during Phase 11.6")
        if not current["protected_ok"]:
            raise RuntimeError("Protected canonical/tracked files changed during Phase 11.6")
        print(json.dumps({"protected_ok": True, **current}, indent=2, sort_keys=True))
        return 0

    config = yaml.safe_load(arguments.config.read_text())
    if not config.get("audit_only"):
        raise RuntimeError("Phase 11.6 must remain audit-only")
    if not current["protected_ok"]:
        raise RuntimeError("Protected ADVIO/PerfLoc/Phase 11 state differs from the frozen baseline")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")

    comparison, evidence = evidence_rows(config, arguments.output_root)
    scores = candidate_score_rows(comparison, evidence)
    complete_auxiliary_audits(comparison, arguments.output_root)
    audits = arguments.output_root / "audits"
    tables = arguments.output_root / "tables"
    write_rows(comparison, tables / "phase11_6_candidate_comparison.csv")
    (tables / "phase11_6_candidate_comparison.tex").write_text(latex_table(comparison), encoding="utf-8")
    write_rows(scores, audits / "phase11_6_candidate_scores.csv")
    write_rows(
        independence_rows([item["id"] for item in config["candidates"]]),
        audits / "phase11_6_candidate_independence.csv",
    )
    write_rows(interval_rows(comparison), audits / "phase11_6_interval_eligibility.csv")

    experiment_rows = [
        {
            "phase": "11.6",
            "dataset_id": row["dataset_id"],
            "activity": row["audit_scope"],
            "model_training": False,
            "model_inference": False,
            "checkpoint_loaded": False,
            "zero_shot": False,
            "rate_sweep_executed": False,
            "phase12_started": False,
            "status": "audit_complete",
            "evidence": row["download_action"],
        }
        for row in comparison
    ]
    write_rows(experiment_rows, arguments.output_root / "manifests/phase11_6_experiment_manifest.csv")

    report, ranking = reports(comparison, scores, current)
    for path, text in [
        (PROJECT_ROOT / "PHASE_11_6_REPORT.md", report),
        (PROJECT_ROOT / "PHASE_11_6_CANDIDATE_RANKING.md", ranking),
        (arguments.output_root / "reports/PHASE_11_6_REPORT.md", report),
        (arguments.output_root / "reports/PHASE_11_6_CANDIDATE_RANKING.md", ranking),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(json.dumps({"recommendation": RECOMMENDATION, "candidates": len(comparison), "protected_ok": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

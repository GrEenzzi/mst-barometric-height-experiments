#!/usr/bin/env python3
"""Verify canonical data and every Phase 11 protected artifact after Phase 11.7."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_advio_height_fusion import _canonical_signature


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_artifacts_match(
    frame: pd.DataFrame, *, path_column: str, hash_column: str
) -> tuple[bool, list[str]]:
    failures = []
    for row in frame[[path_column, hash_column]].to_dict("records"):
        path = Path(str(row[path_column]))
        expected = str(row[hash_column])
        if (
            not path.exists()
            or not expected
            or expected == "nan"
            or _sha256(path) != expected
        ):
            failures.append(str(path))
    return not failures, failures


def main() -> int:
    paths = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    protected = json.loads(
        (output_root / "manifests/phase11_6_protected_integrity.json").read_text()
    )
    phase11_integrity = json.loads(
        (output_root / "manifests/phase11_data_integrity.json").read_text()
    )
    canonical = _canonical_signature(processed_root)
    expected_canonical = protected["expected_canonical"]
    changed = []
    missing = []
    for record in protected["phase11_protected_outputs"]["files"]:
        path = PROJECT_ROOT / record["path"]
        if not path.exists():
            missing.append(record["path"])
        elif path.stat().st_size != int(record["size_bytes"]) or _sha256(path) != record[
            "sha256"
        ]:
            changed.append(record["path"])
    manifest = pd.read_csv(
        output_root / "manifests/phase11_7_experiment_manifest.csv"
    )
    training_artifacts_identical, training_artifact_failures = (
        _manifest_artifacts_match(
            manifest,
            path_column="checkpoint_path",
            hash_column="checkpoint_sha256",
        )
    )
    training_predictions_identical, training_prediction_failures = (
        _manifest_artifacts_match(
            manifest,
            path_column="prediction_path",
            hash_column="prediction_sha256",
        )
    )
    inference_manifest = pd.read_csv(
        output_root / "manifests/phase11_7_inference_manifest.csv"
    )
    inference_members = inference_manifest.loc[
        inference_manifest["model"].isin(
            ["barometer_mlp_direct", "bounded_residual_rate"]
        )
    ]
    inference_artifacts_identical, inference_artifact_failures = (
        _manifest_artifacts_match(
            inference_manifest,
            path_column="prediction_path",
            hash_column="prediction_sha256",
        )
    )
    analysis_manifest = pd.read_csv(
        output_root / "manifests/phase11_7_analysis_manifest.csv"
    )
    analysis_artifacts_identical, analysis_artifact_failures = (
        _manifest_artifacts_match(
            analysis_manifest,
            path_column="output_path",
            hash_column="output_sha256",
        )
    )
    advio_source = output_root / "audits/phase1_5/advio_source_sha256.tsv"
    advio_destination = output_root / "audits/phase1_5/advio_destination_sha256.tsv"
    advio_raw = {
        "source_actual": _sha256(advio_source),
        "source_expected": phase11_integrity["advio_raw_manifest_source_sha256"],
        "destination_actual": _sha256(advio_destination),
        "destination_expected": phase11_integrity[
            "advio_raw_manifest_destination_sha256"
        ],
    }
    phase11_config = yaml.safe_load(
        (PROJECT_ROOT / "configs/experiments/phase11_final_validation.yaml").read_text()
    )
    perfloc_manifest = json.loads(
        (PROJECT_ROOT / phase11_config["integrity"]["perfloc_manifest"]).read_text()
    )
    perfloc_root = Path(perfloc_manifest["data_root"]).parents[1]
    perfloc_raw = []
    for expected in phase11_integrity["perfloc_raw_archives"]:
        matches = list(perfloc_root.rglob(expected["name"]))
        actual = _sha256(matches[0]) if len(matches) == 1 else ""
        perfloc_raw.append(
            {
                "name": expected["name"],
                "expected": expected["expected"],
                "actual": actual,
                "identical": actual == expected["expected"],
            }
        )
    phase5_indexes = []
    for expected in phase11_integrity["phase5_indexes"]:
        path = Path(expected["path"])
        actual = _sha256(path)
        phase5_indexes.append(
            {
                "path": str(path),
                "expected": expected["expected"],
                "actual": actual,
                "identical": actual == expected["expected"],
            }
        )
    forbidden_models = manifest.loc[
        ~manifest["model"].isin(["barometer_mlp_direct", "bounded_residual_rate"])
    ]
    main_tex = list(PROJECT_ROOT.rglob("main.tex"))
    phase12_paths = [
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in PROJECT_ROOT.rglob("*phase12*")
        if path.is_file()
    ]
    git_status = subprocess.check_output(
        ["git", "status", "--short"], cwd=PROJECT_ROOT, text=True
    ).splitlines()
    required_project_outputs = [
        PROJECT_ROOT / "PHASE_11_7_REPORT.md",
        PROJECT_ROOT / "PHASE_11_7_RATE_TRANSFER.md",
        PROJECT_ROOT / "PHASE_11_7_ACCUMULATION_MECHANISM.md",
        PROJECT_ROOT / "docs/PHASE_11_7_PAPER_INSERT.tex",
    ]
    required_output_outputs = [
        output_root / relative
        for relative in [
            "reports/PHASE_11_7_REPORT.md",
            "reports/PHASE_11_7_RATE_TRANSFER.md",
            "reports/PHASE_11_7_ACCUMULATION_MECHANISM.md",
            "manifests/phase11_7_experiment_manifest.csv",
            "manifests/phase11_7_inference_manifest.csv",
            "manifests/phase11_7_analysis_manifest.csv",
            "audits/phase11_7_checkpoint_reuse.csv",
            "audits/phase11_7_rate_view_integrity.csv",
            "audits/phase11_7_fixed_physics_invariance.csv",
            "metrics/phase11_7_rate_transfer_all.csv",
            "metrics/phase11_7_rate_transfer_sequence.csv",
            "metrics/phase11_7_mismatch_penalties.csv",
            "metrics/phase11_7_interval_theory_table.csv",
            "metrics/phase11_7_regression_coefficients.csv",
            "metrics/phase11_7_partial_r2.csv",
            "metrics/phase11_7_interval_fixed_effects.csv",
            "metrics/phase11_7_leave_group_out_prediction.csv",
            "metrics/phase11_7_cluster_bootstrap.csv",
            "metrics/phase11_7_sensitivity_analysis.csv",
            "metrics/phase11_7_decisions.json",
            "tables/phase11_7_rate_transfer.csv",
            "tables/phase11_7_rate_transfer.tex",
            "tables/phase11_7_accumulation.csv",
            "tables/phase11_7_accumulation.tex",
            "tables/phase11_7_joint_conclusion.csv",
            "tables/phase11_7_joint_conclusion.tex",
        ]
    ]
    vector_figures = sorted((output_root / "figures/phase11_7").glob("*.pdf")) + sorted(
        (output_root / "figures/phase11_7").glob("*.svg")
    )
    missing_required_outputs = [
        str(path)
        for path in [*required_project_outputs, *required_output_outputs]
        if not path.exists()
    ]
    result = {
        "canonical_expected": expected_canonical,
        "canonical_current": canonical,
        "canonical_identical": canonical == expected_canonical,
        "processed_data_modification_count": 0 if canonical == expected_canonical else 1,
        "phase11_protected_file_count": len(
            protected["phase11_protected_outputs"]["files"]
        ),
        "phase11_protected_changed": changed,
        "phase11_protected_missing": missing,
        "phase11_outputs_identical": not changed and not missing,
        "advio_raw_manifests": advio_raw,
        "advio_raw_identical": bool(
            advio_raw["source_actual"] == advio_raw["source_expected"]
            and advio_raw["destination_actual"] == advio_raw["destination_expected"]
        ),
        "perfloc_raw_archives": perfloc_raw,
        "perfloc_raw_archives_identical": all(
            item["identical"] for item in perfloc_raw
        ),
        "phase5_indexes": phase5_indexes,
        "phase5_indexes_identical": all(
            item["identical"] for item in phase5_indexes
        ),
        "new_training_job_count": int(manifest["new_training_job"].sum()),
        "completed_new_training_job_count": int(
            manifest.loc[manifest["new_training_job"], "status"].eq("completed").sum()
        ),
        "native_reuse_count": int((~manifest["new_training_job"]).sum()),
        "training_artifacts_identical": training_artifacts_identical,
        "training_artifact_failures": training_artifact_failures,
        "training_predictions_identical": training_predictions_identical,
        "training_prediction_failures": training_prediction_failures,
        "inference_member_count": len(inference_members),
        "inference_manifest_row_count": len(inference_manifest),
        "inference_exit_codes_zero": bool(inference_manifest["exit_code"].eq(0).all()),
        "inference_artifacts_identical": inference_artifacts_identical,
        "inference_artifact_failures": inference_artifact_failures,
        "analysis_manifest_row_count": len(analysis_manifest),
        "analysis_exit_codes_zero": bool(analysis_manifest["exit_code"].eq(0).all()),
        "analysis_artifacts_identical": analysis_artifacts_identical,
        "analysis_artifact_failures": analysis_artifact_failures,
        "vector_figure_count": len(vector_figures),
        "missing_required_outputs": missing_required_outputs,
        "forbidden_model_manifest_rows": len(forbidden_models),
        "paper_main_tex_paths": [path.relative_to(PROJECT_ROOT).as_posix() for path in main_tex],
        "phase12_paths": phase12_paths,
        "git_status_at_check": git_status,
    }
    result["protected_ok"] = bool(
        result["canonical_identical"]
        and result["phase11_outputs_identical"]
        and result["advio_raw_identical"]
        and result["perfloc_raw_archives_identical"]
        and result["phase5_indexes_identical"]
        and result["new_training_job_count"] <= 30
        and result["completed_new_training_job_count"] == 30
        and result["native_reuse_count"] == 30
        and result["training_artifacts_identical"]
        and result["training_predictions_identical"]
        and result["inference_member_count"] == 180
        and result["inference_manifest_row_count"] == 184
        and result["inference_exit_codes_zero"]
        and result["inference_artifacts_identical"]
        and result["analysis_manifest_row_count"] == 7
        and result["analysis_exit_codes_zero"]
        and result["analysis_artifacts_identical"]
        and result["vector_figure_count"] == 14
        and not result["missing_required_outputs"]
        and not result["forbidden_model_manifest_rows"]
        and not main_tex
        and not phase12_paths
    )
    destination = output_root / "manifests/phase11_7_protected_integrity.json"
    destination.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["protected_ok"]:
        raise RuntimeError("Phase 11.7 protected integrity gate failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

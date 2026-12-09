"""Regression checks for the complete Phase 12D evidence bundle."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def output_root() -> Path:
    values = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    return Path(values["output_root"])


def test_all_fusion_methods_have_complete_three_seed_coverage() -> None:
    summary = pd.read_csv(
        output_root() / "phase12d/metrics/phase12d_fusion_summary.csv"
    )
    assert len(summary) == 11
    assert summary["valid_seed_sequence_count"].eq(66).all()
    assert summary["expected_seed_sequence_count"].eq(66).all()
    assert summary["sequence_count"].eq(22).all()
    assert summary["seed_count"].eq(3).all()


def test_solver_repair_report_contains_only_the_two_exact_pairs() -> None:
    payload = json.loads(
        (
            output_root()
            / "phase12d/metrics/phase12d_fusion_statistics.json"
        ).read_text()
    )
    expected = {
        ("rate_unbounded_static", "advio-11"),
        ("full_dynamic_calibrated", "advio-14"),
    }
    for key in ["repair_original_rows", "repair_final_rows"]:
        observed = {
            (str(row["method"]), str(row["sequence_id"]))
            for row in payload[key]
        }
        assert observed == expected


def test_confirmatory_family_is_exactly_the_prespecified_three() -> None:
    config = yaml.safe_load(
        (
            PROJECT_ROOT
            / "configs/experiments/phase12d_confirmatory_tests.yaml"
        ).read_text()
    )
    tests = config["confirmatory_family"]["tests"]
    observed = {(item["method"], item["reference"]) for item in tests}
    assert len(tests) == 3
    assert observed == {
        ("fixed_physics_static", "vio_only"),
        ("factorial_rb_qt_static", "vio_only"),
        ("factorial_rb_qt_static", "fixed_physics_static"),
    }


def test_reproducibility_artifacts_have_expected_coverage() -> None:
    root = output_root() / "phase12d/metrics"
    bounds = pd.read_csv(root / "phase12d_bounds.csv")
    quarter = pd.read_csv(root / "phase12d_0p25hz_fold_seed.csv")
    sparse = pd.read_csv(
        root / "phase12d_sparse_adaptation_device_draws_full.csv"
    )
    assert len(bounds) == 30
    assert bounds.groupby(["fold", "training_view"])["seed"].nunique().eq(3).all()
    assert len(quarter) == 120
    assert quarter["sequence_count"].between(4, 5).all()
    assert len(sparse) == 144
    assert sparse.groupby(["shot", "collection_run_id", "device_id"])[
        "draw_id"
    ].nunique().eq(6).all()


def test_factorial_model_describes_qt_head_without_pure_bounding_claim() -> None:
    source = (
        PROJECT_ROOT / "src/barofusion/models/factorial_residual.py"
    ).read_text()
    assert "scaled-tanh output head" in source
    assert "not a\n    saturation-only or pure-bounding intervention" in source
    assert "Change only physical-time scaling and output bounding" not in source

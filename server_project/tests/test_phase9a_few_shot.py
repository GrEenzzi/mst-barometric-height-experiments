from __future__ import annotations

from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from barofusion.adaptation.physical_calibration import (
    fit_drift_only,
    fit_scale_drift,
    fit_scale_only,
)
from barofusion.adaptation.residual_rate_adapter import (
    adapt_event_rates,
    fit_rate_affine,
    fit_rate_bias,
)
from barofusion.adaptation.safety_gate import apply_safe_correction, shrinkage_gate
from barofusion.evaluation.few_shot import (
    NEGATIVE_TRANSFER_RELATIVE_THRESHOLD,
    assert_fit_group_provenance,
    assert_nested_prefixes,
    assert_query_label_blind,
    eligible_query,
    intervals_overlap,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_k0_uses_no_target_fit_and_only_four_frozen_methods() -> None:
    from run_perfloc_few_shot import METHODS_BY_SHOT

    assert METHODS_BY_SHOT[0] == (
        "fixed_physics",
        "source_bounded_rate",
        "source_ood_gate",
        "source_disagreement_gate",
    )


def test_nested_support_prefixes_are_exact() -> None:
    prefixes = {"0": [], "1": ["a"], "3": ["a", "b", "c"], "5": ["a", "b", "c", "d", "e"]}
    assert_nested_prefixes(prefixes)
    with pytest.raises(ValueError):
        assert_nested_prefixes({**prefixes, "3": ["b", "c", "d"]})


def test_query_excludes_ids_anchor_pairs_and_time_overlap() -> None:
    support = pd.DataFrame(
        [{"interval_id": "s", "start_anchor_index": 1, "end_anchor_index": 3,
          "start_timestamp_s": 10.0, "end_timestamp_s": 20.0}]
    )
    query = pd.DataFrame([
        {"interval_id": "s", "start_anchor_index": 8, "end_anchor_index": 9, "start_timestamp_s": 30.0, "end_timestamp_s": 31.0},
        {"interval_id": "q1", "start_anchor_index": 1, "end_anchor_index": 3, "start_timestamp_s": 30.0, "end_timestamp_s": 31.0},
        {"interval_id": "q2", "start_anchor_index": 4, "end_anchor_index": 5, "start_timestamp_s": 19.0, "end_timestamp_s": 21.0},
        {"interval_id": "q3", "start_anchor_index": 5, "end_anchor_index": 6, "start_timestamp_s": 20.0, "end_timestamp_s": 22.0},
    ])
    assert eligible_query(query, support)["interval_id"].tolist() == ["q3"]
    assert intervals_overlap(10, 20, 19, 21)
    assert not intervals_overlap(10, 20, 20, 21)


def test_query_labels_cannot_enter_prediction_api() -> None:
    assert_query_label_blind(pd.DataFrame({"physical_height_sum_m": [1.0]}))
    with pytest.raises(ValueError):
        assert_query_label_blind(pd.DataFrame({"delta_height_m": [1.0]}))


def test_target_run_cannot_select_regularization() -> None:
    assert_fit_group_provenance(target_run="r4", fit_runs=["r1", "r2", "r3"], role="ridge")
    with pytest.raises(ValueError):
        assert_fit_group_provenance(target_run="r4", fit_runs=["r1", "r4"], role="ridge")


def test_scale_only_shrinks_to_positive_safe_prior() -> None:
    fit = fit_scale_only([1.0], [2.0], ridge=1e9)
    assert fit.parameters["a"] > 0
    assert fit.parameters["a"] == pytest.approx(1.0, abs=1e-7)


def test_drift_only_recovers_support_rate() -> None:
    fit = fit_drift_only([1.0, 2.0], [2.0, 4.0], [1.2, 2.4], ridge=0.0)
    assert fit.parameters["b"] == pytest.approx(0.1)


def test_scale_drift_has_safe_prior_and_reports_condition() -> None:
    fit = fit_scale_drift([1.0, 2.0, 4.0], [1.0, 3.0, 2.0], [1.2, 2.5, 4.6], ridge=1.0)
    assert set(fit.parameters) == {"a", "b"}
    assert np.isfinite(fit.condition_number)
    assert set(fit.standard_errors) == {"a", "b"}


def test_regularized_joint_solution_matches_closed_form_map() -> None:
    physical = np.array([1.0, 2.0, -1.0])
    duration = np.array([2.0, 3.0, 4.0])
    target = np.array([1.2, 2.1, -0.8])
    ridge = 3.0
    fit = fit_scale_drift(physical, duration, target, ridge=ridge)
    design = np.column_stack([physical, duration])
    expected = np.linalg.solve(
        design.T @ design + ridge * np.eye(2),
        design.T @ target + ridge * np.array([1.0, 0.0]),
    )
    np.testing.assert_allclose([fit.parameters["a"], fit.parameters["b"]], expected)


def test_ill_conditioned_fit_falls_back_to_prior() -> None:
    fit = fit_scale_drift([1.0, 2.0], [2.0, 4.0], [1.0, 2.0], ridge=0.0, max_condition=10.0)
    assert fit.ill_conditioned
    assert fit.parameters == {"a": 1.0, "b": 0.0}


def test_rate_bias_and_affine_use_complete_support_sums() -> None:
    bias = fit_rate_bias([0.1, 0.2], [1.0, 2.0], [1.0, 2.0], [1.2, 2.4], ridge=0.0)
    assert bias.parameters["beta"] == pytest.approx(0.1)
    affine = fit_rate_affine([0.1, 0.3, 0.4], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.2, 2.5, 3.7], ridge=1.0)
    assert set(affine.parameters) == {"gamma", "beta"}


def test_event_rate_bound_is_mandatory_and_flagged() -> None:
    adapted, clipped = adapt_event_rates([0.0, 0.3], beta_mps=0.1, q_max_mps=0.2)
    np.testing.assert_allclose(adapted, [0.1, 0.2])
    assert clipped.tolist() == [False, True]


def test_source_frozen_gate_is_bounded_and_monotone() -> None:
    gate = shrinkage_gate([0.0, 1.0, 2.0], source_q95=1.0)
    assert np.all((gate >= 0) & (gate <= 1))
    assert gate[0] == gate[1] == 1.0
    assert gate[2] < 1.0


def test_interval_safety_bound_and_fallback_to_physics() -> None:
    result = apply_safe_correction(
        [1.0, 2.0], [10.0, 1.0], gate=[1.0, 1.0], c_abs_m=0.25, c_rel=0.5,
        force_fallback=[False, True],
    )
    assert result.prediction_m[0] == pytest.approx(1.75)
    assert result.clipped[0]
    assert result.prediction_m[1] == pytest.approx(2.0)
    assert result.fallback[1]


def test_k1_forbids_unregularized_two_parameter_adapters() -> None:
    from run_perfloc_few_shot import METHODS_BY_SHOT

    assert "target_scale_drift" not in METHODS_BY_SHOT[1]
    assert "target_rate_affine" not in METHODS_BY_SHOT[1]
    assert {"target_scale_drift", "target_rate_affine"}.issubset(METHODS_BY_SHOT[3])


def test_negative_transfer_threshold_is_frozen_at_ten_percent() -> None:
    assert NEGATIVE_TRANSFER_RELATIVE_THRESHOLD == pytest.approx(0.10)


def test_config_freezes_source_model_gates_and_forbidden_models() -> None:
    config = yaml.safe_load((ROOT / "configs/experiments/phase9a_few_shot.yaml").read_text())
    assert config["source_experiment"] == "bounded_residual_rate"
    assert config["regularization"]["selection"] == "macro_mae_on_other_perfloc_collection_runs_only"
    assert "dynamic_scale_as_main_model" in config["forbidden"]
    assert "uncertainty_only_gate_as_main_model" in config["forbidden"]
    assert config["source_only_safety"]["q_max_mps"] > 0


def test_frozen_protocol_has_four_runs_eight_groups_and_no_oneplus() -> None:
    protocol_path = ROOT / "splits/phase9_few_shot_protocol.yaml"
    if not protocol_path.exists():
        pytest.skip("protocol is generated from real processed data before remote full-suite run")
    protocol = yaml.safe_load(protocol_path.read_text())
    assert protocol["status"] == "frozen"
    assert len(protocol["groups"]) == 8
    assert len({group["collection_run_id"] for group in protocol["groups"]}) == 4
    assert not any("OnePlus" in group["device_id"] for group in protocol["groups"])
    for group in protocol["groups"]:
        assert_nested_prefixes(group["main_draw"]["shot_prefixes"])
        assert len(group["sensitivity_draws"]) == 5


def test_support_draws_are_reproducible_and_not_result_selected() -> None:
    protocol = yaml.safe_load((ROOT / "splits/phase9_few_shot_protocol.yaml").read_text())
    assert protocol["support_rules"]["best_draw_selection_forbidden"]
    for group in protocol["groups"]:
        candidates = group["candidate_interval_ids"]
        for draw in group["sensitivity_draws"]:
            expected = candidates.copy()
            random.Random(draw["seed"]).shuffle(expected)
            assert draw["shot_prefixes"]["5"] == expected


def test_scenarios_and_calibration_scopes_remain_explicit() -> None:
    protocol = yaml.safe_load((ROOT / "splits/phase9_few_shot_protocol.yaml").read_text())
    assert {group["scenario_id"] for group in protocol["groups"]} == {"AS4", "AS5"}
    script = (ROOT / "scripts/run_perfloc_few_shot.py").read_text()
    for scope in ("per_device_main", "shared_run", "cross_device", "cross_scenario"):
        assert scope in script


def test_phase9a_has_no_data_root_write_target() -> None:
    script = (ROOT / "scripts/run_perfloc_few_shot.py").read_text()
    assert "to_parquet(processed_root" not in script
    assert "to_csv(processed_root" not in script
    assert "advio_root" not in script and "perfloc_root" not in script


def test_fixed_variance_policy_and_no_later_phase_execution() -> None:
    config = yaml.safe_load((ROOT / "configs/experiments/phase9a_few_shot.yaml").read_text())
    assert "uncertainty_only_gate_as_main_model" in config["forbidden"]
    assert {"phase9b", "phase9c", "phase10"}.issubset(config["forbidden"])

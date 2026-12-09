from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from barofusion.evaluation.domain_shift import (
    apply_residual_gate,
    causal_downsample_indices,
    frozen_shrinkage_gate,
    ood_score,
    population_stability_index,
    source_domain_statistics,
)
from barofusion.models.rate_invariant_residual import RateInvariantResidualModel


ROOT = Path(__file__).resolve().parents[1]


def _model(kind: str) -> RateInvariantResidualModel:
    model = RateInvariantResidualModel(
        event_feature_dim=13,
        parameterization=kind,
        delta_t_mean_s=1.0,
        delta_t_std_s=0.5,
        alpha=0.4,
        b_max_mps=0.2,
        variant="barometer_mlp",
        barometer_hidden=4,
        head_hidden=3,
    )
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter, 0.0)
    # A fixed positive final bias makes the analytic transformations testable.
    model.parameter_head[-1].bias.data.fill_(1.0)
    return model.eval()


def _inputs(delta_t_normalized: float = 0.0, physical: float = 2.0) -> dict[str, torch.Tensor]:
    features = torch.zeros((1, 1, 13))
    features[..., 3] = physical
    features[..., 4] = delta_t_normalized
    return {
        "imu_values": torch.zeros((1, 1, 1, 6)),
        "imu_mask": torch.zeros((1, 1, 1, 6), dtype=torch.bool),
        "event_features": features,
        "event_mask": torch.ones((1, 1), dtype=torch.bool),
    }


def test_residual_rate_scales_with_real_delta_t() -> None:
    model = _model("residual_rate")
    one_second = float(model(**_inputs(0.0)).residual_mean.item())
    two_seconds = float(model(**_inputs(2.0)).residual_mean.item())
    assert one_second == pytest.approx(1.0)
    assert two_seconds == pytest.approx(2.0)


def test_bounded_rate_cannot_exceed_source_bound() -> None:
    model = _model("bounded_residual_rate")
    output = model(**_inputs(0.0))
    assert abs(float(output.drift_rate_mps.item())) <= 0.2
    assert abs(float(output.residual_mean.item())) <= 0.2


def test_dynamic_scale_is_positive_under_configured_bound() -> None:
    model = _model("dynamic_scale")
    output = model(**_inputs(physical=2.0))
    assert 0.6 <= float(output.dynamic_scale.item()) <= 1.4
    assert float(output.residual_mean.item()) == pytest.approx(
        (float(output.dynamic_scale.item()) - 1.0) * 2.0
    )


def test_scale_drift_uses_physics_and_seconds() -> None:
    model = _model("bounded_scale_drift")
    output = model(**_inputs(delta_t_normalized=0.0, physical=2.0))
    expected = (float(output.dynamic_scale.item()) - 1.0) * 2.0 + float(output.drift_rate_mps.item())
    assert float(output.residual_mean.item()) == pytest.approx(expected)


def test_causal_downsample_rules_are_label_free_and_keep_endpoint() -> None:
    timestamps = np.array([0.0, 0.1, 0.9, 1.1, 1.9, 2.2])
    causal = causal_downsample_indices(timestamps, mode="causal_1hz")
    fixed = causal_downsample_indices(timestamps, mode="fixed_1s_bins")
    assert np.array_equal(causal, [0, 3, 5])
    assert np.array_equal(fixed, [2, 4, 5])
    assert causal[-1] == fixed[-1] == len(timestamps) - 1


def test_ood_gate_is_frozen_and_shrinks_only_beyond_source_q95() -> None:
    gate = frozen_shrinkage_gate([0.0, 1.0, 2.0], 1.0)
    assert np.allclose(gate[:2], 1.0)
    assert gate[2] == pytest.approx(np.exp(-1.0))
    prediction = apply_residual_gate([1.0, 1.0], [10.0, 10.0], [0.0, 1.0])
    assert np.allclose(prediction, [1.0, 11.0])


def test_shift_statistics_use_features_without_labels() -> None:
    source = np.array([[0.0, 1.0], [0.1, 1.1], [-0.1, 0.9]])
    target = np.array([[8.0, 1.0], [9.0, 1.2]])
    statistics = source_domain_statistics(source)
    scores = ood_score(target, statistics)
    assert np.all(scores > 0)
    assert population_stability_index(source[:, 0], source[:, 0]) == pytest.approx(0.0)
    assert population_stability_index(source[:, 0], target[:, 0]) > 0


def test_phase8_5_protocol_forbids_target_fit_and_phase9() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/experiments/phase8_5_domain_diagnostics.yaml").read_text()
    )
    assert config["perfloc_fit_or_calibration_allowed"] is False
    assert config["perfloc_feature_selection_allowed"] is False
    assert config["few_shot_allowed"] is False
    assert config["phase9_allowed"] is False
    assert config["perfloc_label_policy"] == "labels_unlocked_only_after_audit_hash"
    assert config["feature_diagnostic_folds"] == ["advio_outer_0"]
    assert config["limited_backbone_folds"] == ["advio_outer_0"]


def test_input_contract_records_absolute_pressure_absent_and_dt_rate_present() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/experiments/phase8_5_domain_diagnostics.yaml").read_text()
    )
    contract = config["input_contract_diagnostics"]
    assert contract == {
        "without_absolute_pressure": "already_absent",
        "delta_t_explicit": "already_present",
        "pressure_rate_explicit": "already_present",
    }


def test_target_blind_predictions_are_not_label_columns() -> None:
    script = (ROOT / "scripts/evaluate_phase8_5.py").read_text()
    target_blind_body = script.split("def run_target_blind", 1)[1].split("def _unlock_labels", 1)[0]
    assert '"delta_height_m"' not in target_blind_body
    assert "target_labels_read\"] = False" in target_blind_body

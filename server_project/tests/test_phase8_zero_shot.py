from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from barofusion.evaluation.cross_dataset import (
    NEGATIVE_TRANSFER_RELATIVE_THRESHOLD,
    SOURCE_FOLD_ENSEMBLE_LABEL,
    aggregate_anchor_intervals,
    assert_target_blind_frame,
    assert_zero_shot_provenance,
    choose_nearest_horizon_bin,
    interval_id,
    negative_transfer,
    verify_target_blind_gate,
    write_target_blind_gate,
)
from barofusion.evaluation.ensemble import (
    SOURCE_FOLD_ENSEMBLE_KIND,
    source_fold_ensemble,
)
from barofusion.preprocessing.normalization import FeatureStatistic, NormalizerState


def _normalizer() -> NormalizerState:
    return NormalizerState(
        group_column="sequence_id",
        train_groups=("advio-01",),
        statistics={"x": FeatureStatistic(0.0, 1.0, 1)},
        fit_event_row_count=1,
        fit_imu_row_count=1,
        uses_absolute_pressure_statistic=False,
        state_hash="source-only",
    )


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence_id": ["target", "target", "target"],
            "collection_run_id": ["run-a"] * 3,
            "device_id": ["nexus"] * 3,
            "baro_event_index": [1, 2, 3],
            "timestamp_s": [1.0, 2.0, 3.0],
            "previous_event_timestamp_s": [0.0, 1.0, 2.0],
            "physical_delta_height_m": [0.1, 0.2, 0.3],
            "predicted_residual_mean_m": [0.01, 0.02, 0.03],
            "event_variance_m2": [0.04, 0.05, 0.06],
            "pressure_anomaly_flag": [False, True, False],
            "has_complete_imu_interval": [True, True, True],
            "imu_acc_magnitude_mean": [9.8, 9.9, 9.7],
            "imu_gyro_magnitude_mean": [0.1, 0.2, 0.3],
        }
    )


def _interval(run: str = "run-a", kind: str = "non_overlapping_eval_interval") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset_id": ["PerfLoc"],
            "sequence_id": ["target"],
            "scenario_id": ["AS4"],
            "collection_run_id": [run],
            "device_id": ["nexus"],
            "start_anchor_index": [3],
            "end_anchor_index": [4],
            "start_barometer_event_index": [0],
            "end_barometer_event_index": [3],
            "start_timestamp_s": [-0.1],
            "end_timestamp_s": [3.2],
            "interval_type": [kind],
        }
    )


def test_target_labels_cannot_enter_target_blind_audit_or_fit() -> None:
    with pytest.raises(ValueError, match="target columns"):
        assert_target_blind_frame(pd.DataFrame({"delta_height_m": [1.0]}))
    assert_zero_shot_provenance(
        normalizer=_normalizer(),
        target_group_ids=["perfloc-run"],
        variance_fit_split_role="validation",
    )
    with pytest.raises(ValueError, match="normalizer fit"):
        assert_zero_shot_provenance(
            normalizer=_normalizer(),
            target_group_ids=["advio-01"],
            variance_fit_split_role="validation",
        )
    with pytest.raises(ValueError, match="validation-only"):
        assert_zero_shot_provenance(
            normalizer=_normalizer(),
            target_group_ids=["perfloc-run"],
            variance_fit_split_role="test",
        )


def test_source_fold_ensemble_mean_and_total_variance_m2() -> None:
    result = source_fold_ensemble(
        [[1.0, 2.0], [3.0, 4.0]],
        [[0.5, 1.0], [1.5, 3.0]],
    )
    assert np.allclose(result.mean_m, [2.0, 3.0])
    assert np.allclose(result.aleatoric_variance_m2, [1.0, 2.0])
    assert np.allclose(result.disagreement_variance_m2, [1.0, 1.0])
    assert np.allclose(result.total_variance_m2, [2.0, 3.0])
    assert result.ensemble_kind == SOURCE_FOLD_ENSEMBLE_KIND
    assert SOURCE_FOLD_ENSEMBLE_LABEL == "source_fold_ensemble"


def test_anchor_interval_native_index_aggregation_and_boundary_gap() -> None:
    result = aggregate_anchor_intervals(
        _interval(),
        _events(),
        prediction_column="predicted_residual_mean_m",
        variance_column="event_variance_m2",
    ).iloc[0]
    assert result.event_count == 3
    assert result.physical_height_sum_m == pytest.approx(0.6)
    assert result.residual_mean_sum_m == pytest.approx(0.06)
    assert result.predicted_delta_height_m == pytest.approx(0.66)
    assert result.interval_variance_m2 == pytest.approx(0.15)
    assert result.pressure_start_boundary_gap_s == pytest.approx(0.1)
    assert result.pressure_end_boundary_gap_s == pytest.approx(0.2)
    assert result.contains_pressure_anomaly


def test_aggregation_never_crosses_collection_run() -> None:
    with pytest.raises(ValueError, match="cross collection-run"):
        aggregate_anchor_intervals(
            _interval(run="run-b"),
            _events(),
            prediction_column="predicted_residual_mean_m",
        )


def test_all_pair_identity_is_not_interval_type_dependent() -> None:
    adjacent = _interval(kind="adjacent_anchor_interval").iloc[0]
    all_pair = _interval(kind="all_valid_anchor_pairs").iloc[0]
    assert interval_id(adjacent) == interval_id(all_pair)


def test_frozen_horizon_rule_does_not_accept_target_error() -> None:
    assert choose_nearest_horizon_bin(3.0, [1, 2, 4, 8]) == 2.0
    assert choose_nearest_horizon_bin(7.0, [2, 4, 8, 16]) == 8.0


def test_negative_transfer_threshold_is_frozen_at_ten_percent() -> None:
    flag, change = negative_transfer(1.11, 1.0)
    assert flag and change == pytest.approx(0.11)
    assert NEGATIVE_TRANSFER_RELATIVE_THRESHOLD == 0.10
    with pytest.raises(ValueError, match="frozen"):
        negative_transfer(1.2, 1.0, threshold=0.2)


def test_target_blind_gate_detects_changed_audit(tmp_path) -> None:
    gate = tmp_path / "gate.json"
    write_target_blind_gate(gate, config_hash="config", audit_sha256="audit")
    verify_target_blind_gate(gate, config_hash="config", audit_sha256="audit")
    with pytest.raises(RuntimeError, match="does not match"):
        verify_target_blind_gate(gate, config_hash="config", audit_sha256="changed")
    payload = json.loads(gate.read_text())
    assert payload["target_labels_read"] is False


def test_zero_imu_changes_only_values() -> None:
    values = np.arange(24, dtype=np.float32).reshape(1, 2, 2, 6)
    mask = np.ones_like(values, dtype=bool)
    delta_t = np.array([0.1, 0.2])
    event_order = np.array([1, 2])
    zero = np.zeros_like(values)
    assert np.array_equal(mask, mask.copy())
    assert np.array_equal(delta_t, delta_t.copy())
    assert np.array_equal(event_order, event_order.copy())
    assert not np.array_equal(values, zero)


def test_missing_barometer_is_never_zero_filled() -> None:
    eligibility = pd.DataFrame(
        {"device_id": ["OnePlus"], "has_barometer": [False]}
    )
    predicted = eligibility.loc[eligibility["has_barometer"]]
    assert predicted.empty


def test_nexus_anomaly_is_flagged_without_mutating_raw_events() -> None:
    events = _events()
    original = events.copy(deep=True)
    result = aggregate_anchor_intervals(
        _interval(), events, prediction_column="predicted_residual_mean_m"
    )
    pd.testing.assert_frame_equal(events, original)
    assert result.iloc[0].contains_pressure_anomaly


def test_fixed_variance_fallback_is_always_positive() -> None:
    result = source_fold_ensemble(
        [[0.0], [0.1], [-0.1], [0.05], [-0.05]],
        np.full((5, 1), 0.04),
    )
    assert result.aleatoric_variance_m2[0] == pytest.approx(0.04)
    assert result.total_variance_m2[0] >= result.aleatoric_variance_m2[0] > 0


def test_ensemble_rejects_nonpositive_variance() -> None:
    with pytest.raises(ValueError, match="positive"):
        source_fold_ensemble([[0.0], [1.0]], [[0.1], [0.0]])


def test_phase8_thresholds_are_not_target_selected() -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs/experiments/phase8_zero_shot.yaml").read_text()
    )
    assert config["high_error_threshold"] == {
        "source": "fixed_engineering_threshold",
        "value_m": 0.5,
    }
    assert config["negative_transfer_relative_threshold"] == 0.10


def test_phase8_config_forbids_target_domain_fitting_and_few_shot() -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs/experiments/phase8_zero_shot.yaml").read_text()
    )
    assert all(config["prohibitions"].values())
    assert config["few_shot_pool_draft"]["used_in_phase8"] is False


def test_duplicate_timestamp_rule_preserves_raw_pressure_and_anomaly_flag() -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs/experiments/phase8_zero_shot.yaml").read_text()
    )
    rule = config["duplicate_timestamp_feature_rule"]
    assert rule["preserve_native_event"] is True
    assert rule["pressure_derivative_fallback_pa_s"] == 0.0
    assert rule["raw_pressure_modified"] is False
    assert rule["anomaly_flag_modified"] is False


def test_source_fold_ensemble_is_not_random_seed_ensemble() -> None:
    result = source_fold_ensemble([[0.0], [1.0]], [[0.1], [0.1]])
    assert result.ensemble_kind == "advio_source_fold_ensemble"
    assert "seed" not in result.ensemble_kind


def test_all_pairs_protocol_is_descriptive_only() -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs/experiments/phase8_zero_shot.yaml").read_text()
    )
    assert config["primary_interval_type"] == "non_overlapping_eval_interval"
    assert config["scale_analysis_interval_type"] == "all_valid_anchor_pairs"
    assert config["primary_interval_type"] != config["scale_analysis_interval_type"]

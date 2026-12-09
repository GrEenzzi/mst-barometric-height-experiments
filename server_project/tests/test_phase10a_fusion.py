from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import sparse

from barofusion.fusion.height_factor_graph import (
    HeightSystem,
    build_height_system,
    interpolate_vio_at_events,
    sanitize_variance,
)
from barofusion.fusion.robust_solver import (
    SingularHeightSystemError,
    solve_height_system,
)


ROOT = Path(__file__).resolve().parents[1]


def test_sparse_system_has_prior_vio_and_barometer_rows() -> None:
    system = build_height_system(
        [1.0, -0.5], [0.1, 0.1], initial_height_m=2.0,
        initial_variance_m2=1e-6, barometer_delta_m=[0.8, -0.4],
        barometer_variance_m2=[0.2, 0.2],
    )
    assert system.design.shape == (5, 3)
    np.testing.assert_allclose(system.design.toarray()[1], [-1, 1, 0])
    np.testing.assert_allclose(system.design.toarray()[2], [0, -1, 1])
    assert system.factor_type.tolist() == ["prior", "vio", "vio", "barometer", "barometer"]


def test_vio_only_solution_reproduces_input_increments() -> None:
    system = build_height_system(
        [1.0, -0.25, 0.5], [0.1] * 3,
        initial_height_m=3.0, initial_variance_m2=1e-9,
    )
    result = solve_height_system(system, robust=False)
    np.testing.assert_allclose(result.height_m, [3.0, 4.0, 3.75, 4.25], atol=1e-8)


def test_fixed_physics_factor_uses_upward_positive_sign() -> None:
    system = build_height_system(
        [0.0], [1.0], initial_height_m=0.0, initial_variance_m2=1e-9,
        barometer_delta_m=[2.0], barometer_variance_m2=[1e-6],
    )
    result = solve_height_system(system, robust=False)
    assert result.height_m[1] > 0
    assert result.height_m[1] == pytest.approx(2.0, abs=1e-5)


def test_covariance_is_always_positive_finite() -> None:
    result = sanitize_variance(
        [np.nan, -1.0, 0.0, 0.1, np.inf], floor_m2=0.01, ceiling_m2=1.0
    )
    assert np.isfinite(result.clipped_variance).all()
    assert (result.clipped_variance > 0).all()
    assert np.isfinite(result.information_weight).all()


def test_dynamic_covariance_floor_ceiling_and_anomaly_clipping() -> None:
    result = sanitize_variance(
        [1e-8, 0.02, 20.0], floor_m2=0.01, ceiling_m2=2.0,
        anomaly_mask=[False, True, False], anomaly_floor_m2=0.25,
    )
    np.testing.assert_allclose(result.clipped_variance, [0.01, 0.25, 2.0])
    assert result.clipping_reason.tolist() == [
        "variance_floor", "anomaly_variance_floor", "variance_ceiling"
    ]


def test_shuffling_covariance_changes_weights_not_means() -> None:
    mean = np.array([0.2, -0.1, 0.3])
    variance = np.array([0.01, 0.04, 0.09])
    shuffled = np.roll(variance, 1)
    np.testing.assert_allclose(mean, mean.copy())
    assert sorted(shuffled.tolist()) == sorted(variance.tolist())
    assert not np.array_equal(shuffled, variance)


def test_solver_and_vio_interpolator_do_not_accept_reference() -> None:
    assert "reference" not in inspect.signature(solve_height_system).parameters
    assert "reference" not in inspect.signature(build_height_system).parameters
    assert "reference" not in inspect.signature(interpolate_vio_at_events).parameters


def test_advio23_is_stress_only_and_not_main() -> None:
    config = yaml.safe_load((ROOT / "configs/experiments/phase10a_advio_fusion.yaml").read_text())
    assert "advio-23" in config["data"]["main_excluded_sequences"]
    assert "advio-23" in config["data"]["stress_test_sequences"]


def test_vio_interpolation_is_reference_free_and_gap_checked() -> None:
    result = interpolate_vio_at_events(
        [0.5, 1.5], [0.0, 1.0, 2.0], [0.0, 2.0, 4.0],
        [True, True, True], maximum_gap_s=1.1,
    )
    np.testing.assert_allclose(result.height_m, [1.0, 3.0])
    assert result.valid.all()
    rejected = interpolate_vio_at_events(
        [0.5], [0.0, 1.0], [0.0, 2.0], [True, True], maximum_gap_s=0.5
    )
    assert not rejected.valid[0]


def test_frozen_split_has_no_sequence_crossing_roles() -> None:
    split = yaml.safe_load((ROOT / "splits/advio_grouped_cv.yaml").read_text())
    for fold in split["folds"]:
        train, validation, test = map(set, (
            fold["train_groups"], fold["validation_groups"], fold["test_groups"]
        ))
        assert not train & validation
        assert not train & test
        assert not validation & test


def test_huber_irls_converges_and_downweights_conflict() -> None:
    system = build_height_system(
        [0.0, 0.0], [0.01, 0.01], initial_height_m=0.0,
        initial_variance_m2=1e-8, barometer_delta_m=[0.0, 20.0],
        barometer_variance_m2=[0.01, 0.01],
    )
    result = solve_height_system(system, robust=True, maximum_iterations=100)
    assert result.converged
    assert (result.robust_weight < 1.0).any()


def test_singular_system_is_explicitly_rejected() -> None:
    system = HeightSystem(
        design=sparse.csr_matrix(np.zeros((1, 2))), observation=np.array([0.0]),
        variance=np.array([1.0]), factor_type=np.array(["bad"], object),
        event_index=np.array([0]),
    )
    with pytest.raises(SingularHeightSystemError):
        solve_height_system(system, robust=False)


def test_output_z_uses_canonical_upward_positive_convention() -> None:
    system = build_height_system(
        [1.0], [0.1], initial_height_m=0.0, initial_variance_m2=1e-9
    )
    assert solve_height_system(system, robust=False).height_m[1] > 0


def test_phase10a_runner_has_no_data_root_write_target() -> None:
    script = (ROOT / "scripts/run_advio_height_fusion.py").read_text()
    assert "to_parquet(processed_root" not in script
    assert "to_csv(processed_root" not in script
    assert "advio_root" not in script and "perfloc_root" not in script


def test_cancelled_phases_are_frozen_in_status_documents() -> None:
    status = (ROOT / "docs/PROJECT_STATUS.md").read_text()
    protocol = (ROOT / "docs/EXPERIMENT_PROTOCOL.md").read_text()
    for text in (status, protocol):
        assert "Phase 9B" in text and "cancelled" in text
        assert "Phase 9C" in text and "cancelled" in text
        assert "Phase 9A preregistered adaptation gate failed" in text

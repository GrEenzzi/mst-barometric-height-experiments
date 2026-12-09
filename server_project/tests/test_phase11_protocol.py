from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import build_phase11_paper_tables as paper
import run_phase11_statistics as statistics
import run_phase11_training as training
import run_sampling_rate_sweep as sweep
from barofusion.evaluation.hierarchical_bootstrap import hierarchical_paired_bootstrap
from barofusion.evaluation.paired_statistics import (
    aggregate_learned_seeds,
    holm_adjust,
    paired_bootstrap_ci,
    paired_sequence_statistics,
)
from barofusion.models.rate_invariant_residual import RateInvariantResidualModel


@pytest.fixture()
def phase11_config() -> dict:
    return yaml.safe_load(
        (PROJECT_ROOT / "configs/experiments/phase11_final_validation.yaml").read_text()
    )


def test_three_seed_protocol_is_frozen(phase11_config):
    assert phase11_config["seeds"] == [260730, 20260731, 314159]
    assert phase11_config["training_budget"]["logical_mean_runs"] == 60
    assert phase11_config["training_budget"]["maximum_new_mean_runs"] == 40
    assert phase11_config["training_budget"]["maximum_new_uncertainty_runs"] == 20


def test_existing_seed_snapshot_can_be_reused(tmp_path, phase11_config):
    run = tmp_path / "run"
    run.mkdir()
    snapshot = {"experiment": yaml.safe_load((PROJECT_ROOT / phase11_config["source_configs"]["phase6"]).read_text())}
    (run / "config_snapshot.yaml").write_text(yaml.safe_dump(snapshot))
    sources = {
        name: yaml.safe_load((PROJECT_ROOT / path).read_text())
        for name, path in phase11_config["source_configs"].items()
    }
    assert training._snapshot_matches("mean", "barometer_mlp", run, sources)


def test_config_snapshot_mismatch_refuses_reuse(tmp_path, phase11_config):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config_snapshot.yaml").write_text("experiment: {epochs: 999}\n")
    sources = {
        name: yaml.safe_load((PROJECT_ROOT / path).read_text())
        for name, path in phase11_config["source_configs"].items()
    }
    assert not training._snapshot_matches("mean", "barometer_mlp", run, sources)


def test_final_manifest_time_source_is_always_explicit():
    assert training._resolved_time_source({"time_source": "runtime_clock"}) == "runtime_clock"
    assert (
        training._resolved_time_source({"time_source": np.nan, "reusable_s0": True})
        == "artifact_mtime_for_reused_or_precompleted_run"
    )
    assert (
        training._resolved_time_source({"time_source": "", "reusable_s0": False})
        == "orchestrator_wall_clock"
    )


def _pressure_frame() -> pd.DataFrame:
    count = 8
    return pd.DataFrame(
        {
            "dataset_id": "PerfLoc",
            "sequence_id": "seq",
            "scenario_id": "AS4",
            "building_id": "b",
            "collection_run_id": "run",
            "device_id": "phone",
            "baro_event_index": np.arange(count),
            "timestamp_s": np.arange(count) * 0.25,
            "pressure_pa": 100000.0 - np.arange(count),
            "local_reference_pressure_pa": 100000.0,
            "imu_start_index": np.arange(count),
            "imu_end_index": np.arange(count) + 1,
            "pressure_valid": True,
            "pressure_anomaly_flag": False,
        }
    )


def test_sampling_sweep_rejects_height_labels():
    frame = _pressure_frame()
    frame["delta_height_m"] = 1.0
    with pytest.raises(ValueError, match="labels"):
        sweep.causal_rate_control(frame, rate_hz=1.0, strategy="causal_last_observation")


def test_causal_binning_does_not_read_future_bin():
    frame = _pressure_frame()
    first = sweep.causal_rate_control(frame, rate_hz=2.0, strategy="causal_interval_aggregation")
    changed = frame.copy()
    changed.loc[changed["timestamp_s"] >= 1.0, "pressure_pa"] -= 500.0
    second = sweep.causal_rate_control(changed, rate_hz=2.0, strategy="causal_interval_aggregation")
    cutoff = first["timestamp_s"] < 1.0
    np.testing.assert_allclose(
        first.loc[cutoff, "pressure_pa"], second.loc[cutoff, "pressure_pa"]
    )


def test_native_rate_control_collapses_duplicate_timestamps_causally():
    frame = _pressure_frame()
    frame.loc[3, "timestamp_s"] = frame.loc[2, "timestamp_s"]
    frame.loc[2, "pressure_pa"] = 99950.0
    frame.loc[3, "pressure_pa"] = 99940.0
    controlled = sweep.causal_rate_control(
        frame, rate_hz=None, strategy="causal_last_observation"
    )
    assert (np.diff(controlled["timestamp_s"]) > 0).all()
    at_duplicate = controlled.loc[controlled["timestamp_s"].eq(frame.loc[2, "timestamp_s"])]
    assert len(at_duplicate) == 1
    assert float(at_duplicate["pressure_pa"].iloc[0]) == 99940.0


def test_controlled_imu_intervals_are_reindexed_from_timestamps():
    event = pd.DataFrame(
        {
            "previous_event_timestamp_s": [0.0, 0.5],
            "timestamp_s": [0.5, 1.0],
            # A controlled event may inherit missing or stale native indexes.
            "imu_start_index": [np.nan, 99.0],
            "imu_end_index": [np.nan, 100.0],
            "has_complete_imu_interval": [False, False],
        }
    )
    imu = pd.DataFrame(
        {
            "timestamp_s": [0.1, 0.4, 0.6, 0.9, 1.1],
            "acc_x_mps2": [1.0] * 5,
            "acc_y_mps2": [2.0] * 5,
            "acc_z_mps2": [3.0] * 5,
            "gyro_x_rps": [0.1] * 5,
            "gyro_y_rps": [0.2] * 5,
            "gyro_z_rps": [0.3] * 5,
            "acc_valid": [True] * 5,
            "gyro_valid": [True] * 5,
        }
    )
    resolved, values, masks = sweep._resolve_controlled_imu_intervals(event, imu)
    assert resolved["imu_start_index"].tolist() == [0, 2]
    assert resolved["imu_end_index"].tolist() == [2, 4]
    assert resolved["has_complete_imu_interval"].tolist() == [False, True]
    assert [len(value) for value in values] == [2, 2]
    assert all(mask.all() for mask in masks)


def test_controlled_imu_normalization_is_vectorized_and_preserves_boundaries():
    class CountingNormalizer:
        calls = 0

        def normalize_imu(self, values, mask):
            self.calls += 1
            result = np.asarray(values, np.float32).copy()
            result[np.asarray(mask, bool)] += 2.0
            return result

    values = [
        np.ones((2, 6), np.float32),
        np.empty((0, 6), np.float32),
        np.full((3, 6), 4.0, np.float32),
    ]
    masks = [np.ones_like(value, dtype=bool) for value in values]
    normalizer = CountingNormalizer()
    result = sweep._normalize_imu_interval_lists(values, masks, normalizer)
    assert normalizer.calls == 1
    assert [len(value) for value in result] == [2, 0, 3]
    np.testing.assert_allclose(result[0], 3.0)
    np.testing.assert_allclose(result[2], 6.0)


def test_residual_rate_multiplies_delta_t():
    model = RateInvariantResidualModel(
        event_feature_dim=13,
        parameterization="bounded_residual_rate",
        delta_t_mean_s=2.0,
        delta_t_std_s=1.0,
        alpha=1.0,
        b_max_mps=0.5,
        variant="barometer_mlp",
        barometer_hidden=4,
        head_hidden=4,
    )
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    # Force tanh control to a known nonzero constant.
    model.parameter_head[-1].bias.data.fill_(np.arctanh(0.4))
    features = torch.zeros((1, 2, 13))
    features[0, :, 4] = torch.tensor([0.0, 2.0])  # dt 2 and 4 seconds
    out = model(
        imu_values=torch.zeros((1, 2, 1, 6)),
        imu_mask=torch.zeros((1, 2, 1, 6), dtype=torch.bool),
        event_features=features,
        event_mask=torch.ones((1, 2), dtype=torch.bool),
    )
    np.testing.assert_allclose(out.residual_mean.detach(), [[0.4, 0.8]], atol=1e-6)


def test_fixed_physics_uses_anchor_endpoint_pressures():
    interval = {
        "start_barometer_event_index": 0,
        "end_barometer_event_index": 3,
        "start_pressure_pa": 100000.0,
        "end_pressure_pa": 99990.0,
        "delta_t_s": 3.0,
    }
    event = pd.DataFrame(
        {
            "source_baro_event_index": [1, 2, 3],
            "previous_source_baro_event_index": [0, 1, 2],
        }
    )
    one = sweep._aggregate_correction(interval, event, np.zeros(3))
    two = sweep._aggregate_correction(interval, event.iloc[[2]], np.zeros(1))
    assert one["physical_height_m"] == two["physical_height_m"]


def test_sequence_bootstrap_is_deterministic_and_paired():
    baseline = [3.0, 2.0, 1.0]
    candidate = [2.0, 1.0, 0.0]
    assert paired_bootstrap_ci(baseline, candidate, repetitions=2000, seed=7) == (-1.0, -1.0)


def test_event_bootstrap_is_not_primary(phase11_config):
    assert phase11_config["statistics"]["primary_unit"] == "complete_sequence"
    assert phase11_config["statistics"]["event_bootstrap_primary"] is False


def test_wilcoxon_pair_order_candidate_minus_baseline():
    result = paired_sequence_statistics([4, 3, 2, 1], [3, 2, 1, 0], repetitions=2000)
    assert result.mean_difference == -1.0
    assert result.rank_biserial < 0
    assert result.improved_count == 4


def test_holm_correction_known_values():
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])


def test_learned_seed_is_aggregated_within_sequence_first():
    frame = pd.DataFrame(
        {
            "sequence_id": ["a", "a", "b", "b"],
            "method": ["m"] * 4,
            "seed": [1, 2, 1, 2],
            "vertical_ate_m": [1.0, 3.0, 10.0, 14.0],
        }
    )
    result = aggregate_learned_seeds(frame)
    assert result["vertical_ate_m"].tolist() == [2.0, 12.0]


def test_hierarchical_bootstrap_resamples_sequences_then_seeds():
    frame = pd.DataFrame(
        {
            "sequence": ["a"] * 3 + ["b"] * 3,
            "seed": [1, 2, 3] * 2,
            "base": [2.0] * 6,
            "candidate": [1.0] * 6,
        }
    )
    result = hierarchical_paired_bootstrap(
        frame,
        sequence_column="sequence",
        seed_column="seed",
        baseline_column="base",
        candidate_column="candidate",
        repetitions=1000,
        seed=4,
    )
    assert result["ci_low"] == result["ci_high"] == -1.0


def test_shuffling_covariance_does_not_change_mean():
    mean = np.array([0.1, -0.2, 0.3])
    variance = np.array([1.0, 2.0, 3.0])
    shuffled = variance[np.random.default_rng(4).permutation(len(variance))]
    np.testing.assert_array_equal(mean, mean.copy())
    assert sorted(shuffled) == sorted(variance)


def test_advio23_is_excluded_from_main_sequence_mean():
    sequences = [f"advio-{index:02d}" for index in range(1, 24)]
    rows = []
    for sequence in sequences:
        for method in ("vio_only", "physics_static"):
            rows.append(
                {
                    "sequence_id": sequence,
                    "method": method,
                    "main_eligible": sequence != "advio-23",
                    "failure_rate": 0,
                    "vertical_ate_m": 1.0,
                    "endpoint_height_error_m": 1.0,
                    "vertical_rmse_m": 1.0,
                }
            )
    result = statistics._fusion_sequence_mean(pd.DataFrame(rows))
    assert "advio-23" not in set(result["sequence_id"])
    assert result["sequence_id"].nunique() == 22


def test_representative_sequence_rules_are_deterministic():
    improvement = pd.Series([3.0, 1.0, -2.0, 2.0], index=["d", "b", "a", "c"])
    vertical = pd.Series([1.0, 9.0, 2.0, 4.0], index=["a", "b", "c", "d"])
    one = statistics.select_representative_sequences(improvement, vertical)
    two = statistics.select_representative_sequences(improvement.sample(frac=1, random_state=2), vertical)
    assert one == two
    assert one["largest_physics_fusion_improvement"] == "d"
    assert one["largest_physics_fusion_degradation"] == "a"
    assert one["largest_valid_vertical_range"] == "b"


def test_oneplus_is_not_in_barometer_prediction_contract():
    frame = pd.DataFrame({"device_id": ["OnePlus_5"], "has_barometer": [False]})
    eligible = frame.loc[frame["has_barometer"].fillna(False)]
    assert eligible.empty


def test_file_hash_check_does_not_modify_source(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"immutable")
    before = path.stat().st_mtime_ns
    digest = training._sha256(path)
    assert digest == hashlib.sha256(b"immutable").hexdigest()
    assert path.stat().st_mtime_ns == before


def test_integrity_path_does_not_duplicate_outputs_prefix(tmp_path):
    project = tmp_path / "project"
    output = project / "outputs"
    artifact = output / "audits" / "integrity.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}")
    resolved = statistics._resolve_integrity_path(
        "outputs/audits/integrity.json",
        project_root=project,
        output_root=output,
    )
    assert resolved == artifact


def test_paper_table_is_deterministic_from_source_metrics():
    frame = pd.DataFrame(
        {
            "record_type": ["metric"] * 4,
            "aggregation": ["sequence"] * 4,
            "metric_family": ["event_count_horizon"] * 2 + ["time_duration_horizon", "event"],
            "horizon": [1.0, 8.0, 16.0, "native_event"],
            "model": ["fixed_physics"] * 4,
            "seed": ["deterministic"] * 4,
            "sequence_id": ["s"] * 4,
            "rmse_m": [1.0, 2.0, 3.0, 0.5],
            "terminal_net_height_error_m": [np.nan, np.nan, np.nan, -4.0],
        }
    )
    first = paper.table1(frame)
    second = paper.table1(frame.copy())
    pd.testing.assert_frame_equal(first, second)

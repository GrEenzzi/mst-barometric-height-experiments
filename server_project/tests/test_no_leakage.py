from pathlib import Path

import pandas as pd
import pytest
import yaml

from barofusion.splits.grouped_splits import (
    assert_anchor_calibration_disjoint,
    assert_horizons_do_not_cross_split,
    build_advio_manual_folds,
    build_perfloc_leave_one_run_out,
    validate_three_way_folds,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_complete_advio_sequences_do_not_cross_roles():
    assignment = {
        0: ["s1", "s2"],
        1: ["s3", "s4"],
        2: ["s5", "s6"],
    }
    folds = build_advio_manual_folds(assignment)
    validate_three_way_folds(
        folds, universe={f"s{index}" for index in range(1, 7)}
    )
    for fold in folds:
        roles = [
            set(fold["train_groups"]),
            set(fold["validation_groups"]),
            set(fold["test_groups"]),
        ]
        assert not roles[0] & roles[1]
        assert not roles[0] & roles[2]
        assert not roles[1] & roles[2]


def test_complete_perfloc_runs_and_all_devices_inherit_role():
    scenarios = {"r1": "AS4", "r2": "AS4", "r3": "AS5", "r4": "AS5"}
    validation = {"r1": "r3", "r2": "r4", "r3": "r1", "r4": "r2"}
    folds = build_perfloc_leave_one_run_out(scenarios, validation)
    devices = pd.DataFrame(
        {
            "collection_run_id": ["r1", "r1", "r2", "r2", "r3", "r3", "r4", "r4"],
            "device_id": ["a", "b"] * 4,
        }
    )
    for fold in folds:
        role = {
            run: name
            for name, key in [
                ("train", "train_groups"),
                ("validation", "validation_groups"),
                ("test", "test_groups"),
            ]
            for run in fold[key]
        }
        assigned = devices["collection_run_id"].map(role)
        assert assigned.notna().all()
        assert (
            devices.assign(role=assigned)
            .groupby("collection_run_id")["role"]
            .nunique()
            .eq(1)
            .all()
        )


def test_overlapping_horizons_inherit_sequence_split():
    fold = {
        "fold_id": "f",
        "group_column": "sequence_id",
        "train_groups": ["s1"],
        "validation_groups": ["s2"],
        "test_groups": ["s3"],
    }
    horizons = pd.DataFrame(
        {
            "sequence_id": ["s1", "s1", "s3"],
            "start_event_index": [0, 1, 0],
            "end_event_index": [4, 5, 8],
        }
    )
    assert_horizons_do_not_cross_split(horizons, fold)
    bad = horizons.copy()
    bad["start_sequence_id"] = ["s1", "s2", "s3"]
    with pytest.raises(ValueError, match="outside"):
        assert_horizons_do_not_cross_split(bad, fold)


def test_anchor_calibration_and_test_intervals_are_disjoint():
    columns = {
        "device_id": ["d"],
        "start_anchor_index": [0],
        "end_anchor_index": [1],
    }
    calibration = pd.DataFrame({"collection_run_id": ["train"], **columns})
    test = pd.DataFrame({"collection_run_id": ["test"], **columns})
    assert_anchor_calibration_disjoint(calibration, test)
    overlapping = test.copy()
    overlapping["collection_run_id"] = "train"
    with pytest.raises(ValueError, match="overlap"):
        assert_anchor_calibration_disjoint(calibration, overlapping)


def test_frozen_split_policy_flags_if_outputs_exist():
    path = PROJECT_ROOT / "splits/advio_grouped_cv.yaml"
    if not path.exists():
        pytest.skip("Phase-5 split outputs not built")
    advio = yaml.safe_load(path.read_text())
    assert advio["status"] == "frozen_phase5"
    assert not advio["candidate_annotations_ground_truth"]
    for fold in advio["folds"]:
        assert len(fold["test_groups"]) in (4, 5)

    perfloc = yaml.safe_load(
        (PROJECT_ROOT / "splits/perfloc_leave_one_run_out.yaml").read_text()
    )
    for fold in perfloc["folds"]:
        assert len(fold["test_groups"]) == 1
        assert fold["all_devices_inherit_run_role"]

    paired = yaml.safe_load(
        (
            PROJECT_ROOT
            / "splits/perfloc_paired_leave_one_device_out.yaml"
        ).read_text()
    )
    assert not paired["independent_route_generalization"]
    assert all(
        fold["validation_core_barometer_eligible"]
        for fold in paired["folds"]
    )

    cross = yaml.safe_load(
        (PROJECT_ROOT / "splits/cross_dataset.yaml").read_text()
    )
    for fold in cross["advio_to_perfloc_zero_shot"]:
        assert not fold["target_normalizer_fit"]
        assert fold["source_normalizer_id"] == fold["fold_id"]
    for rotation in cross["perfloc_to_advio_zero_shot"]["source_rotations"]:
        assert not rotation["target_normalizer_fit"]


def test_phase5_real_indexes_special_cases_if_outputs_exist():
    paths_file = PROJECT_ROOT / "configs/paths.yaml"
    if not paths_file.exists():
        pytest.skip("server paths not available")
    processed = Path(yaml.safe_load(paths_file.read_text())["processed_root"])
    index_root = processed / "indexes"
    if not (index_root / "baro_events.parquet").exists():
        pytest.skip("Phase-5 indexes not built")
    events = pd.read_parquet(index_root / "baro_events.parquet")
    sparse = pd.read_parquet(index_root / "perfloc_anchor_intervals.parquet")
    assert not events["device_id"].astype(str).str.contains("OnePlus").any()
    assert not events["physics_calibration_used"].any()
    perf_events = events[events["dataset_id"] != "ADVIO"]
    assert not perf_events["target_available"].any()
    all_pairs = sparse[sparse["interval_type"] == "all_valid_anchor_pair"]
    assert not all_pairs["is_independent_eval_unit"].any()
    assert not all_pairs["eligible_for_core_dataloader"].any()
    assert (all_pairs["sample_weight"] == 0).all()
    oneplus = sparse[sparse["device_id"].astype(str).str.contains("OnePlus")]
    assert len(oneplus) > 0
    assert not oneplus["eligible_for_core_dataloader"].any()
    eligibility = pd.read_csv(
        Path(yaml.safe_load(paths_file.read_text())["output_root"])
        / "audits/sample_eligibility.csv"
    )
    advio_23 = eligibility[eligibility["sequence_id"] == "advio-23"].iloc[0]
    assert advio_23["eligible_for_advio_dense_training"]
    assert not advio_23["eligible_for_vio_fusion_later"]

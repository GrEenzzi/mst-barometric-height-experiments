"""Deterministic grouped split builders used by the frozen Phase-5 protocol."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def validate_three_way_folds(
    folds: list[dict[str, Any]],
    *,
    universe: set[str],
    require_test_partition: bool = True,
) -> None:
    """Validate disjoint complete-group train/validation/test roles."""

    test_counts: Counter[str] = Counter()
    for fold in folds:
        train = set(map(str, fold["train_groups"]))
        validation = set(map(str, fold["validation_groups"]))
        test = set(map(str, fold["test_groups"]))
        if train & validation or train & test or validation & test:
            raise ValueError(f"group leakage in fold {fold['fold_id']}")
        if train | validation | test != universe:
            raise ValueError(f"fold {fold['fold_id']} does not cover the universe")
        test_counts.update(test)
    if require_test_partition and (
        set(test_counts) != universe or any(count != 1 for count in test_counts.values())
    ):
        raise ValueError("test groups must partition the universe exactly once")


def build_advio_manual_folds(
    assignment: dict[int, list[str]],
) -> list[dict[str, Any]]:
    """Use the frozen deterministic assignment and rotate a complete val fold."""

    fold_ids = sorted(assignment)
    universe = {sequence for values in assignment.values() for sequence in values}
    if sum(map(len, assignment.values())) != len(universe):
        raise ValueError("an ADVIO sequence appears in multiple frozen folds")
    folds = []
    for fold_id in fold_ids:
        validation_fold = fold_ids[(fold_ids.index(fold_id) + 1) % len(fold_ids)]
        test = sorted(assignment[fold_id])
        validation = sorted(assignment[validation_fold])
        train = sorted(universe - set(test) - set(validation))
        folds.append(
            {
                "fold_id": f"advio_outer_{fold_id}",
                "train_groups": train,
                "validation_groups": validation,
                "test_groups": test,
                "group_column": "sequence_id",
                "overlapping_intervals_inherit_group": True,
            }
        )
    validate_three_way_folds(folds, universe=universe)
    return folds


def build_perfloc_leave_one_run_out(
    run_scenarios: dict[str, str],
    validation_mapping: dict[str, str],
) -> list[dict[str, Any]]:
    """Leave out one complete collection run and a second complete val run."""

    universe = set(run_scenarios)
    folds = []
    for test_run in sorted(universe):
        validation_run = validation_mapping[test_run]
        if validation_run == test_run or validation_run not in universe:
            raise ValueError("invalid PerfLoc validation run mapping")
        train = sorted(universe - {test_run, validation_run})
        folds.append(
            {
                "fold_id": f"perfloc_test_{test_run}",
                "train_groups": train,
                "validation_groups": [validation_run],
                "test_groups": [test_run],
                "group_column": "collection_run_id",
                "test_scenario": run_scenarios[test_run],
                "independent_run_generalization": True,
                "all_devices_inherit_run_role": True,
            }
        )
    validate_three_way_folds(folds, universe=universe)
    return folds


def build_paired_leave_one_device_out(
    run_devices: dict[str, list[str]],
    barometer_devices: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Build same-route device folds with a barometer-valid validation device."""

    folds = []
    for run_id, values in sorted(run_devices.items()):
        devices = sorted(set(values))
        barometer = sorted(set(barometer_devices[run_id]))
        if len(devices) < 2 or len(barometer) < 2:
            continue
        for test_device in devices:
            validation_candidates = [
                device for device in barometer if device != test_device
            ]
            validation = validation_candidates[0]
            train = sorted(set(devices) - {test_device, validation})
            folds.append(
                {
                    "fold_id": f"{run_id}__test__{test_device}",
                    "collection_run_id": run_id,
                    "train_groups": train,
                    "validation_groups": [validation],
                    "test_groups": [test_device],
                    "group_column": "device_id",
                    "test_core_barometer_eligible": test_device in barometer,
                    "validation_core_barometer_eligible": True,
                    "independent_route_generalization": False,
                    "oneplus_inherits_split_but_is_not_core_baro": True,
                }
            )
    return folds


def group_role_map(fold: dict[str, Any]) -> dict[str, str]:
    role = {}
    for name, key in (
        ("train", "train_groups"),
        ("validation", "validation_groups"),
        ("test", "test_groups"),
    ):
        for group in fold[key]:
            if str(group) in role:
                raise ValueError(f"duplicate group role for {group}")
            role[str(group)] = name
    return role


def assert_frame_respects_fold(
    frame: pd.DataFrame,
    fold: dict[str, Any],
    *,
    group_column: str | None = None,
) -> None:
    """Assert every row inherits exactly one complete-group role."""

    column = group_column or fold["group_column"]
    roles = group_role_map(fold)
    observed = set(frame[column].astype(str).unique())
    unknown = observed - set(roles)
    if unknown:
        raise ValueError(f"rows contain groups absent from split: {sorted(unknown)}")
    assigned = frame[column].astype(str).map(roles)
    if assigned.isna().any():
        raise ValueError("some indexed rows have no split role")


def assert_horizons_do_not_cross_split(
    horizons: pd.DataFrame, fold: dict[str, Any]
) -> None:
    """Overlapping horizons are safe only because complete sequence owns each row."""

    assert_frame_respects_fold(horizons, fold, group_column="sequence_id")
    if "start_sequence_id" in horizons and not (
        horizons["start_sequence_id"] == horizons["sequence_id"]
    ).all():
        raise ValueError("horizon starts outside its owning sequence")
    if "end_sequence_id" in horizons and not (
        horizons["end_sequence_id"] == horizons["sequence_id"]
    ).all():
        raise ValueError("horizon ends outside its owning sequence")


def assert_anchor_calibration_disjoint(
    calibration_intervals: pd.DataFrame,
    test_intervals: pd.DataFrame,
) -> None:
    """Reject group overlap and any explicit anchor-pair reuse."""

    calibration_runs = set(
        calibration_intervals["collection_run_id"].astype(str).unique()
    )
    test_runs = set(test_intervals["collection_run_id"].astype(str).unique())
    if calibration_runs & test_runs:
        raise ValueError("anchor calibration and test collection runs overlap")
    identifier_columns = [
        "collection_run_id",
        "device_id",
        "start_anchor_index",
        "end_anchor_index",
    ]
    calibration_ids = set(
        map(tuple, calibration_intervals[identifier_columns].astype(str).to_numpy())
    )
    test_ids = set(
        map(tuple, test_intervals[identifier_columns].astype(str).to_numpy())
    )
    if calibration_ids & test_ids:
        raise ValueError("anchor calibration interval is reused in test")


def write_split_yaml(payload: dict[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    )

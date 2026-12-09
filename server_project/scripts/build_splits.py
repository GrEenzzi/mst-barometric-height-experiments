#!/usr/bin/env python3
"""Freeze Phase-5 grouped splits, normalizers, and audit distributions."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.datasets.samplers import GroupedSampler, sampler_balance_frame
from barofusion.preprocessing.normalization import fit_normalizer_from_processed
from barofusion.splits.grouped_splits import (
    assert_anchor_calibration_disjoint,
    assert_horizons_do_not_cross_split,
    build_advio_manual_folds,
    build_paired_leave_one_device_out,
    build_perfloc_leave_one_run_out,
    write_split_yaml,
)

ADVIO_ASSIGNMENT = {
    0: ["advio-01", "advio-05", "advio-22", "advio-15"],
    1: ["advio-04", "advio-14", "advio-20", "advio-06"],
    2: ["advio-07", "advio-13", "advio-21", "advio-02", "advio-12"],
    3: ["advio-08", "advio-18", "advio-16", "advio-11", "advio-03"],
    4: ["advio-09", "advio-19", "advio-17", "advio-23", "advio-10"],
}
PERFLOC_VALIDATION_MAPPING = {
    "perfloc-additional-as4-2017101603": "perfloc-additional-as5-2017111702",
    "perfloc-additional-as4-2017111601": "perfloc-additional-as5-2017111703",
    "perfloc-additional-as5-2017111702": "perfloc-additional-as4-2017101603",
    "perfloc-additional-as5-2017111703": "perfloc-additional-as4-2017111601",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    return parser.parse_args()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def current_git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def advio_sequence_statistics(
    processed_root: Path, events: pd.DataFrame
) -> pd.DataFrame:
    valid_event_counts = (
        events.loc[events["dataset_id"] == "ADVIO"]
        .groupby("sequence_id")["event_training_valid"]
        .sum()
        .astype(int)
        .to_dict()
    )
    rows = []
    for path in sorted((processed_root / "advio").iterdir()):
        barometer = pd.read_parquet(path / "barometer.parquet")
        reference = pd.read_parquet(path / "dense_reference.parquet")
        candidates = pd.read_parquet(path / "events.parquet")
        rows.append(
            {
                "sequence_id": path.name,
                "reference_z_range_m": float(
                    reference["z_m"].max() - reference["z_m"].min()
                ),
                "pressure_range_pa": float(
                    barometer["pressure_pa"].max()
                    - barometer["pressure_pa"].min()
                ),
                "barometer_event_count": len(barometer) - 1,
                "valid_barometer_event_count": valid_event_counts[path.name],
                "candidate_interval_count": len(candidates),
                "candidate_stairs_count": int(
                    (candidates["candidate_label"] == "stairs").sum()
                ),
                "candidate_elevator_count": int(
                    (candidates["candidate_label"] == "elevator").sum()
                ),
                "candidate_escalator_count": int(
                    (candidates["candidate_label"] == "escalator").sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def split_summary_rows(
    advio_folds: list[dict[str, Any]],
    perfloc_folds: list[dict[str, Any]],
    advio_stats: pd.DataFrame,
    sparse: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    for fold in advio_folds:
        for role, key in (
            ("train", "train_groups"),
            ("validation", "validation_groups"),
            ("test", "test_groups"),
        ):
            subset = advio_stats.loc[
                advio_stats["sequence_id"].isin(fold[key])
            ]
            rows.append(
                {
                    "dataset_id": "ADVIO",
                    "protocol": "manual_balanced_grouped_5fold",
                    "fold_id": fold["fold_id"],
                    "role": role,
                    "group_count": len(subset),
                    "device_sequence_count": len(subset),
                    "barometer_event_count": int(
                        subset["barometer_event_count"].sum()
                    ),
                    "valid_barometer_event_count": int(
                        subset["valid_barometer_event_count"].sum()
                    ),
                    "reference_z_range_sum_m": float(
                        subset["reference_z_range_m"].sum()
                    ),
                    "reference_z_range_min_m": float(
                        subset["reference_z_range_m"].min()
                    ),
                    "reference_z_range_max_m": float(
                        subset["reference_z_range_m"].max()
                    ),
                    "pressure_range_sum_pa": float(
                        subset["pressure_range_pa"].sum()
                    ),
                    "substantial_vertical_sequence_count": int(
                        (subset["reference_z_range_m"] >= 3.0).sum()
                    ),
                    "candidate_interval_count_qa_only": int(
                        subset["candidate_interval_count"].sum()
                    ),
                    "candidate_stairs_count_qa_only": int(
                        subset["candidate_stairs_count"].sum()
                    ),
                    "candidate_elevator_count_qa_only": int(
                        subset["candidate_elevator_count"].sum()
                    ),
                    "candidate_escalator_count_qa_only": int(
                        subset["candidate_escalator_count"].sum()
                    ),
                    "candidate_annotations_ground_truth": False,
                }
            )
    sequence_meta = sparse[
        [
            "sequence_id",
            "collection_run_id",
            "device_id",
            "scenario_id",
            "has_barometer",
        ]
    ].drop_duplicates()
    for fold in perfloc_folds:
        for role, key in (
            ("train", "train_groups"),
            ("validation", "validation_groups"),
            ("test", "test_groups"),
        ):
            runs = fold[key]
            meta = sequence_meta.loc[
                sequence_meta["collection_run_id"].isin(runs)
            ]
            intervals = sparse.loc[
                sparse["collection_run_id"].isin(runs)
            ]
            rows.append(
                {
                    "dataset_id": "PerfLoc",
                    "protocol": "leave_one_collection_run_out_4fold",
                    "fold_id": fold["fold_id"],
                    "role": role,
                    "group_count": len(runs),
                    "device_sequence_count": len(meta),
                    "barometer_device_sequence_count": int(
                        meta["has_barometer"].sum()
                    ),
                    "as4_run_count": int(
                        meta.loc[meta["scenario_id"] == "AS4", "collection_run_id"].nunique()
                    ),
                    "as5_run_count": int(
                        meta.loc[meta["scenario_id"] == "AS5", "collection_run_id"].nunique()
                    ),
                    "eligible_adjacent_interval_count": int(
                        (
                            (intervals["interval_type"] == "adjacent_anchor_interval")
                            & intervals["eligible_for_core_dataloader"]
                        ).sum()
                    ),
                    "eligible_nonoverlap_interval_count": int(
                        (
                            (
                                intervals["interval_type"]
                                == "non_overlapping_eval_interval"
                            )
                            & intervals["eligible_for_core_dataloader"]
                        ).sum()
                    ),
                    "all_pairs_independent": False,
                }
            )
    return rows


def residual_pairs(
    series_by_group: list[np.ndarray], lag: int
) -> tuple[np.ndarray, np.ndarray]:
    left, right = [], []
    for values in series_by_group:
        values = values[np.isfinite(values)]
        if len(values) > lag:
            left.append(values[:-lag])
            right.append(values[lag:])
    if not left:
        return np.array([]), np.array([])
    return np.concatenate(left), np.concatenate(right)


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    return (
        float(np.corrcoef(left, right)[0, 1])
        if len(left) >= 3 and np.std(left) > 0 and np.std(right) > 0
        else np.nan
    )


def residual_autocorrelation_rows(
    events: pd.DataFrame,
    sparse: pd.DataFrame,
    advio_folds: list[dict[str, Any]],
    perfloc_folds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    advio = events.loc[
        (events["dataset_id"] == "ADVIO") & events["target_available"]
    ].sort_values(["sequence_id", "baro_event_index"])
    for sequence, group in advio.groupby("sequence_id"):
        values = group["residual_target_m"].to_numpy(float)
        for lag in range(1, 9):
            left, right = residual_pairs([values], lag)
            rows.append(
                {
                    "dataset_id": "ADVIO",
                    "scope": "sequence_diagnostic",
                    "fold_id": "all_data_audit_only",
                    "split_role": "not_used_for_parameter_fit",
                    "sequence_or_run_id": sequence,
                    "residual_series": "native_event_residual",
                    "lag": lag,
                    "pair_count": len(left),
                    "correlation": correlation(left, right),
                    "test_labels_modified": False,
                }
            )
    perfloc = sparse.loc[
        (sparse["interval_type"] == "adjacent_anchor_interval")
        & sparse["eligible_for_core_dataloader"]
    ].sort_values(
        ["collection_run_id", "device_id", "start_anchor_index"]
    )
    for sequence, group in perfloc.groupby("sequence_id"):
        values = group["residual_sum_target_m"].to_numpy(float)
        for lag in range(1, 9):
            left, right = residual_pairs([values], lag)
            rows.append(
                {
                    "dataset_id": "PerfLoc",
                    "scope": "device_sequence_diagnostic",
                    "fold_id": "all_data_audit_only",
                    "split_role": "not_used_for_parameter_fit",
                    "sequence_or_run_id": sequence,
                    "residual_series": "adjacent_anchor_interval_residual",
                    "lag": lag,
                    "pair_count": len(left),
                    "correlation": correlation(left, right),
                    "test_labels_modified": False,
                }
            )
    for run, group in perfloc.groupby("collection_run_id"):
        series = [
            device["residual_sum_target_m"].to_numpy(float)
            for _, device in group.groupby("device_id")
        ]
        for lag in range(1, 9):
            left, right = residual_pairs(series, lag)
            rows.append(
                {
                    "dataset_id": "PerfLoc",
                    "scope": "collection_run_diagnostic",
                    "fold_id": "all_data_audit_only",
                    "split_role": "not_used_for_parameter_fit",
                    "sequence_or_run_id": run,
                    "residual_series": "adjacent_anchor_interval_residual",
                    "lag": lag,
                    "pair_count": len(left),
                    "correlation": correlation(left, right),
                    "test_labels_modified": False,
                }
            )
    for fold in advio_folds:
        train = advio.loc[advio["sequence_id"].isin(fold["train_groups"])]
        series = [
            group["residual_target_m"].to_numpy(float)
            for _, group in train.groupby("sequence_id")
        ]
        for lag in range(1, 9):
            left, right = residual_pairs(series, lag)
            rows.append(
                {
                    "dataset_id": "ADVIO",
                    "scope": "fold_training_aggregate",
                    "fold_id": fold["fold_id"],
                    "split_role": "train",
                    "sequence_or_run_id": "|".join(fold["train_groups"]),
                    "residual_series": "native_event_residual",
                    "lag": lag,
                    "pair_count": len(left),
                    "correlation": correlation(left, right),
                    "test_labels_modified": False,
                }
            )
    for fold in perfloc_folds:
        train = perfloc.loc[
            perfloc["collection_run_id"].isin(fold["train_groups"])
        ]
        series = [
            group["residual_sum_target_m"].to_numpy(float)
            for _, group in train.groupby("sequence_id")
        ]
        for lag in range(1, 9):
            left, right = residual_pairs(series, lag)
            rows.append(
                {
                    "dataset_id": "PerfLoc",
                    "scope": "fold_training_aggregate",
                    "fold_id": fold["fold_id"],
                    "split_role": "train",
                    "sequence_or_run_id": "|".join(fold["train_groups"]),
                    "residual_series": "adjacent_anchor_interval_residual",
                    "lag": lag,
                    "pair_count": len(left),
                    "correlation": correlation(left, right),
                    "test_labels_modified": False,
                }
            )
    return rows


def build_cross_dataset_payload(
    advio_folds: list[dict[str, Any]],
    perfloc_folds: list[dict[str, Any]],
    all_runs: list[str],
) -> dict[str, Any]:
    advio_to_perfloc = []
    for fold in advio_folds:
        advio_to_perfloc.append(
            {
                "fold_id": fold["fold_id"],
                "source_normalizer_id": fold["fold_id"],
                "source_train_sequences": fold["train_groups"],
                "source_validation_sequences": fold["validation_groups"],
                "unused_source_test_sequences": fold["test_groups"],
                "zero_shot_test_collection_runs": all_runs,
                "normalizer_fit_domain": "ADVIO_source_train_only",
                "target_normalizer_fit": False,
                "target_first_pressure_local_reference_allowed": True,
            }
        )
    perfloc_source_rotations = []
    for validation_run in all_runs:
        normalizer_id = f"perfloc_cross_val_{validation_run}"
        perfloc_source_rotations.append(
            {
                "source_normalizer_id": normalizer_id,
                "source_validation_run": validation_run,
                "source_train_runs": sorted(set(all_runs) - {validation_run}),
                "zero_shot_target": "all_ADVIO_outer_test_folds",
                "target_normalizer_fit": False,
                "target_first_pressure_local_reference_allowed": True,
            }
        )
    joint_grid = []
    for advio_fold in advio_folds:
        for perfloc_fold in perfloc_folds:
            joint_grid.append(
                {
                    "joint_fold_id": (
                        f"{advio_fold['fold_id']}__"
                        f"{perfloc_fold['fold_id']}"
                    ),
                    "advio_fold_id": advio_fold["fold_id"],
                    "perfloc_fold_id": perfloc_fold["fold_id"],
                    "train_groups_are_union_of_component_train_roles": True,
                    "validation_groups_are_union_of_component_validation_roles": True,
                    "test_groups_are_union_of_component_test_roles": True,
                    "dataset_specific_labels": {
                        "ADVIO": "dense_fixed_physics_event_residual",
                        "PerfLoc": "sparse_anchor_residual_sum_only",
                    },
                }
            )
    return {
        "schema_version": 1,
        "status": "frozen_phase5",
        "advio_to_perfloc_zero_shot": advio_to_perfloc,
        "perfloc_to_advio_zero_shot": {
            "source_rotations": perfloc_source_rotations,
            "target_advio_folds": [fold["fold_id"] for fold in advio_folds],
            "evaluation_grid_size": len(perfloc_source_rotations) * len(advio_folds),
        },
        "joint_dense_sparse": {
            "mapping_rule": "Cartesian product of 5 ADVIO outer folds and 4 PerfLoc run folds",
            "fold_count": len(joint_grid),
            "folds": joint_grid,
        },
        "shared_network_target": "fixed_physics_residual_not_dataset_calibrated_residual",
    }


def main() -> int:
    args = parse_args()
    machine = machine_paths()
    processed_root = (args.processed_root or Path(machine["processed_root"])).resolve()
    output_root = (args.output_root or Path(machine["output_root"])).resolve()
    index_root = processed_root / "indexes"
    audit_root = output_root / "audits"
    normalizer_root = audit_root / "normalizers"
    split_root = PROJECT_ROOT / "splits"
    normalizer_root.mkdir(parents=True, exist_ok=True)

    events = pd.read_parquet(index_root / "baro_events.parquet")
    event_horizons = pd.read_parquet(
        index_root / "advio_event_horizons.parquet"
    )
    time_horizons = pd.read_parquet(
        index_root / "advio_time_horizons.parquet"
    )
    sparse = pd.read_parquet(index_root / "perfloc_anchor_intervals.parquet")

    advio_folds = build_advio_manual_folds(ADVIO_ASSIGNMENT)
    advio_universe = sorted(events.loc[events["dataset_id"] == "ADVIO", "sequence_id"].unique())
    if set(advio_universe) != {
        sequence for values in ADVIO_ASSIGNMENT.values() for sequence in values
    }:
        raise ValueError("frozen ADVIO assignment does not match indexed sequences")
    for fold in advio_folds:
        assert_horizons_do_not_cross_split(event_horizons, fold)
        assert_horizons_do_not_cross_split(time_horizons, fold)

    run_scenarios = {
        run: scenario
        for run, scenario in sparse[
            ["collection_run_id", "scenario_id"]
        ].drop_duplicates().itertuples(index=False)
    }
    perfloc_folds = build_perfloc_leave_one_run_out(
        run_scenarios, PERFLOC_VALIDATION_MAPPING
    )
    run_devices = {
        run: sorted(group["device_id"].unique())
        for run, group in sparse.groupby("collection_run_id")
        if group["device_id"].nunique() > 1
    }
    barometer_devices = {
        run: sorted(
            group.loc[group["has_barometer"], "device_id"].unique()
        )
        for run, group in sparse.groupby("collection_run_id")
        if group["device_id"].nunique() > 1
    }
    paired_folds = build_paired_leave_one_device_out(
        run_devices, barometer_devices
    )

    advio_payload = {
        "schema_version": 1,
        "status": "frozen_phase5",
        "protocol": "deterministic_manual_balanced_5fold",
        "group_column": "sequence_id",
        "selection_reason": (
            "ordinary GroupKFold produced one test fold with zero sequences "
            "having reference z range >=3 m; the frozen manual assignment "
            "has 2-3 such sequences per test fold"
        ),
        "candidate_annotations_ground_truth": False,
        "candidate_annotations_balance_reference_only": True,
        "substantial_vertical_qa_threshold_m": 3.0,
        "folds": advio_folds,
    }
    perfloc_payload = {
        "schema_version": 1,
        "status": "frozen_phase5",
        "protocol": "leave_one_collection_run_out_4fold",
        "group_column": "collection_run_id",
        "all_devices_inherit_run_role": True,
        "oneplus_inherits_split_but_core_barometer_eligible": False,
        "folds": perfloc_folds,
    }
    paired_payload = {
        "schema_version": 1,
        "status": "frozen_phase5_auxiliary",
        "protocol": "paired_leave_one_device_out_within_run",
        "independent_route_generalization": False,
        "folds": paired_folds,
    }
    cross_payload = build_cross_dataset_payload(
        advio_folds, perfloc_folds, sorted(run_scenarios)
    )
    write_split_yaml(advio_payload, split_root / "advio_grouped_cv.yaml")
    write_split_yaml(
        perfloc_payload, split_root / "perfloc_leave_one_run_out.yaml"
    )
    write_split_yaml(
        paired_payload, split_root / "perfloc_paired_leave_one_device_out.yaml"
    )
    write_split_yaml(cross_payload, split_root / "cross_dataset.yaml")

    advio_stats = advio_sequence_statistics(processed_root, events)
    pd.DataFrame(
        split_summary_rows(
            advio_folds, perfloc_folds, advio_stats, sparse
        )
    ).to_csv(audit_root / "split_summary.csv", index=False)

    normalizer_rows = []
    for fold in advio_folds:
        state = fit_normalizer_from_processed(
            events,
            processed_root,
            train_sequence_ids=fold["train_groups"],
        )
        path = normalizer_root / f"{fold['fold_id']}.json"
        state.save(path)
        normalizer_rows.append(
            {
                "protocol": "ADVIO_grouped_cv",
                "fold_id": fold["fold_id"],
                "path": str(path),
                "state_hash": state.state_hash,
                "train_sequences": "|".join(state.train_groups),
                "train_runs": "|".join(fold["train_groups"]),
                "fit_event_rows": state.fit_event_row_count,
                "fit_imu_rows": state.fit_imu_row_count,
                "absolute_pressure_statistic_used": False,
                "validation_or_test_statistics_used": False,
            }
        )
    for fold in perfloc_folds:
        train_events = events.loc[
            (events["dataset_id"] != "ADVIO")
            & events["collection_run_id"].isin(fold["train_groups"])
        ]
        train_sequences = sorted(train_events["sequence_id"].unique())
        state = fit_normalizer_from_processed(
            events,
            processed_root,
            train_sequence_ids=train_sequences,
        )
        path = normalizer_root / f"{fold['fold_id']}.json"
        state.save(path)
        normalizer_rows.append(
            {
                "protocol": "PerfLoc_leave_one_run_out",
                "fold_id": fold["fold_id"],
                "path": str(path),
                "state_hash": state.state_hash,
                "train_sequences": "|".join(state.train_groups),
                "train_runs": "|".join(fold["train_groups"]),
                "fit_event_rows": state.fit_event_row_count,
                "fit_imu_rows": state.fit_imu_row_count,
                "absolute_pressure_statistic_used": False,
                "validation_or_test_statistics_used": False,
            }
        )
    for rotation in cross_payload[
        "perfloc_to_advio_zero_shot"
    ]["source_rotations"]:
        train_runs = rotation["source_train_runs"]
        train_events = events.loc[
            (events["dataset_id"] != "ADVIO")
            & events["collection_run_id"].isin(train_runs)
        ]
        train_sequences = sorted(train_events["sequence_id"].unique())
        state = fit_normalizer_from_processed(
            events,
            processed_root,
            train_sequence_ids=train_sequences,
        )
        normalizer_id = rotation["source_normalizer_id"]
        path = normalizer_root / f"{normalizer_id}.json"
        state.save(path)
        normalizer_rows.append(
            {
                "protocol": "PerfLoc_to_ADVIO_zero_shot",
                "fold_id": normalizer_id,
                "path": str(path),
                "state_hash": state.state_hash,
                "train_sequences": "|".join(state.train_groups),
                "train_runs": "|".join(train_runs),
                "fit_event_rows": state.fit_event_row_count,
                "fit_imu_rows": state.fit_imu_row_count,
                "absolute_pressure_statistic_used": False,
                "validation_or_test_statistics_used": False,
            }
        )

    pd.DataFrame(normalizer_rows).to_csv(
        audit_root / "normalizer_manifest.csv", index=False
    )

    residual_report = pd.DataFrame(
        residual_autocorrelation_rows(
            events, sparse, advio_folds, perfloc_folds
        )
    )
    residual_report.to_csv(
        audit_root / "residual_autocorrelation_report.csv", index=False
    )

    sampler_reports = []
    advio_fold = advio_folds[0]
    advio_train = events.loc[
        (events["dataset_id"] == "ADVIO")
        & events["event_training_valid"]
        & events["sequence_id"].isin(advio_fold["train_groups"])
    ].reset_index(drop=True)
    for mode in ("uniform_interval", "sequence_balanced"):
        sampler = GroupedSampler(
            advio_train,
            mode=mode,
            num_samples=4000,
            seed=20260728,
            allowed_groups=advio_fold["train_groups"],
            boundary_group_column="sequence_id",
        )
        indices = list(iter(sampler))
        sampler_reports.append(
            sampler_balance_frame(
                advio_train, indices, sampler_name=f"ADVIO_{mode}", epoch=0
            )
        )
    perfloc_fold = perfloc_folds[0]
    perfloc_train = sparse.loc[
        sparse["eligible_for_sparse_training"]
        & sparse["collection_run_id"].isin(perfloc_fold["train_groups"])
    ].reset_index(drop=True)
    for mode in (
        "uniform_interval",
        "balanced_by_scenario",
        "balanced_by_collection_run",
        "hierarchical_run_scenario_device",
    ):
        sampler = GroupedSampler(
            perfloc_train,
            mode=mode,
            num_samples=4000,
            seed=20260728,
            allowed_groups=perfloc_fold["train_groups"],
            boundary_group_column="collection_run_id",
        )
        indices = list(iter(sampler))
        sampler_reports.append(
            sampler_balance_frame(
                perfloc_train,
                indices,
                sampler_name=f"PerfLoc_{mode}",
                epoch=0,
            )
        )
    pd.concat(sampler_reports, ignore_index=True).to_csv(
        audit_root / "sampler_balance_report.csv", index=False
    )

    for fold in perfloc_folds:
        calibration = sparse.loc[
            sparse["eligible_for_sparse_training"]
            & sparse["collection_run_id"].isin(fold["train_groups"])
        ]
        test = sparse.loc[
            (sparse["interval_type"] == "non_overlapping_eval_interval")
            & sparse["collection_run_id"].isin(fold["test_groups"])
        ]
        assert_anchor_calibration_disjoint(calibration, test)

    summary = {
        "processing_code_commit": current_git_commit(),
        "paths_config_sha256": hashlib.sha256(
            (PROJECT_ROOT / "configs/paths.yaml").read_bytes()
        ).hexdigest(),
        "sampler_audit_seed": 20260728,
        "advio_protocol": advio_payload["protocol"],
        "advio_fold_count": len(advio_folds),
        "perfloc_protocol": perfloc_payload["protocol"],
        "perfloc_fold_count": len(perfloc_folds),
        "paired_device_fold_count": len(paired_folds),
        "joint_mapping_fold_count": len(cross_payload["joint_dense_sparse"]["folds"]),
        "normalizer_count": len(normalizer_rows),
        "candidate_annotations_ground_truth": False,
        "all_pairs_independent": False,
        "phase6_started": False,
    }
    (audit_root / "phase5_split_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

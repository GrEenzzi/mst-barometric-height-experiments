"""Tests for frozen PerfLoc Phase 2.5 interval semantics."""

from __future__ import annotations

import pandas as pd

from barofusion.datasets.perfloc import pressure_quality_flag
from barofusion.datasets.perfloc_intervals import (
    REQUIRED_INTERVAL_FIELDS,
    build_anchor_pair_report,
    has_complete_stream_coverage,
    sample_count_between,
    summarize_interval_report,
)


def _anchors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dot_index": [0, 1, 2, 3],
            "application_timestamp_ms": [1000, 2000, 3000, 4000],
            "elevation_m": [0.0, 1.0, 1.0, 2.0],
        }
    )


def _identifiers() -> dict[str, str]:
    return {
        "dataset_id": "test-perfloc",
        "building_id": "building",
        "scenario_id": "AS4",
        "collection_run_id": "run-1",
        "device_id": "device-1",
        "sensor_file_id": "sensor-file-1",
    }


def _report(*, include_pressure: bool = True) -> pd.DataFrame:
    pressure = [800, 1800, 2800, 3800, 4200] if include_pressure else []
    anomalies = [2800] if include_pressure else []
    return build_anchor_pair_report(
        _anchors(),
        _identifiers(),
        application_origin_ms=900,
        accelerometer_timestamps_ms=[900, 1500, 2500, 3500, 4100],
        gyroscope_timestamps_ms=[900, 1500, 2500, 3500, 4100],
        pressure_timestamps_ms=pressure,
        pressure_anomaly_timestamps_ms=anomalies,
    )


def test_pressure_quality_flag_preserves_explicit_categories() -> None:
    assert pressure_quality_flag(1000.0) == "ok"
    assert pressure_quality_flag(169.15) == "below_audit_range"
    assert pressure_quality_flag(1943.33) == "above_audit_range"
    assert pressure_quality_flag(float("nan")) == "nonfinite"


def test_native_sample_count_and_coverage_are_closed_interval() -> None:
    timestamps = [900, 1500, 2500, 4100]

    assert sample_count_between(timestamps, 1000, 3000) == 2
    assert has_complete_stream_coverage(timestamps, 1000, 3000)
    assert not has_complete_stream_coverage(timestamps, 800, 3000)


def test_all_pairs_adjacent_and_non_overlapping_counts_are_distinct() -> None:
    report = _report()

    assert len(report) == 6
    assert int(report["is_adjacent"].sum()) == 3
    assert int(report["all_valid_anchor_pairs"].sum()) == 5
    assert int(
        (
            report["is_adjacent"] & report["all_valid_anchor_pairs"]
        ).sum()
    ) == 2
    assert int(report["is_non_overlapping_eval_interval"].sum()) == 2
    assert set(REQUIRED_INTERVAL_FIELDS).issubset(report.columns)


def test_interval_rows_freeze_grouping_and_local_sensor_frame() -> None:
    report = _report()
    row = report.loc[
        (report["start_dot_index"] == 0)
        & (report["end_dot_index"] == 3)
    ].iloc[0]

    assert row["split_group_id"] == "run-1"
    assert not bool(row["interval_random_split_allowed"])
    assert not bool(row["independent_test_sample"])
    assert row["start_timestamp_sensor_frame"] == 0.1
    assert row["end_timestamp_sensor_frame"] == 3.1
    assert row["delta_t_s"] == 3.0
    assert row["delta_height_m"] == 2.0
    assert row["pressure_anomaly_count"] == 1
    assert row["validity_reason"] == "valid_core_fusion_with_pressure_anomaly"


def test_missing_barometer_is_imu_only_and_never_core_fusion() -> None:
    report = _report(include_pressure=False)
    valid = report.loc[report["all_valid_anchor_pairs"]]

    assert len(valid) == 5
    assert not valid["has_barometer"].any()
    assert not valid["has_complete_pressure_coverage"].any()
    assert not valid["core_fusion_eligible"].any()
    assert set(valid["validity_reason"]) == {
        "valid_imu_only_missing_barometer"
    }


def test_summary_reports_every_grouping_level_and_family() -> None:
    summary = summarize_interval_report(_report())

    assert set(summary["aggregation_level"]) == {
        "device",
        "collection_run",
        "scenario",
        "dataset",
    }
    device = summary.loc[summary["aggregation_level"] == "device"]
    counts = dict(zip(device["interval_family"], device["interval_count"]))
    assert counts == {
        "adjacent_anchor_candidates": 3,
        "adjacent_anchor_intervals": 2,
        "non_overlapping_anchor_intervals": 2,
        "all_valid_anchor_pairs": 5,
    }
    assert not summary["independent_test_sample_assumption"].any()

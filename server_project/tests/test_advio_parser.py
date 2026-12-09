"""Unit tests for strict ADVIO parsing and audit helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from barofusion.datasets.advio import (
    AdvioFormatError,
    common_time_overlap,
    discover_sequence_ids,
    load_sequence,
    quaternion_norms,
    read_accelerometer,
    read_barometer,
    read_manual_annotations,
    resolve_sequence_paths,
    stream_timing_stats,
)


def _write_csv(path: Path, rows: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, header=False, index=False)


def _make_sequence(root: Path, sequence_id: int = 1) -> Path:
    sequence = root / f"advio-{sequence_id:02d}"
    iphone = sequence / "iphone"
    ground_truth = sequence / "ground-truth"
    _write_csv(
        iphone / "accelerometer.csv",
        [[0.0, 0.0, 0.0, 9.8], [0.01, 0.1, 0.2, 9.7]],
    )
    _write_csv(
        iphone / "gyro.csv",
        [[0.0, 0.1, 0.2, 0.3], [0.01, 0.2, 0.3, 0.4]],
    )
    _write_csv(
        iphone / "barometer.csv",
        [[0.0, 100.0, 0.0], [1.0, 99.99, 0.8]],
    )
    pose_rows = [
        [0.0, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 1.1, 2.8, 3.2, 1.0, 0.0, 0.0, 0.0],
    ]
    _write_csv(iphone / "arkit.csv", pose_rows)
    _write_csv(ground_truth / "pose.csv", pose_rows)
    _write_csv(
        ground_truth / "fixpoints.csv",
        [[0.0, 1.0, 3.0, 2.0, 10.0, 20.0, 1.0]],
    )
    return sequence


def test_discovery_and_observed_filename_aliases(tmp_path: Path) -> None:
    _make_sequence(tmp_path, 1)
    _make_sequence(tmp_path, 7)
    (tmp_path / "not-a-sequence").mkdir()

    assert discover_sequence_ids(tmp_path) == [1, 7]
    paths = resolve_sequence_paths(tmp_path, 1)
    assert paths.gyroscope.name == "gyro.csv"
    assert paths.ground_truth_pose.name == "pose.csv"


def test_load_sequence_preserves_source_rows_and_explicit_units(
    tmp_path: Path,
) -> None:
    _make_sequence(tmp_path)

    _, streams = load_sequence(tmp_path, 1)

    assert list(streams) == [
        "accelerometer",
        "gyroscope",
        "barometer",
        "arkit",
        "ground_truth_pose",
        "ground_truth_fixpoints",
    ]
    assert streams["accelerometer"]["acc_z_m_s2"].tolist() == [9.8, 9.7]
    assert streams["barometer"]["pressure_kpa"].tolist() == [100.0, 99.99]
    assert streams["barometer"]["pressure_pa"].tolist() == [100000.0, 99990.0]


def test_fixpoint_official_axis_mapping(tmp_path: Path) -> None:
    _make_sequence(tmp_path)

    _, streams = load_sequence(tmp_path, 1)
    fixpoint = streams["ground_truth_fixpoints"].iloc[0]

    assert fixpoint["position_x_m_official_mapping"] == 1.0
    assert fixpoint["position_y_m_official_mapping"] == 2.0
    assert fixpoint["position_z_m_official_mapping"] == 3.0


def test_wrong_column_count_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "accelerometer.csv"
    _write_csv(path, [[0.0, 1.0, 2.0]])

    with pytest.raises(AdvioFormatError, match="3 columns; expected 4"):
        read_accelerometer(path)


def test_unexpected_header_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "barometer.csv"
    path.write_text("time,pressure,altitude\n0,100,0\n", encoding="utf-8")

    with pytest.raises(AdvioFormatError, match="unexpected header"):
        read_barometer(path)


def test_timing_stats_do_not_hide_order_or_duplicate_problems() -> None:
    frame = pd.DataFrame(
        {
            "timestamp_s": [0.0, 0.1, 0.1, 0.05, 0.15, 0.25, 0.35, 1.5, np.nan],
            "value": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, np.nan, 9.0],
        }
    )

    stats = stream_timing_stats(frame)

    assert stats.sample_count == 9
    assert stats.valid_timestamp_count == 8
    assert stats.duplicate_timestamp_count == 1
    assert stats.out_of_order_count == 1
    assert stats.nan_cell_count == 2
    assert stats.long_gap_count == 1


def test_common_time_overlap() -> None:
    streams = {
        "a": pd.DataFrame({"timestamp_s": [0.0, 3.0]}),
        "b": pd.DataFrame({"timestamp_s": [1.0, 4.0]}),
        "c": pd.DataFrame({"timestamp_s": [2.0, 5.0]}),
    }

    assert common_time_overlap(streams) == (2.0, 3.0, 1.0)


def test_quaternion_norms() -> None:
    frame = pd.DataFrame(
        {
            "quaternion_w": [1.0, 0.5],
            "quaternion_x": [0.0, 0.5],
            "quaternion_y": [0.0, 0.5],
            "quaternion_z": [0.0, 0.5],
        }
    )

    assert np.allclose(quaternion_norms(frame), [1.0, 1.0])


def test_manual_annotations_are_validated(tmp_path: Path) -> None:
    path = tmp_path / "annotations.csv"
    pd.DataFrame(
        {
            "segment_id": ["advio-01_seg-001"],
            "sequence_id": [1],
            "start_s": [1.0],
            "end_s": [2.0],
            "manual_label": ["stairs"],
            "annotation_status": ["manual_full_pass"],
        }
    ).to_csv(path, index=False)

    frame = read_manual_annotations(path)

    assert frame.loc[0, "sequence_id"] == 1
    assert frame.loc[0, "manual_label"] == "stairs"


def test_manual_annotations_reject_invalid_interval(tmp_path: Path) -> None:
    path = tmp_path / "annotations.csv"
    pd.DataFrame(
        {
            "segment_id": ["bad"],
            "sequence_id": [1],
            "start_s": [2.0],
            "end_s": [1.0],
            "manual_label": ["stairs"],
            "annotation_status": ["manual_full_pass"],
        }
    ).to_csv(path, index=False)

    with pytest.raises(AdvioFormatError, match="end_s > start_s"):
        read_manual_annotations(path)

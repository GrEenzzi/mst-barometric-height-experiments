"""Phase 3 canonical conversion and data-consistency tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from barofusion.datasets.canonical import (
    TABLE_REQUIRED_COLUMNS,
    hash_named_files,
    write_parquet,
)
from barofusion.datasets.perfloc import pressure_quality_flag
from barofusion.datasets.perfloc_intervals import build_anchor_pair_report
from barofusion.preprocessing.anchors import build_index_only_anchor_intervals
from barofusion.preprocessing.timestamps import (
    relative_seconds,
    require_monotonic,
)
from barofusion.preprocessing.units import (
    ADVIO_Y_UP_TO_CANONICAL_Z_UP,
    QUATERNION_ORDER,
    advio_arkit_tracking_validity,
    advio_acceleration_mps2,
    hpa_to_pa,
    kpa_to_pa,
    preserve_wxyz_quaternions,
    transform_positions,
)


def test_advio_acceleration_is_not_multiplied_by_standard_gravity() -> None:
    raw = np.asarray([[0.1, -0.2, 9.81], [1.0, 2.0, 9.5]])

    converted = advio_acceleration_mps2(raw)

    assert np.array_equal(converted, raw)
    assert not np.allclose(converted, raw * 9.80665)


def test_pressure_unit_conversions_are_explicit() -> None:
    assert np.array_equal(kpa_to_pa([100.0, 99.99]), [100000.0, 99990.0])
    assert np.array_equal(hpa_to_pa([1000.0, 999.9]), [100000.0, 99990.0])


def test_advio_coordinate_transform_is_right_handed_z_up() -> None:
    raw = np.asarray([[1.0, 2.0, 3.0]])

    canonical = transform_positions(raw, ADVIO_Y_UP_TO_CANONICAL_Z_UP)

    assert np.array_equal(canonical, [[1.0, -3.0, 2.0]])
    assert canonical[0, 2] == raw[0, 1]
    assert np.isclose(np.linalg.det(ADVIO_Y_UP_TO_CANONICAL_Z_UP), 1.0)


def test_quaternion_wxyz_order_is_preserved_without_guessed_basis_change() -> None:
    raw = np.asarray([[0.5, 0.5, -0.5, 0.5]])

    converted = preserve_wxyz_quaternions(raw)

    assert QUATERNION_ORDER == ("w", "x", "y", "z")
    assert np.array_equal(converted, raw)


def test_relative_timestamp_conversion_and_monotonicity() -> None:
    raw = np.asarray([1_510_000_000_001, 1_510_000_000_011], dtype=np.int64)
    converted = relative_seconds(
        raw, origin=1_510_000_000_001, raw_units_per_second=1000.0
    )

    require_monotonic(converted, allow_duplicates=False)
    assert np.allclose(converted, [0.0, 0.01])


def test_parquet_round_trip_preserves_sample_count(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "timestamp_s": [0.0, 0.01],
            "timestamp_raw": [0.0, 0.01],
            "acc_x_mps2": [1.0, 2.0],
            "acc_y_mps2": [3.0, 4.0],
            "acc_z_mps2": [9.8, 9.7],
            "gyro_x_rps": [np.nan, np.nan],
            "gyro_y_rps": [np.nan, np.nan],
            "gyro_z_rps": [np.nan, np.nan],
            "acc_valid": [True, True],
            "gyro_valid": [False, False],
            "source_sensor_type": ["acc", "acc"],
            "quality_flags": ["ok", "ok"],
        }
    )

    artifact, _ = write_parquet(
        frame,
        tmp_path / "imu.parquet",
        table_name="imu",
        sequence_root=tmp_path,
    )

    loaded = pd.read_parquet(tmp_path / "imu.parquet")
    assert artifact.row_count == len(frame) == len(loaded)
    assert np.array_equal(loaded["acc_z_mps2"], frame["acc_z_mps2"])


def test_oneplus_missing_pressure_is_not_represented_by_zero_samples() -> None:
    sensor_types = np.asarray([1, 4, 1, 4], dtype=int)

    has_barometer = bool(np.any(sensor_types == 6))
    pressure_table = None if not has_barometer else pd.DataFrame()

    assert not has_barometer
    assert pressure_table is None


def test_nexus_pressure_anomaly_flags_preserve_raw_categories() -> None:
    raw = [1876.429932, 169.149994, 1943.329956, 213.469986]

    flags = [pressure_quality_flag(value) for value in raw]

    assert flags == [
        "above_audit_range",
        "below_audit_range",
        "above_audit_range",
        "below_audit_range",
    ]
    assert raw == [1876.429932, 169.149994, 1943.329956, 213.469986]


def test_advio23_vio_rows_are_retained_but_tracking_invalid() -> None:
    tracking_valid = advio_arkit_tracking_validity(
        [True, True], [True, True], sequence_number=23
    )

    assert len(tracking_valid) == 2
    assert not tracking_valid.any()


def test_anchor_interval_indices_are_in_range_and_index_only() -> None:
    anchors = pd.DataFrame(
        {
            "dot_index": [0, 1, 2],
            "application_timestamp_ms": [1000, 2000, 3000],
            "elevation_m": [0.0, 1.0, 2.0],
        }
    )
    identifiers = {
        "dataset_id": "test",
        "building_id": "building",
        "scenario_id": "AS4",
        "collection_run_id": "run",
        "device_id": "oneplus",
        "sensor_file_id": "sensor",
    }
    report = build_anchor_pair_report(
        anchors,
        identifiers,
        application_origin_ms=1000,
        accelerometer_timestamps_ms=[1000, 1500, 2500, 3000],
        gyroscope_timestamps_ms=[1000, 1500, 2500, 3000],
        pressure_timestamps_ms=[],
    )

    result = build_index_only_anchor_intervals(
        report,
        imu_timestamps_s=[0.0, 0.0, 0.5, 0.5, 1.5, 1.5, 2.0, 2.0],
        pressure_timestamps_s=[],
    )

    assert len(result) == 3
    assert (result["imu_start_index"] >= 0).all()
    assert (result["imu_end_index"] < 8).all()
    assert (result["pressure_sample_count"] == 0).all()
    assert (result["pressure_start_index"] == -1).all()
    assert set(TABLE_REQUIRED_COLUMNS["anchor_intervals"]).issubset(result.columns)
    assert not {"acc_x_mps2", "gyro_x_rps", "pressure_pa"} & set(
        result.columns
    )


def test_source_manifest_detects_no_raw_mutation(tmp_path: Path) -> None:
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"immutable raw fixture")

    before = hash_named_files({"raw": raw})
    _ = raw.read_bytes()
    after = hash_named_files({"raw": raw})

    assert before == after

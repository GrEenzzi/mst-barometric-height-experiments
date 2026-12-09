import numpy as np
import pandas as pd
import pytest

from barofusion.preprocessing.baro_events import (
    build_advio_event_horizons,
    build_advio_time_horizons,
    build_baro_event_index,
)


def metadata(dataset_id="ADVIO"):
    return {
        "dataset_id": dataset_id,
        "sequence_id": "sequence-a",
        "scenario_id": "AS4" if dataset_id != "ADVIO" else "not_provided",
        "building_id": "building",
        "collection_run_id": "run-a",
        "device_id": "device-a",
    }


def canonical_frames(times=None):
    times = np.asarray(times if times is not None else np.arange(10) * 1.1)
    pressure = 100_000.0 - np.arange(len(times)) * 10.0
    barometer = pd.DataFrame(
        {
            "timestamp_s": times,
            "timestamp_raw": times,
            "timestamp_raw_type": "relative_s",
            "pressure_pa": pressure,
            "pressure_valid": True,
            "pressure_anomaly_flag": False,
        }
    )
    imu_time = np.arange(times[0], times[-1] + 0.001, 0.05)
    imu = pd.DataFrame(
        {
            "timestamp_s": imu_time,
            "acc_valid": np.arange(len(imu_time)) % 2 == 0,
            "gyro_valid": np.arange(len(imu_time)) % 2 == 1,
        }
    )
    reference = pd.DataFrame(
        {
            "timestamp_s": times,
            "z_m": np.arange(len(times)) * 0.2,
            "position_valid": True,
        }
    )
    return barometer, imu, reference


def test_one_row_per_native_event_and_fixed_physics_residual():
    barometer, imu, reference = canonical_frames()
    events = build_baro_event_index(
        metadata(),
        barometer,
        imu,
        sequence_relative_path="advio/sequence-a",
        dense_reference=reference,
    )
    assert len(events) == len(barometer)
    assert events.iloc[0]["previous_pressure_index"] is pd.NA
    assert not events.iloc[0]["target_available"]
    assert events.iloc[1:]["physical_delta_height_m"].gt(0).all()
    assert np.allclose(
        events.iloc[1:]["residual_target_m"],
        events.iloc[1:]["reference_delta_height_m"]
        - events.iloc[1:]["physical_delta_height_m"],
    )
    assert not events["physics_calibration_used"].any()
    assert not events["candidate_annotation_used"].any()
    paired = events.loc[events["adjacent_residual_pair_valid"]]
    assert len(paired) == len(events) - 2
    assert np.allclose(
        paired["previous_residual_target_m"],
        events["residual_target_m"].iloc[1:-1],
    )
    assert (
        events.iloc[1:]["imu_end_index"] - events.iloc[1:]["imu_start_index"]
        == events.iloc[1:]["imu_sample_count"]
    ).all()


def test_event_count_and_time_horizons_preserve_actual_time():
    barometer, imu, reference = canonical_frames()
    events = build_baro_event_index(
        metadata(),
        barometer,
        imu,
        sequence_relative_path="advio/sequence-a",
        dense_reference=reference,
    )
    count = build_advio_event_horizons(events)
    h8 = count[count["event_count"] == 8]
    assert len(h8) == 2
    assert np.allclose(h8["actual_delta_t_s"], 8.8)
    assert not np.allclose(h8["actual_delta_t_s"], 8.0)
    duration = build_advio_time_horizons(events, durations_s=(8.0,))
    assert (duration["actual_duration_s"] >= 8.0).all()
    assert np.allclose(
        duration["time_matching_error_s"],
        duration["actual_duration_s"] - duration["requested_duration_s"],
    )


def test_horizon_does_not_cross_pressure_time_discontinuity():
    barometer, imu, reference = canonical_frames(times=[0.0, 1.0, 10.0, 11.0])
    events = build_baro_event_index(
        metadata(),
        barometer,
        imu,
        sequence_relative_path="advio/sequence-a",
        dense_reference=reference,
    )
    horizons = build_advio_event_horizons(events, horizons=(1, 2))
    crossing = horizons[
        (horizons["start_event_index"] < 2)
        & (horizons["end_event_index"] >= 2)
    ]
    assert not crossing["valid"].any()


def test_perfloc_events_have_no_pseudo_event_target():
    barometer, imu, _ = canonical_frames()
    events = build_baro_event_index(
        metadata("nist-perfloc-additional-training-2017"),
        barometer,
        imu,
        sequence_relative_path="perfloc/sequence-a",
    )
    assert not events["target_available"].any()
    assert events["reference_delta_height_m"].isna().all()
    assert events["residual_target_m"].isna().all()
    assert events["source_quality_flags"].str.contains(
        "event_target_intentionally_unavailable"
    ).all()

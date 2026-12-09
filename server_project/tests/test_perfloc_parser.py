"""Tests using synthetic messages built from the official PerfLoc schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from barofusion.datasets.perfloc import (
    DATASET_ID,
    PerfLocFormatError,
    discover_runs,
    iter_delimited_messages,
    join_dots_to_scenario,
    pressure_event_hpa,
    pressure_hpa_to_pa,
    read_dots,
    read_metadata,
    read_scenario_description,
    read_sensor_stream,
    timestamp_stats,
)
from barofusion.datasets.perfloc_proto import (
    dot_data_pb2,
    meta_data_pb2,
    sensor_data_pb2,
)


def _varint(value: int) -> bytes:
    encoded = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            encoded.append(byte | 0x80)
        else:
            encoded.append(byte)
            return bytes(encoded)


def _write_delimited(path: Path, messages: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = bytearray()
    for message in messages:
        serialized = message.SerializeToString()
        payload.extend(_varint(len(serialized)))
        payload.extend(serialized)
    path.write_bytes(payload)


def _metadata() -> meta_data_pb2.Metadata:
    message = meta_data_pb2.Metadata(
        measurement_id=2017111601,
        time_created=1510867625915,
        environment_description="NIST-219",
        initial_average_pressure=998.5,
    )
    message.device.manufacturer = "LGE"
    message.device.model = "VS986"
    message.device.brand = "lge"
    for sensor_type, string_type in (
        (1, "android.sensor.accelerometer"),
        (4, "android.sensor.gyroscope"),
        (6, "android.sensor.pressure"),
    ):
        sensor = message.sensor.add()
        sensor.type = sensor_type
        sensor.string_type = string_type
    return message


def _sensor(
    sequence: int,
    application_ms: int,
    sensor_type: int,
    sensor_ns: int,
    values: list[float],
) -> sensor_data_pb2.SensorReading:
    message = sensor_data_pb2.SensorReading(
        sequence_nr=sequence,
        timestamp=application_ms,
        last_dot_nr=0,
    )
    message.sensor_event.sensor_type = sensor_type
    message.sensor_event.timestamp = sensor_ns
    message.sensor_event.accuracy = 3
    message.sensor_event.values.value.extend(values)
    return message


def _make_run(root: Path) -> tuple[Path, Path, Path, Path]:
    scenario_root = root / "Four_Phones" / "AS4"
    run_root = scenario_root / "LG"
    metadata_path = run_root / "AS4_LGE_VS986_lge_Metadata.pbs"
    metadata_path.parent.mkdir(parents=True)
    metadata_path.write_bytes(_metadata().SerializeToString())

    dots_path = run_root / "AS4_LGE_VS986_lge_Dots_New.pbs"
    _write_delimited(
        dots_path,
        [
            dot_data_pb2.DotReading(dot_nr=0, timestamp=1510867657000),
            dot_data_pb2.DotReading(dot_nr=1, timestamp=1510867659000),
        ],
    )
    sensors_path = run_root / "AS4_LGE_VS986_lge_Sensors_New.pbs"
    _write_delimited(
        sensors_path,
        [
            _sensor(1, 1510867657001, 1, 2_000_000_000, [0.0, 0.0, 9.8]),
            _sensor(2, 1510867657101, 4, 2_100_000_000, [0.1, 0.2, 0.3]),
            _sensor(
                3,
                1510867657201,
                6,
                2_200_000_000,
                [998.5, 0.0, 0.0],
            ),
        ],
    )
    scenario_path = scenario_root / "AS4_actual_name.csv"
    pd.DataFrame(
        {
            "Index": [0, 1],
            "Change in Direction of Motion": [1, 1],
            "Turn of the Body": [1, 1],
            "Notes": ["start", "end"],
            "Easting (m)": [381302.0, 381302.0],
            "Northing (m)": [162898.0, 162899.0],
            "Elevation (m)": [0.0, 3.5],
        }
    ).to_csv(scenario_path, index=False)
    return metadata_path, dots_path, sensors_path, scenario_path


def test_generated_modules_have_official_message_names() -> None:
    assert dot_data_pb2.DotReading.DESCRIPTOR.full_name == "perfloc.DotReading"
    assert (
        sensor_data_pb2.SensorReading.DESCRIPTOR.full_name
        == "perfloc.SensorReading"
    )
    assert meta_data_pb2.Metadata.DESCRIPTOR.full_name == "perfloc.Metadata"


def test_metadata_is_single_raw_message(tmp_path: Path) -> None:
    path = tmp_path / "Metadata.pbs"
    path.write_bytes(_metadata().SerializeToString())

    observed = read_metadata(path)

    assert observed.measurement_id == 2017111601
    assert observed.device.model == "VS986"
    assert observed.initial_average_pressure == pytest.approx(998.5)


def test_delimited_dots_and_sensors(tmp_path: Path) -> None:
    _, dots_path, sensors_path, _ = _make_run(tmp_path)

    dots = read_dots(dots_path)
    sensors = read_sensor_stream(sensors_path)

    assert dots["dot_index"].tolist() == [0, 1]
    assert dots["application_timestamp_ms"].tolist() == [
        1510867657000,
        1510867659000,
    ]
    assert sensors["sensor_type"].tolist() == [1, 4, 6]
    assert sensors.loc[2, "values"] == pytest.approx((998.5, 0.0, 0.0))


def test_discovery_and_anchor_join_use_observed_structure(
    tmp_path: Path,
) -> None:
    _make_run(tmp_path)

    runs = discover_runs(tmp_path)
    run = runs[0]
    anchors = join_dots_to_scenario(
        read_dots(run.dots),
        read_scenario_description(run.scenario_description),
    )

    assert len(runs) == 1
    assert run.dataset_id == DATASET_ID
    assert run.building_id == "NIST-219"
    assert run.scenario_id == "AS4"
    assert run.collection_run_id == "perfloc-additional-as4-2017111601"
    assert run.device_id == "LGE_VS986_lge"
    assert run.sensor_file_id == "AS4_LGE_VS986_lge_Sensors_New"
    assert anchors["elevation_m"].tolist() == [0.0, 3.5]


def test_pressure_conversion_is_explicit() -> None:
    assert pressure_event_hpa([998.5, 0.0, 0.0]) == pytest.approx(998.5)
    with pytest.raises(PerfLocFormatError, match=r"values\[0\]"):
        pressure_event_hpa([])
    assert np.allclose(
        pressure_hpa_to_pa([998.5, 1000.0]),
        [99850.0, 100000.0],
    )


def test_timestamp_audit_preserves_duplicates_and_rollbacks() -> None:
    stats = timestamp_stats(
        [1000, 1010, 1010, 1005, 1020, 1100],
        scale_to_seconds=1e-3,
    )

    assert stats.sample_count == 6
    assert stats.duplicate_count == 1
    assert stats.rollback_count == 1
    assert stats.dt_median == pytest.approx(0.015)
    assert stats.dt_max == pytest.approx(0.08)


def test_truncated_delimited_message_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.pbs"
    path.write_bytes(b"\x05\x08")

    with pytest.raises(PerfLocFormatError, match="Truncated message"):
        list(iter_delimited_messages(path, dot_data_pb2.DotReading))


def test_dot_scenario_mismatch_is_rejected(tmp_path: Path) -> None:
    _, dots_path, _, scenario_path = _make_run(tmp_path)
    scenario = read_scenario_description(scenario_path).iloc[:1].copy()

    with pytest.raises(PerfLocFormatError, match="not one-to-one"):
        join_dots_to_scenario(read_dots(dots_path), scenario)

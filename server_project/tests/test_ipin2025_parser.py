from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from barofusion.datasets import ipin2025


def _log(path: Path, pressure: str = "988.7393") -> Path:
    path.write_text(
        "\n".join(
            [
                "% Manufacturer: samsung",
                "% Model: SM-A520F",
                "ACCE;0.064;32070.270;1;2;3;3",
                "GYRO;0.063;32070.269;0.1;0.2;0.3;3",
                f"PRES;0.070;32070.305;{pressure};3",
                "PRES;0.270;32070.505;988.7000;3",
                "POSI;0.100;1;61.49;23.77;2;2025",
                "POSI;0.200;2;61.49;23.77;3;2025",
            ]
        )
        + "\n"
    )
    return path


def test_official_md5_constant_is_frozen():
    assert ipin2025.ARCHIVE_MD5 == "e2d7c6101e9565d857abf228d52c93f4"


def test_invalid_official_archive_is_rejected_before_extraction(tmp_path):
    archive = tmp_path / ipin2025.ARCHIVE_NAME
    archive.write_bytes(b"not the official archive")
    with pytest.raises(ipin2025.IPIN2025FormatError, match="integrity failure"):
        ipin2025.validate_official_archive(archive)


def test_zip_path_traversal_is_rejected(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../escape.txt", "bad")
    with pytest.raises(ipin2025.IPIN2025FormatError, match="Unsafe ZIP"):
        ipin2025.validate_zip_members(archive, tmp_path / "raw")
    assert not (tmp_path / "escape.txt").exists()


def test_pressure_values_and_timestamps_are_preserved(tmp_path):
    path = _log(tmp_path / "IPIN2025_T3_TrainingTrial21_session01_SA52.txt")
    audit = ipin2025.audit_logfile(path)
    assert audit.sensor_rows["PRES"] == [
        (0.070, 32070.305, 988.7393, 3.0),
        (0.270, 32070.505, 988.7, 3.0),
    ]
    assert audit.header["model"] == "SM-A520F"


def test_pressure_mbar_to_pa():
    np.testing.assert_allclose(
        ipin2025.pressure_mbar_to_pa([988.7393]), [98873.93]
    )


def test_training_devices_share_collection_run():
    first = ipin2025.parse_log_identity(
        "IPIN2025_T3_TrainingTrial31_session02_SA52.txt"
    )
    second = ipin2025.parse_log_identity(
        "IPIN2025_T3_TrainingTrial31_session02_SG24.txt"
    )
    assert first.collection_run_id == second.collection_run_id
    assert first.device_id != second.device_id


def test_log_discovery_accepts_observed_numbered_directory(tmp_path):
    directory = tmp_path / "2025_IPIN_Competition_Track03" / "01 Logfiles" / "01 - Training"
    directory.mkdir(parents=True)
    expected = directory / "IPIN2025_T3_TrainingTrial21_session01_SA52.txt"
    expected.write_text("PRES;0;0;990;3\n")
    assert ipin2025.discover_logfiles(tmp_path) == [expected]


def test_floor_id_is_never_metric_height():
    assert not ipin2025.has_metric_vertical_reference(["timestamp_s", "floor_id"])
    assert ipin2025.has_metric_vertical_reference(["timestamp_s", "z_m"])


def test_not_eligible_gate_stops_model_stage():
    verdict, reasons = ipin2025.assess_eligibility(
        raw_pressure_available=True,
        raw_pressure_timestamps_available=True,
        native_event_stream_available=True,
        metric_vertical_reference_available=False,
        reference_timebase_compatible=True,
        independent_cross_floor_runs=12,
        valid_non_overlapping_metric_intervals=0,
        license_allows_research=True,
    )
    assert verdict == "Not Eligible"
    assert "no_trustworthy_metric_vertical_reference" in reasons
    with pytest.raises(RuntimeError, match="forbidden"):
        ipin2025.require_model_stage(verdict)

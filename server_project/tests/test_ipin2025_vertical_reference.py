from __future__ import annotations

from pathlib import Path

from barofusion.datasets.ipin2025 import audit_logfile, reference_time_compatible


def test_floor_reference_and_pressure_use_common_application_clock(tmp_path: Path):
    path = tmp_path / "IPIN2025_T3_TrainingTrial21_session01_SA52.txt"
    path.write_text(
        "PRES;0.0;100.0;990.0;3\n"
        "POSI;0.5;1;61.0;23.0;2;2025\n"
        "PRES;1.0;101.0;989.9;3\n"
    )
    assert reference_time_compatible(audit_logfile(path))


def test_floor_reference_outside_pressure_clock_is_rejected(tmp_path: Path):
    path = tmp_path / "IPIN2025_T3_TrainingTrial21_session01_SA52.txt"
    path.write_text(
        "PRES;0.0;100.0;990.0;3\n"
        "PRES;1.0;101.0;989.9;3\n"
        "POSI;2.0;1;61.0;23.0;2;2025\n"
    )
    assert not reference_time_compatible(audit_logfile(path))


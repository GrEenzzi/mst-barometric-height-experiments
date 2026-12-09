from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def paths() -> dict:
    path = ROOT / "configs/paths.yaml"
    if not path.exists():
        import pytest

        pytest.skip("machine-local data paths are unavailable")
    return yaml.safe_load(path.read_text())


def phase12c_root() -> Path:
    return Path(paths()["output_root"]) / "phase12c"


def require_csv(relative: str) -> pd.DataFrame:
    path = phase12c_root() / relative
    if not path.exists():
        import pytest

        pytest.skip(f"Phase 12C artifact not generated yet: {relative}")
    # q_max values are serialized from checkpoint float64 metadata.  The
    # round-trip parser preserves the exact IEEE-754 value for equality audits.
    return pd.read_csv(path, float_precision="round_trip")


def manuscript_text() -> str:
    path = phase12c_root() / "audits/manuscript_snapshot.tex"
    if not path.exists():
        import pytest

        pytest.skip("final manuscript snapshot is unavailable")
    return path.read_text()

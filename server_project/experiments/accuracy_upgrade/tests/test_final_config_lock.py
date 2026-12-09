import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import atomic_lock_file


def test_final_config_lock(tmp_path):
    path = tmp_path / "frozen.yaml"
    atomic_lock_file(path, "model: wr_tcn\n")
    assert path.read_text() == "model: wr_tcn\n"
    with pytest.raises(FileExistsError):
        atomic_lock_file(path, "model: changed\n")


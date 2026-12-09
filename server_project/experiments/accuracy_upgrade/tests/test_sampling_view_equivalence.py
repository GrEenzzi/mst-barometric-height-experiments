import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from window_data import causal_view_indices


def test_sampling_view_equivalence():
    timestamp = np.linspace(0.0, 16.0, 33)
    pressure = 100000.0 - 2.0 * timestamp
    native = causal_view_indices(timestamp, None)
    slow = causal_view_indices(timestamp, 0.25)
    assert pressure[native[0]] == pressure[slow[0]]
    assert pressure[native[-1]] == pressure[slow[-1]]
    assert timestamp[native[0]] == timestamp[slow[0]]
    assert timestamp[native[-1]] == timestamp[slow[-1]]


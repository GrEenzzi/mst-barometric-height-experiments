import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from window_data import causal_view_indices


def test_window_endpoint_causality():
    timestamp = [0.0, 0.4, 1.2, 2.3, 3.8]
    selected = causal_view_indices(timestamp, 0.5)
    assert selected[0] == 0
    assert selected[-1] == len(timestamp) - 1
    assert list(selected) == sorted(set(selected))
    assert max(timestamp[index] for index in selected) <= timestamp[-1]


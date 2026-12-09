import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from window_data import causal_view_indices, hypsometric_delta_height


def test_physics_endpoint_invariance():
    timestamp = np.linspace(0.0, 16.0, 65)
    pressure = 100000.0 - 3.0 * timestamp + 0.1 * np.sin(timestamp)
    expected = float(hypsometric_delta_height(pressure[0], pressure[-1]))
    for rate in (None, 0.75, 0.5, 0.25):
        selected = causal_view_indices(timestamp, rate)
        observed = float(
            hypsometric_delta_height(pressure[selected[0]], pressure[selected[-1]])
        )
        assert np.isclose(observed, expected, atol=1e-12)


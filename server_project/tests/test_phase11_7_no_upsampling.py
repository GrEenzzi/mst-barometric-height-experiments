from __future__ import annotations

import numpy as np

from barofusion.data.causal_rate_views import causal_last_observation_indices


def test_rate_control_never_upsamples_or_duplicates() -> None:
    native = np.arange(100, dtype=float) * 0.1
    for rate in (0.5, 0.25):
        selected = causal_last_observation_indices(native, rate_hz=rate)
        assert len(selected) <= len(native)
        assert len(selected) == len(np.unique(selected))
        assert set(selected).issubset(set(range(len(native))))

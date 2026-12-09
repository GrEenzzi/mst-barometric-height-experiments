from __future__ import annotations

import numpy as np

from barofusion.data.causal_rate_views import causal_last_observation_indices


def test_registered_rate_views_select_last_real_observation_per_bin() -> None:
    timestamp = [0.0, 0.4, 1.9, 2.1, 3.8, 4.2]
    selected = causal_last_observation_indices(timestamp, rate_hz=0.5)
    assert selected.tolist() == [0, 2, 4, 5]
    assert np.all(np.diff(selected) > 0)

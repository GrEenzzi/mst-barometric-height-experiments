from __future__ import annotations

import numpy as np

from barofusion.data.causal_rate_views import causal_last_observation_indices


def test_appending_future_pressure_cannot_change_past_emissions() -> None:
    past = np.array([0.0, 0.4, 1.7, 2.1, 3.9])
    first = causal_last_observation_indices(past, rate_hz=0.5)
    extended = np.r_[past, [4.1, 5.8, 6.2]]
    second = causal_last_observation_indices(extended, rate_hz=0.5)
    assert second[second < len(past)].tolist() == first.tolist()

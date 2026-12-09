from __future__ import annotations

import numpy as np
import pandas as pd

from barofusion.evaluation.partial_r2 import partial_r2


def test_partial_r2_is_full_minus_nested_reduced_r2() -> None:
    rng = np.random.default_rng(7)
    count = np.arange(1.0, 101.0)
    duration = rng.normal(size=100)
    response = 3.0 * count + 0.01 * rng.normal(size=100)
    frame = pd.DataFrame({"y": response, "n": count, "t": duration})
    event = partial_r2(frame, response="y", predictors=["n", "t"], tested_predictor="n")
    time = partial_r2(frame, response="y", predictors=["n", "t"], tested_predictor="t")
    assert event["partial_r2"] > 0.98
    assert abs(time["partial_r2"]) < 1e-4

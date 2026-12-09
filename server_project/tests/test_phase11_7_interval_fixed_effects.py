from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from barofusion.evaluation.interval_fixed_effects import (
    paired_rate_contrast,
    within_interval_slope,
)


ROOT = Path(__file__).resolve().parents[1]


def test_interval_demeaning_removes_arbitrary_interval_intercepts() -> None:
    rows = []
    for interval, intercept in [("a", 100.0), ("b", -50.0), ("c", 7.0)]:
        for count in [2.0, 5.0, 9.0]:
            rows.append(
                {
                    "interval_id": interval,
                    "event_count": count,
                    "learned_correction_sum_m": intercept + 0.25 * count,
                }
            )
    result = within_interval_slope(pd.DataFrame(rows))
    assert result["beta_event_count"] == pytest.approx(0.25)
    assert result["r2_within"] == pytest.approx(1.0)


def test_dataset_specific_primary_fixed_effect_contrasts_are_frozen() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/analysis/phase11_7_accumulation.yaml").read_text()
    )
    contrasts = config["fixed_effects"]["primary_contrasts"]
    assert contrasts["ADVIO"] == {
        "native": "native",
        "controlled": "causal_0p5hz",
    }
    assert contrasts["PerfLoc"] == {
        "native": "native",
        "controlled": "causal_1hz",
    }
    frame = pd.DataFrame(
        {
            "interval_id": ["a", "a", "b", "b"],
            "source_seed": [1, 1, 1, 1],
            "model": ["direct"] * 4,
            "train_rate": ["native"] * 4,
            "test_rate": ["native", "causal_1hz", "native", "causal_1hz"],
            "event_count": [10, 4, 8, 3],
            "learned_correction_sum_m": [2.0, 0.5, 1.4, 0.2],
        }
    )
    paired = paired_rate_contrast(frame, controlled_label="causal_1hz")
    assert paired["delta_event_count"].tolist() == [6, 5]
    assert paired["delta_correction_m"].tolist() == pytest.approx([1.5, 1.2])

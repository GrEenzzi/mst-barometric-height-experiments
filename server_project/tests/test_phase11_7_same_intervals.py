from __future__ import annotations

import pandas as pd

from barofusion.data.causal_rate_views import annotate_interval_rate_support


def test_rate_support_annotation_does_not_change_gt_interval() -> None:
    interval = pd.DataFrame(
        {
            "sequence_id": ["s"],
            "interval_id": ["i"],
            "start_source_event_index": [0],
            "end_source_event_index": [2],
            "duration_s": [4.0],
            "delta_height_gt_m": [3.0],
            "start_pressure_pa": [100000.0],
            "end_pressure_pa": [99990.0],
            "physical_prediction_m": [0.84],
        }
    )
    events = pd.DataFrame(
            {
                "sequence_id": ["s", "s"],
                "baro_event_index": [1, 2],
                "source_baro_event_index": [1, 2],
            "previous_source_baro_event_index": [0, 1],
            "delta_t_s": [2.0, 2.0],
        }
    )
    result = annotate_interval_rate_support(interval, events, view_name="causal_0p5hz")
    assert result.loc[0, "interval_id"] == "i"
    assert result.loc[0, "delta_height_gt_m"] == 3.0
    assert result.loc[0, "physical_prediction_m"] == 0.84

from __future__ import annotations

import pandas as pd

from barofusion.evaluation.rate_transfer import aggregate_event_corrections


def test_fixed_physics_is_independent_of_internal_event_count() -> None:
    interval = pd.DataFrame(
        {
            "sequence_id": ["s"],
            "start_source_event_index": [0],
            "end_source_event_index": [4],
            "duration_s": [4.0],
            "physical_prediction_m": [1.23456789],
            "delta_height_gt_m": [1.0],
        }
    )
    dense = pd.DataFrame(
        {
            "sequence_id": ["s"] * 4,
            "source_baro_event_index": [1, 2, 3, 4],
            "previous_source_baro_event_index": [0, 1, 2, 3],
            "delta_t_s": [1.0] * 4,
            "correction": [0.0] * 4,
        }
    )
    sparse = dense.iloc[[1, 3]].copy()
    sparse["previous_source_baro_event_index"] = [0, 2]
    one = aggregate_event_corrections(interval, dense, correction_column="correction")
    two = aggregate_event_corrections(interval, sparse, correction_column="correction")
    assert abs(one.loc[0, "prediction_m"] - two.loc[0, "prediction_m"]) <= 1e-9

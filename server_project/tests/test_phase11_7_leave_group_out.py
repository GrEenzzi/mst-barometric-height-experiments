from __future__ import annotations

import pandas as pd

from barofusion.evaluation.accumulation_models import leave_one_group_out_predictions


def test_leave_group_out_never_uses_current_group_mean() -> None:
    frame = pd.DataFrame(
        {
            "sequence_id": ["a", "a", "b", "b"],
            "event_count": [1.0, 2.0, 1.0, 2.0],
            "duration_s": [1.0, 2.0, 1.0, 2.0],
            "learned_correction_sum_m": [100.0, 200.0, 1.0, 2.0],
        }
    )
    result = leave_one_group_out_predictions(frame, group_column="sequence_id")
    held_a = result.loc[result["sequence_id"].eq("a")]
    assert held_a["mu_event_excluding_group"].eq(1.0).all()
    assert not result["current_group_used_for_fit"].any()

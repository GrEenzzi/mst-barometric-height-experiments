from __future__ import annotations

import pandas as pd

from barofusion.evaluation.cluster_bootstrap import cluster_mean_ci


def test_cluster_bootstrap_resamples_complete_groups_deterministically() -> None:
    frame = pd.DataFrame(
        {"sequence_id": ["a", "a", "b", "b"], "effect": [1.0, 1.0, 3.0, 3.0]}
    )
    one = cluster_mean_ci(
        frame, group_column="sequence_id", value_column="effect", repetitions=500, seed=3
    )
    two = cluster_mean_ci(
        frame, group_column="sequence_id", value_column="effect", repetitions=500, seed=3
    )
    assert one["estimate"] == 2.0
    assert one["ci_lower"] == two["ci_lower"]
    assert one["ci_upper"] == two["ci_upper"]
    assert one["cluster_count"] == 2

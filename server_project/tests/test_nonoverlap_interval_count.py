from barofusion.datasets.audit.interval_eligibility import (
    Anchor,
    RunIdentity,
    adjacent_intervals,
    independent_run_count,
    nonoverlap_intervals,
)


def test_sparse_anchors_are_not_expanded_to_all_pairs():
    anchors = [Anchor(float(i), float(i), "run-1") for i in range(6)]
    assert len(adjacent_intervals(anchors)) == 5
    rows = nonoverlap_intervals(anchors)
    assert len(rows) == 3
    assert [(row.start_timestamp_s, row.end_timestamp_s) for row in rows] == [
        (0.0, 1.0),
        (2.0, 3.0),
        (4.0, 5.0),
    ]


def test_zero_height_pairs_do_not_count():
    anchors = [Anchor(0, 1, "run"), Anchor(1, 1.1, "run")]
    assert nonoverlap_intervals(anchors) == []


def test_duplicate_hardware_trajectory_collection_is_one_run():
    first_export = RunIdentity("uliss-1", "track-a", "2024-01-01-trial-1")
    duplicate_export = RunIdentity("uliss-1", "track-a", "2024-01-01-trial-1")
    new_collection = RunIdentity("uliss-1", "track-a", "2024-01-02-trial-1")
    assert independent_run_count([first_export, duplicate_export, new_collection]) == 2

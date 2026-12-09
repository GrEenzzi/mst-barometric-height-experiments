import numpy as np
import pandas as pd
import pytest

from barofusion.datasets.samplers import GroupedSampler


def imbalanced_frame():
    rows = []
    for scenario, run, device, count in [
        ("AS4", "run-a", "device-1", 700),
        ("AS4", "run-b", "device-2", 200),
        ("AS5", "run-c", "device-1", 25),
        ("AS5", "run-d", "device-2", 25),
    ]:
        for index in range(count):
            rows.append(
                {
                    "dataset_id": "PerfLoc",
                    "scenario_id": scenario,
                    "collection_run_id": run,
                    "device_id": device,
                    "sequence_id": f"{run}-{device}",
                    "row": index,
                }
            )
    return pd.DataFrame(rows)


def test_uniform_sampler_retains_natural_imbalance():
    frame = imbalanced_frame()
    sampler = GroupedSampler(
        frame, mode="uniform_interval", num_samples=10_000, seed=1
    )
    sampled = frame.iloc[list(sampler)]
    assert (sampled["scenario_id"] == "AS4").mean() > 0.9


def test_scenario_sampler_is_approximately_balanced():
    frame = imbalanced_frame()
    sampler = GroupedSampler(
        frame, mode="balanced_by_scenario", num_samples=10_000, seed=2
    )
    sampled = frame.iloc[list(sampler)]
    fraction = (sampled["scenario_id"] == "AS4").mean()
    assert 0.48 <= fraction <= 0.52


def test_run_and_hierarchical_samplers_balance_runs():
    frame = imbalanced_frame()
    for mode in (
        "balanced_by_collection_run",
        "hierarchical_run_scenario_device",
    ):
        sampler = GroupedSampler(
            frame, mode=mode, num_samples=12_000, seed=3
        )
        counts = frame.iloc[list(sampler)]["collection_run_id"].value_counts(
            normalize=True
        )
        assert np.all(np.abs(counts.to_numpy() - 0.25) < 0.03)


def test_sequence_balanced_sampler_and_split_boundary():
    frame = imbalanced_frame()
    allowed = ["run-a-device-1", "run-c-device-1"]
    subset = frame[frame["sequence_id"].isin(allowed)]
    sampler = GroupedSampler(
        subset,
        mode="sequence_balanced",
        num_samples=4000,
        seed=4,
        allowed_groups=allowed,
        boundary_group_column="sequence_id",
    )
    counts = subset.reset_index(drop=True).iloc[list(sampler)][
        "sequence_id"
    ].value_counts(normalize=True)
    assert np.all(np.abs(counts.to_numpy() - 0.5) < 0.04)
    with pytest.raises(ValueError, match="split boundary"):
        GroupedSampler(
            frame,
            mode="sequence_balanced",
            allowed_groups=allowed,
            boundary_group_column="sequence_id",
        )

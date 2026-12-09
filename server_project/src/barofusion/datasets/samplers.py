"""Configurable grouped samplers that never alter split membership."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

SUPPORTED_MODES = {
    "uniform_interval",
    "balanced_by_scenario",
    "balanced_by_collection_run",
    "hierarchical_run_scenario_device",
    "sequence_balanced",
}


class GroupedSampler(Sampler[int]):
    """Sample rows with replacement under a declared grouping policy."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        mode: str,
        num_samples: int | None = None,
        seed: int = 20260728,
        allowed_groups: Sequence[str] | None = None,
        boundary_group_column: str | None = None,
    ) -> None:
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"unsupported sampler mode: {mode}")
        if not len(frame):
            raise ValueError("sampler frame cannot be empty")
        self.frame = frame.reset_index(drop=True).copy()
        self.mode = mode
        self.num_samples = int(num_samples or len(frame))
        self.seed = int(seed)
        self.epoch = 0
        self.last_indices: list[int] = []
        if allowed_groups is not None:
            if boundary_group_column is None:
                raise ValueError("boundary_group_column is required")
            observed = set(
                self.frame[boundary_group_column].astype(str).unique()
            )
            outside = observed - set(map(str, allowed_groups))
            if outside:
                raise ValueError(
                    f"sampler rows cross split boundary: {sorted(outside)}"
                )
        self._single_group_indices: dict[str, dict[str, np.ndarray]] = {}
        for column in (
            "scenario_id",
            "collection_run_id",
            "sequence_id",
        ):
            if column in self.frame:
                self._single_group_indices[column] = {
                    str(key): np.asarray(indices, dtype=int)
                    for key, indices in self.frame.groupby(column).indices.items()
                }
        self._hierarchical_indices: dict[tuple[str, str, str], np.ndarray] = {}
        self._run_scenarios: dict[str, list[str]] = {}
        self._run_scenario_devices: dict[tuple[str, str], list[str]] = {}
        required = {"collection_run_id", "scenario_id", "device_id"}
        if required.issubset(self.frame.columns):
            for key, indices in self.frame.groupby(
                ["collection_run_id", "scenario_id", "device_id"]
            ).indices.items():
                run, scenario, device = map(str, key)
                self._hierarchical_indices[(run, scenario, device)] = np.asarray(
                    indices, dtype=int
                )
                self._run_scenarios.setdefault(run, []).append(scenario)
                self._run_scenario_devices.setdefault(
                    (run, scenario), []
                ).append(device)
            self._run_scenarios = {
                key: sorted(set(values))
                for key, values in self._run_scenarios.items()
            }
            self._run_scenario_devices = {
                key: sorted(set(values))
                for key, values in self._run_scenario_devices.items()
            }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def _choose_nested(
        self, rng: np.random.Generator, columns: list[str]
    ) -> int:
        if len(columns) == 1:
            groups = self._single_group_indices[columns[0]]
            selected = str(rng.choice(sorted(groups)))
            return int(rng.choice(groups[selected]))
        if columns != ["collection_run_id", "scenario_id", "device_id"]:
            raise ValueError("unsupported nested grouping")
        run = str(rng.choice(sorted(self._run_scenarios)))
        scenario = str(rng.choice(self._run_scenarios[run]))
        device = str(rng.choice(self._run_scenario_devices[(run, scenario)]))
        return int(rng.choice(self._hierarchical_indices[(run, scenario, device)]))

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        indices: list[int] = []
        for _ in range(self.num_samples):
            if self.mode == "uniform_interval":
                index = int(rng.integers(0, len(self.frame)))
            elif self.mode == "balanced_by_scenario":
                index = self._choose_nested(rng, ["scenario_id"])
            elif self.mode == "balanced_by_collection_run":
                index = self._choose_nested(rng, ["collection_run_id"])
            elif self.mode == "hierarchical_run_scenario_device":
                index = self._choose_nested(
                    rng, ["collection_run_id", "scenario_id", "device_id"]
                )
            else:
                index = self._choose_nested(rng, ["sequence_id"])
            indices.append(index)
        self.last_indices = indices
        return iter(indices)

    def observed_distribution(self) -> dict[str, dict[str, int]]:
        """Return counts from the most recently materialized epoch."""

        if not self.last_indices:
            return {}
        sampled = self.frame.iloc[self.last_indices]
        result = {}
        for column in (
            "dataset_id",
            "scenario_id",
            "collection_run_id",
            "device_id",
            "sequence_id",
        ):
            if column in sampled:
                result[column] = {
                    str(key): int(value)
                    for key, value in Counter(
                        sampled[column].astype(str)
                    ).items()
                }
        return result


def sampler_balance_frame(
    frame: pd.DataFrame,
    sampled_indices: Sequence[int],
    *,
    sampler_name: str,
    epoch: int,
) -> pd.DataFrame:
    sampled = frame.reset_index(drop=True).iloc[list(sampled_indices)]
    rows = []
    for column in (
        "scenario_id",
        "collection_run_id",
        "device_id",
        "sequence_id",
    ):
        if column not in sampled:
            continue
        counts = sampled[column].astype(str).value_counts()
        for value, count in counts.items():
            rows.append(
                {
                    "sampler": sampler_name,
                    "epoch": int(epoch),
                    "grouping_column": column,
                    "group_value": value,
                    "sample_count": int(count),
                    "sample_fraction": float(count / len(sampled)),
                    "epoch_sample_count": len(sampled),
                }
            )
    return pd.DataFrame(rows)

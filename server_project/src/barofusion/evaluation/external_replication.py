"""Leakage guards shared by any future external-replication evaluator."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

TARGET_LABEL_COLUMNS = frozenset(
    {
        "z",
        "z_m",
        "elevation",
        "elevation_m",
        "height",
        "height_m",
        "delta_height",
        "delta_height_m",
        "floor_height_m",
        "target_error",
        "signed_error",
        "absolute_error",
    }
)


def assert_target_blind_columns(columns: Iterable[str]) -> None:
    """Reject label/error columns before a target-blind audit starts."""

    found = TARGET_LABEL_COLUMNS.intersection(str(column).lower() for column in columns)
    if found:
        raise ValueError(f"Target-blind audit received forbidden labels: {sorted(found)}")


@dataclass(frozen=True)
class FrozenExternalProtocol:
    """Auditable declaration that a target dataset cannot affect source choices."""

    normalizer_fit_dataset_ids: tuple[str, ...]
    checkpoint_selection_dataset_ids: tuple[str, ...]
    threshold_selection_dataset_ids: tuple[str, ...]
    source_dataset_id: str = "advio"

    def validate(self, target_dataset_id: str) -> None:
        for name, values in (
            ("normalizer fit", self.normalizer_fit_dataset_ids),
            ("checkpoint selection", self.checkpoint_selection_dataset_ids),
            ("threshold selection", self.threshold_selection_dataset_ids),
        ):
            if target_dataset_id in values:
                raise ValueError(f"Target dataset used for {name}: {target_dataset_id}")
            if set(values) != {self.source_dataset_id}:
                raise ValueError(f"{name} is not source-only: {values}")


def assert_frozen_threshold(config: Mapping[str, object], expected: float = 0.10) -> None:
    """Keep the preregistered negative-transfer threshold at exactly 10%."""

    actual = float(config["negative_transfer_threshold_fraction"])
    if actual != expected:
        raise ValueError(f"Negative-transfer threshold changed: {actual} != {expected}")


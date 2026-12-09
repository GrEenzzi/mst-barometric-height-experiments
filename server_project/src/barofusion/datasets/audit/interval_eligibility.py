"""Label-independent, non-all-pairs vertical interval construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Anchor:
    timestamp_s: float
    z_m: float
    run_id: str


@dataclass(frozen=True)
class VerticalInterval:
    run_id: str
    start_timestamp_s: float
    end_timestamp_s: float
    start_z_m: float
    end_z_m: float
    delta_height_m: float
    direction: str
    overlap_group: int


@dataclass(frozen=True)
class RunIdentity:
    hardware_id: str
    trajectory_id: str
    collection_id: str


def independent_run_count(runs: Iterable[RunIdentity]) -> int:
    """Count unique collection identities; repeated exports cannot inflate runs."""

    return len(set(runs))


def _interval(first: Anchor, second: Anchor, group: int) -> VerticalInterval:
    if first.run_id != second.run_id:
        raise ValueError("Anchors from different runs cannot form one interval")
    if second.timestamp_s <= first.timestamp_s:
        raise ValueError("Anchor timestamps must be strictly increasing")
    delta = second.z_m - first.z_m
    direction = "up" if delta > 0 else "down" if delta < 0 else "zero"
    return VerticalInterval(
        first.run_id,
        first.timestamp_s,
        second.timestamp_s,
        first.z_m,
        second.z_m,
        delta,
        direction,
        group,
    )


def adjacent_intervals(anchors: Iterable[Anchor]) -> list[VerticalInterval]:
    ordered = sorted(anchors, key=lambda item: (item.run_id, item.timestamp_s))
    rows: list[VerticalInterval] = []
    group = 0
    for first, second in zip(ordered, ordered[1:]):
        if first.run_id == second.run_id:
            rows.append(_interval(first, second, group))
            group += 1
    return rows


def nonoverlap_intervals(
    anchors: Iterable[Anchor],
    *,
    minimum_abs_height_m: float = 0.25,
) -> list[VerticalInterval]:
    """Pair consecutive anchors (0,1), (2,3), never all point pairs."""

    by_run: dict[str, list[Anchor]] = {}
    for anchor in anchors:
        by_run.setdefault(anchor.run_id, []).append(anchor)
    rows: list[VerticalInterval] = []
    group = 0
    for run_id in sorted(by_run):
        ordered = sorted(by_run[run_id], key=lambda item: item.timestamp_s)
        for index in range(0, len(ordered) - 1, 2):
            row = _interval(ordered[index], ordered[index + 1], group)
            group += 1
            if abs(row.delta_height_m) >= minimum_abs_height_m:
                rows.append(row)
    return rows

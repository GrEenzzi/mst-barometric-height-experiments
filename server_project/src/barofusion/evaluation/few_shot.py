"""Frozen support/query protocol guards and Phase 9A metric helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

NEGATIVE_TRANSFER_RELATIVE_THRESHOLD = 0.10
ALLOWED_SHOTS = (0, 1, 3, 5)
QUERY_LABEL_COLUMNS = frozenset({"delta_height_m", "target_m", "reference_delta_height_m"})


def intervals_overlap(
    start_a: float, end_a: float, start_b: float, end_b: float
) -> bool:
    """Half-open temporal overlap; touching endpoints are allowed."""

    return max(float(start_a), float(start_b)) < min(float(end_a), float(end_b))


def assert_nested_prefixes(prefixes: dict[str, list[str]]) -> None:
    if tuple(sorted(map(int, prefixes))) != ALLOWED_SHOTS:
        raise ValueError("shot prefixes must be exactly 0/1/3/5")
    previous: set[str] = set()
    for shot in ALLOWED_SHOTS:
        ids = list(map(str, prefixes[str(shot)]))
        if len(ids) != shot or len(ids) != len(set(ids)):
            raise ValueError(f"invalid K={shot} support prefix")
        if not previous.issubset(ids):
            raise ValueError("support prefixes are not nested")
        previous = set(ids)


def eligible_query(
    query: pd.DataFrame,
    support: pd.DataFrame,
    *,
    exclude_temporal_overlap: bool = True,
) -> pd.DataFrame:
    """Remove support identities, anchor pairs, and temporal overlap."""

    result = query.copy()
    if support.empty:
        return result
    support_ids = set(support["interval_id"].astype(str))
    pairs = set(
        zip(
            support["start_anchor_index"].astype(int),
            support["end_anchor_index"].astype(int),
            strict=True,
        )
    )
    keep: list[bool] = []
    for row in result.itertuples(index=False):
        allowed = str(row.interval_id) not in support_ids
        allowed &= (int(row.start_anchor_index), int(row.end_anchor_index)) not in pairs
        if allowed and exclude_temporal_overlap:
            allowed = not any(
                intervals_overlap(
                    row.start_timestamp_s,
                    row.end_timestamp_s,
                    item.start_timestamp_s,
                    item.end_timestamp_s,
                )
                for item in support.itertuples(index=False)
            )
        keep.append(bool(allowed))
    return result.loc[keep].copy()


def assert_fit_group_provenance(
    *, target_run: str, fit_runs: Iterable[str], role: str
) -> None:
    runs = set(map(str, fit_runs))
    if str(target_run) in runs:
        raise ValueError(f"target run leaked into {role}: {target_run}")


def assert_query_label_blind(frame: pd.DataFrame) -> None:
    leaked = QUERY_LABEL_COLUMNS & set(frame.columns)
    if leaked:
        raise ValueError(f"query labels passed to prediction API: {sorted(leaked)}")


def metric_row(frame: pd.DataFrame, *, prediction: str, **groups: object) -> dict[str, object]:
    error = frame[prediction].to_numpy(float) - frame["delta_height_m"].to_numpy(float)
    absolute = np.abs(error)
    truth = frame["delta_height_m"].to_numpy(float)
    physical_error = np.abs(frame["physical_height_sum_m"].to_numpy(float) - truth)
    denominator = np.maximum(physical_error, 1e-12)
    nonzero = np.abs(truth) >= 0.25
    return {
        **groups,
        "n_intervals": int(len(frame)),
        "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "median_ae_m": float(np.median(absolute)),
        "p90_ae_m": float(np.quantile(absolute, 0.90)),
        "p95_ae_m": float(np.quantile(absolute, 0.95)),
        "signed_bias_m": float(error.mean()),
        "direction_accuracy": float(np.mean(np.sign(frame[prediction].to_numpy(float)[nonzero]) == np.sign(truth[nonzero]))) if nonzero.any() else float("nan"),
        "catastrophic_error_rate": float(np.mean(absolute > 2.0)),
        "negative_transfer_rate": float(np.mean(absolute > (1.0 + NEGATIVE_TRANSFER_RELATIVE_THRESHOLD) * denominator)),
        "error_per_vertical_meter": float(absolute.sum() / max(np.abs(truth).sum(), 1e-12)),
        "terminal_run_error_m": float(error.sum()),
        "fallback_rate": float(frame.get("fallback", pd.Series(False, index=frame.index)).astype(bool).mean()),
        "clipping_rate": float(frame.get("clipped", pd.Series(False, index=frame.index)).astype(bool).mean()),
        "gate_mean": float(frame.get("gate", pd.Series(1.0, index=frame.index)).mean()),
        "gate_activation_rate": float((frame.get("gate", pd.Series(1.0, index=frame.index)) < 1.0 - 1e-12).mean()),
        "gate_near_zero_rate": float((frame.get("gate", pd.Series(1.0, index=frame.index)) < 0.01).mean()),
    }

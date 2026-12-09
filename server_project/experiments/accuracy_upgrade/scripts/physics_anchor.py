"""Physics-anchored cumulative residual post-processing.

This module deliberately operates only on *chronologically composable* increments.
It must not be applied by simply iterating over overlapping fixed-duration windows.

For an atomic or otherwise non-overlapping increment k,

    r_k = h_learned,k - h_physics,k
    D~_k = exp(-dt_k / tau) D_{k-1} + beta r_k
    D_k = bound(D~_k; D_max)
    h_anchor,k = h_physics,k + D_k - D_{k-1}

Therefore, within a contiguous chain,

    cumulative(h_anchor) = cumulative(h_physics) + D_k.

With a hard bound, |D_k| <= D_max exactly.  beta=0 recovers physics;
tau=inf and D_max=inf recovers scalar/global blending.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import pandas as pd

BoundMode = Literal["hard", "soft", "none"]


@dataclass(frozen=True)
class PhysicsAnchorConfig:
    beta: float
    tau_seconds: float = math.inf
    max_deviation_m: float = math.inf
    bound_mode: BoundMode = "hard"

    def validate(self) -> None:
        if not np.isfinite(self.beta) or not 0.0 <= float(self.beta) <= 1.0:
            raise ValueError("beta must be finite and in [0, 1]")
        if not math.isinf(float(self.tau_seconds)) and float(self.tau_seconds) <= 0.0:
            raise ValueError("tau_seconds must be positive or inf")
        if not math.isinf(float(self.max_deviation_m)) and float(self.max_deviation_m) <= 0.0:
            raise ValueError("max_deviation_m must be positive or inf")
        if self.bound_mode not in {"hard", "soft", "none"}:
            raise ValueError(f"unsupported bound mode: {self.bound_mode}")


def _decay(dt_s: float, tau_s: float) -> float:
    if math.isinf(float(tau_s)):
        return 1.0
    return float(math.exp(-max(float(dt_s), 0.0) / float(tau_s)))


def _bound(value: float, limit: float, mode: BoundMode) -> tuple[float, bool]:
    if mode == "none" or math.isinf(float(limit)):
        return float(value), False
    limit = float(limit)
    if mode == "hard":
        bounded = float(np.clip(value, -limit, limit))
        return bounded, bool(abs(value) > limit)
    # Smooth, locally identity saturation.  "active" is reported when the
    # unbounded proposal lies outside the nominal +/- D_max interval.
    bounded = float(limit * math.tanh(value / limit))
    return bounded, bool(abs(value) > limit)


def anchor_method_name(config: PhysicsAnchorConfig) -> str:
    finite_tau = not math.isinf(float(config.tau_seconds))
    finite_bound = not math.isinf(float(config.max_deviation_m))
    if finite_tau and finite_bound:
        return "full_physics_anchor"
    if finite_tau:
        return "leaky_cumulative_anchor"
    if finite_bound:
        return "bounded_cumulative_anchor"
    return "global_blend_equivalent"


def apply_cumulative_anchor(
    frame: pd.DataFrame,
    config: PhysicsAnchorConfig,
    *,
    prediction_col: str = "prediction_m",
    physics_col: str = "physics_prediction_m",
    sequence_col: str = "sequence_id",
    start_index_col: str = "start_source_event_index",
    end_index_col: str = "end_source_event_index",
    duration_col: str = "duration_s",
    view_col: str | None = "sampling_view",
    reset_on_index_gap: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cumulative anchor to a table of composable increments.

    Rows are sorted chronologically inside each sequence (and sampling view, if
    present).  The state is reset at sequence/view boundaries and, by default,
    whenever source-event indices are not contiguous.  This makes the function
    safe for H=1 event increments even if invalid/missing rows create gaps.

    The input prediction is treated as the learned prediction *before* anchor
    post-processing.  beta is applied inside the residual-state update.
    """

    config.validate()
    required = {
        prediction_col,
        physics_col,
        sequence_col,
        start_index_col,
        end_index_col,
        duration_col,
    }
    if view_col is not None and view_col in frame.columns:
        required.add(view_col)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"anchor frame is incomplete: {sorted(missing)}")
    if frame.empty:
        raise ValueError("anchor frame is empty")

    result = frame.copy()
    numeric = result[[prediction_col, physics_col, duration_col]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("anchor input contains nonfinite prediction/physics/duration")
    if (result[duration_col].to_numpy(float) < 0.0).any():
        raise ValueError("anchor input contains negative duration")

    group_cols = [sequence_col]
    if view_col is not None and view_col in result.columns:
        group_cols.append(view_col)

    # Preserve a stable identifier order for writing back to the original frame.
    result["__anchor_row_order"] = np.arange(len(result), dtype=np.int64)
    sort_cols = [*group_cols, start_index_col, end_index_col, "__anchor_row_order"]
    ordered = result.sort_values(sort_cols, kind="mergesort").copy()

    for column, default in (
        ("anchor_state_before_m", np.nan),
        ("anchor_state_after_m", np.nan),
        ("anchor_unbounded_state_m", np.nan),
        ("anchor_residual_input_m", np.nan),
        ("anchor_decay", np.nan),
        ("anchor_bound_active", False),
        ("anchor_state_reset", False),
    ):
        ordered[column] = default

    diagnostics: list[dict[str, object]] = []
    grouped = ordered.groupby(group_cols, sort=False, dropna=False)
    for group_key, group in grouped:
        state = 0.0
        previous_end: int | None = None
        active_count = 0
        reset_count = 0
        max_abs_state = 0.0
        sum_abs_state = 0.0
        row_count = 0

        for idx, row in group.iterrows():
            start_index = int(row[start_index_col])
            end_index = int(row[end_index_col])
            if end_index <= start_index:
                raise ValueError(
                    f"non-advancing anchor increment: {group_key} {start_index}->{end_index}"
                )

            reset = previous_end is None or (
                reset_on_index_gap and start_index != previous_end
            )
            if reset:
                state = 0.0
                reset_count += 1

            state_before = float(state)
            residual = float(row[prediction_col] - row[physics_col])
            decay = _decay(float(row[duration_col]), float(config.tau_seconds))
            proposed = decay * state_before + float(config.beta) * residual
            state_after, active = _bound(
                proposed, float(config.max_deviation_m), config.bound_mode
            )
            anchored_prediction = float(row[physics_col]) + state_after - state_before

            ordered.at[idx, prediction_col] = anchored_prediction
            ordered.at[idx, "anchor_state_before_m"] = state_before
            ordered.at[idx, "anchor_state_after_m"] = state_after
            ordered.at[idx, "anchor_unbounded_state_m"] = proposed
            ordered.at[idx, "anchor_residual_input_m"] = residual
            ordered.at[idx, "anchor_decay"] = decay
            ordered.at[idx, "anchor_bound_active"] = bool(active)
            ordered.at[idx, "anchor_state_reset"] = bool(reset)

            state = state_after
            previous_end = end_index
            active_count += int(active)
            row_count += 1
            max_abs_state = max(max_abs_state, abs(state_after))
            sum_abs_state += abs(state_after)

        if isinstance(group_key, tuple):
            key_values = group_key
        else:
            key_values = (group_key,)
        record: dict[str, object] = {
            name: value for name, value in zip(group_cols, key_values)
        }
        record.update(
            {
                "anchor_row_count": row_count,
                "anchor_reset_count": reset_count,
                "anchor_bound_active_count": active_count,
                "anchor_bound_active_rate": active_count / max(row_count, 1),
                "anchor_max_abs_state_m": max_abs_state,
                "anchor_mean_abs_state_m": sum_abs_state / max(row_count, 1),
                "anchor_final_state_m": float(state),
                "anchor_final_abs_state_m": abs(float(state)),
            }
        )
        diagnostics.append(record)

    ordered["predicted_residual_m"] = (
        ordered[prediction_col] - ordered[physics_col]
    )
    ordered = ordered.sort_values("__anchor_row_order", kind="mergesort").drop(
        columns="__anchor_row_order"
    )
    return ordered.reset_index(drop=True), pd.DataFrame(diagnostics)


def anchored_fixed_window_terminal_errors(
    duration_predictions: pd.DataFrame,
    h1: pd.DataFrame,
    *,
    config: PhysicsAnchorConfig,
    prediction_col: str = "prediction_m",
) -> tuple[float, pd.DataFrame]:
    """Terminal error using the existing contiguous non-overlapping 16-s chain.

    This mirrors ``evaluate_dev.fixed_window_terminal_errors`` exactly for chain
    construction and remainder handling, but applies the cumulative anchor only
    to the chosen non-overlapping 16-s windows.  Overlapping 16-s validation
    windows are *never* used sequentially.
    """

    config.validate()
    required_duration = {
        "sequence_id",
        "requested_duration_s",
        "start_source_event_index",
        "end_source_event_index",
        "duration_s",
        "physics_prediction_m",
        prediction_col,
    }
    required_h1 = {
        "sequence_id",
        "start_source_event_index",
        "physics_prediction_m",
        "reference_m",
    }
    if required_duration - set(duration_predictions.columns):
        raise ValueError("duration predictions are incomplete for anchored terminal")
    if required_h1 - set(h1.columns):
        raise ValueError("H=1 predictions are incomplete for anchored terminal")

    rows: list[dict[str, object]] = []
    sixteen = duration_predictions.loc[
        duration_predictions["requested_duration_s"].eq(16.0)
    ]
    for sequence, event_rows in h1.groupby("sequence_id", sort=True):
        windows = sixteen.loc[sixteen["sequence_id"].eq(sequence)].sort_values(
            ["start_source_event_index", "end_source_event_index"],
            kind="mergesort",
        )
        if windows["start_source_event_index"].duplicated().any():
            raise RuntimeError(f"duplicate 16-s start index for {sequence}")
        by_start = {
            int(row.start_source_event_index): row
            for row in windows.itertuples(index=False)
        }
        first_event = int(event_rows["start_source_event_index"].min())
        current = first_event
        state = 0.0
        chosen_count = 0
        active_count = 0
        learned_chain = 0.0
        physics_chain = 0.0
        max_abs_state = 0.0

        while current in by_start:
            item = by_start[current]
            next_start = int(item.end_source_event_index)
            if next_start <= current:
                raise AssertionError("terminal chain does not advance")
            residual = float(getattr(item, prediction_col) - item.physics_prediction_m)
            decay = _decay(float(item.duration_s), float(config.tau_seconds))
            proposed = decay * state + float(config.beta) * residual
            new_state, active = _bound(
                proposed, float(config.max_deviation_m), config.bound_mode
            )
            anchored_increment = float(item.physics_prediction_m) + new_state - state
            learned_chain += anchored_increment
            physics_chain += float(item.physics_prediction_m)
            state = new_state
            current = next_start
            chosen_count += 1
            active_count += int(active)
            max_abs_state = max(max_abs_state, abs(state))

        total_reference = float(event_rows["reference_m"].sum())
        total_physics = float(event_rows["physics_prediction_m"].sum())
        prediction = learned_chain + (total_physics - physics_chain)
        error = prediction - total_reference
        rows.append(
            {
                "sequence_id": sequence,
                "terminal_signed_error_m": error,
                "terminal_absolute_error_m": abs(error),
                "learned_complete_16s_window_count": chosen_count,
                "remainder_policy": "fixed_physics",
                "anchor_final_state_m": float(state),
                "anchor_final_abs_state_m": abs(float(state)),
                "anchor_max_abs_state_m": max_abs_state,
                "anchor_bound_active_count": active_count,
                "anchor_bound_active_rate": active_count / max(chosen_count, 1),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty or not np.isfinite(result["terminal_absolute_error_m"]).all():
        raise RuntimeError("anchored terminal evaluation is incomplete or nonfinite")
    return float(result["terminal_absolute_error_m"].mean()), result

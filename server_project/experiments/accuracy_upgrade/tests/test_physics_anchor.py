from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_ROOT))

from physics_anchor import (
    PhysicsAnchorConfig,
    anchored_fixed_window_terminal_errors,
    apply_cumulative_anchor,
)


def _h1_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence_id": ["s1"] * 4,
            "sampling_view": ["native"] * 4,
            "start_source_event_index": [0, 1, 2, 3],
            "end_source_event_index": [1, 2, 3, 4],
            "duration_s": [1.0] * 4,
            "physics_prediction_m": [1.0] * 4,
            "prediction_m": [1.2] * 4,
            "reference_m": [1.1] * 4,
        }
    )


def test_beta_zero_recovers_physics() -> None:
    frame = _h1_frame()
    out, _ = apply_cumulative_anchor(
        frame,
        PhysicsAnchorConfig(beta=0.0, tau_seconds=math.inf, max_deviation_m=0.5),
    )
    np.testing.assert_allclose(out["prediction_m"], frame["physics_prediction_m"])


def test_unbounded_infinite_tau_equals_scalar_blend() -> None:
    frame = _h1_frame()
    beta = 0.5
    out, _ = apply_cumulative_anchor(
        frame,
        PhysicsAnchorConfig(beta=beta, tau_seconds=math.inf, max_deviation_m=math.inf),
    )
    expected = frame["physics_prediction_m"] + beta * (
        frame["prediction_m"] - frame["physics_prediction_m"]
    )
    np.testing.assert_allclose(out["prediction_m"], expected)


def test_hard_bound_limits_cumulative_deviation() -> None:
    frame = _h1_frame()
    limit = 0.25
    out, diag = apply_cumulative_anchor(
        frame,
        PhysicsAnchorConfig(beta=1.0, tau_seconds=math.inf, max_deviation_m=limit),
    )
    physics_cumulative = out["physics_prediction_m"].cumsum().to_numpy(float)
    anchor_cumulative = out["prediction_m"].cumsum().to_numpy(float)
    assert np.max(np.abs(anchor_cumulative - physics_cumulative)) <= limit + 1e-12
    assert float(diag["anchor_max_abs_state_m"].max()) <= limit + 1e-12
    assert int(diag["anchor_bound_active_count"].sum()) > 0


def test_index_gap_resets_state() -> None:
    frame = _h1_frame().iloc[[0, 1, 3]].copy()
    out, _ = apply_cumulative_anchor(
        frame,
        PhysicsAnchorConfig(beta=1.0, tau_seconds=math.inf, max_deviation_m=1.0),
        reset_on_index_gap=True,
    )
    # Row starting at 3 follows previous end=2, so it must reset and behave like
    # the first residual in a new chain.
    last = out.sort_values("start_source_event_index").iloc[-1]
    assert bool(last["anchor_state_reset"])
    assert abs(float(last["anchor_state_before_m"])) < 1e-12


def test_terminal_uses_only_non_overlapping_16s_chain() -> None:
    # H=1 support 0..32.  The duration table includes overlapping starts at 0,
    # 1 and 16; only 0->16 and 16->32 may be composed.
    h1 = pd.DataFrame(
        {
            "sequence_id": ["s1"] * 32,
            "start_source_event_index": list(range(32)),
            "end_source_event_index": list(range(1, 33)),
            "physics_prediction_m": [0.1] * 32,
            "reference_m": [0.1] * 32,
        }
    )
    duration = pd.DataFrame(
        {
            "sequence_id": ["s1", "s1", "s1"],
            "requested_duration_s": [16.0, 16.0, 16.0],
            "duration_s": [16.0, 16.0, 16.0],
            "start_source_event_index": [0, 1, 16],
            "end_source_event_index": [16, 17, 32],
            "physics_prediction_m": [1.6, 1.6, 1.6],
            "prediction_m": [1.8, 99.0, 1.8],
        }
    )
    score, detail = anchored_fixed_window_terminal_errors(
        duration,
        h1,
        config=PhysicsAnchorConfig(beta=1.0, tau_seconds=math.inf, max_deviation_m=1.0),
    )
    assert int(detail.iloc[0]["learned_complete_16s_window_count"]) == 2
    # Overlapping 1->17 outlier must be ignored; terminal error is +0.4 m.
    assert abs(score - 0.4) < 1e-12

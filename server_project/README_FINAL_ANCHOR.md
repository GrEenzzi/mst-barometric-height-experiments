# Physics-anchor final-lock overlay

This overlay extends the existing immutable final-lock pipeline to support the
validation-selected `bounded_cumulative_anchor` winner.

Important behavior:

- `freeze_final.py` compares the existing safe-fusion validation winner with the
  completed `physics_anchor/full` validation winner using the frozen selection
  rule: eligible-fold count descending, then mean composite score ascending.
- If the anchor wins, the exact foldwise validation-selected beta/tau/Dmax and
  validation-fitted static fusion covariance are locked per fold.
- `run_final_locked.py` keeps independent fixed-duration/rate-transfer windows
  on beta-only local blending, applies the cumulative state only to composable
  H=1 increments, and uses the anchored non-overlapping 16-s chain for terminal
  evaluation.
- The nonlinear cumulative anchor is reapplied after three-seed averaging for
  the primary ensemble, matching the development protocol.
- `preflight_final.py` exercises the locked anchor on validation H=1 increments
  only. Outer ADVIO test and PerfLoc remain unopened until the one-shot final.

Recommended server sequence after overlay extraction:

1. Verify no lock/final results already exist.
2. Run the full test suite.
3. Run `freeze_final.py` exactly once.
4. Inspect the frozen YAML; it should show:
   `method: bounded_cumulative_anchor` and `selection_source: physics_anchor_full`.
5. Run `preflight_final.py`.
6. Only after preflight passes, run `run_final_locked.py` exactly once.

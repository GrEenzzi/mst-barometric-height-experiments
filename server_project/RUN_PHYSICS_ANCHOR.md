# Physics-anchor validation patch

This patch is intentionally **development/validation only**.  It does not
modify `safe_fusion_summary.json`, `freeze_final.py`, `preflight_final.py`, or
`run_final_locked.py`.  That prevents accidentally locking a new postprocessor
before the validation result has been inspected.

## Install

From the extracted patch root, copy the `experiments/accuracy_upgrade/...`
files into the same paths under `/root/autodl-tmp/baro_height_fusion`.

The existing `configs/base.yaml` is not replaced.  A separate
`configs/physics_anchor.yaml` is added so the already-completed safe-fusion
experiment remains reproducible.

## Sanity test

```bash
cd /root/autodl-tmp/baro_height_fusion
.venv/bin/python -m pytest -q \
  experiments/accuracy_upgrade/tests/test_physics_anchor.py
```

Expected: 5 tests passed.

## Phase 1: bounded cumulative anchor

```bash
cd /root/autodl-tmp/baro_height_fusion
unset OMP_NUM_THREADS

nohup .venv/bin/python \
  experiments/accuracy_upgrade/scripts/run_physics_anchor.py \
  --phase bounded --resume \
  > experiments/accuracy_upgrade/logs/physics_anchor_bounded.out \
  2> experiments/accuracy_upgrade/logs/physics_anchor_bounded.err \
  < /dev/null &

echo "PID=$!"
```

Progress:

```bash
ps -eo pid,ppid,etime,%cpu,%mem,cmd \
  | grep -E 'run_physics_anchor.py' | grep -v grep

tail -n 40 experiments/accuracy_upgrade/logs/physics_anchor_bounded.out
tail -n 40 experiments/accuracy_upgrade/logs/physics_anchor_bounded.err
```

Main outputs:

- `results/dev/physics_anchor/bounded_grid.csv`
- `results/dev/physics_anchor/bounded_foldwise_selected.csv`
- `tables/physics_anchor_bounded_validation_ranking.csv`
- `tables/physics_anchor_bounded_shared_ranking.csv`
- `tables/postprocessor_bounded_comparison.csv`
- `results/dev/physics_anchor/bounded_summary.json`

## Phase 2: full anchor (only if Phase 1 justifies it)

```bash
nohup .venv/bin/python \
  experiments/accuracy_upgrade/scripts/run_physics_anchor.py \
  --phase full --resume \
  > experiments/accuracy_upgrade/logs/physics_anchor_full.out \
  2> experiments/accuracy_upgrade/logs/physics_anchor_full.err \
  < /dev/null &
```

`--resume` writes/uses every completed grid row, so an interrupted fusion grid
can continue without retraining PPN-Affine.

## Methodological note

- Independent 16-s RMSE and rate-transfer metrics use `physics + beta * residual`.
- Terminal applies the cumulative state only to the exact non-overlapping 16-s
  chain already used by the project.
- Fusion applies the cumulative state to native H=1 event increments.
- State resets at complete-sequence boundaries and event-index gaps.
- No outer ADVIO test labels or PerfLoc labels are consumed.

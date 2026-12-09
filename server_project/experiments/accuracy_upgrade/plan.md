# Accuracy Upgrade: Frozen Development Plan

This plan is fixed before the first smoke-test gradient update. All selection
uses complete-sequence inner validation; outer held-out ADVIO and PerfLoc are
confirmatory only.

## Directory and role isolation

```text
experiments/accuracy_upgrade/
  cache/dev/                 # per-fold inner train/validation only
  cache/final_locked/        # created/read only by locked final command
  checkpoints/{smoke,screening,focused,ablation}/
  results/dev/
  results/final_locked/      # creation is refused before config lock
  configs/ splits/ logs/ tables/ figures/ scripts/ tests/
```

Every command records its CLI, configuration SHA-256, split SHA-256, git commit,
seed, feature list, normalizer state, device, start/end time, and status. Missing
jobs, nonfinite values, role overlap, or hash mismatch are hard errors.

## Window representation

The canonical supervised units are audited ADVIO intervals with 2/4/8/16-s
requested durations. All valid event-start windows are retained for validation
and evaluation. Training uses the deterministic first eligible start in each
one-second sequence-time bin. Each row records fixed native pressure/reference
endpoints and a lazy IMU segment descriptor; each sequence's actual IMU arrays
are stored once as compressed cache data, so windows do not duplicate raw IMU.

Input views are native, causal 0.75/0.5/0.25 Hz last-observation streams, and
seeded Bernoulli thinning. Scalar window features and causal event features are
computed without dataset identity or labels. The physical prediction always
uses the frozen native endpoint pressures. Validation uses native, 0.5 Hz, and
0.25 Hz only. Event-count H=1/H=8 windows are evaluation-only for compatibility
and fusion; they do not replace the primary duration-defined supervision.

## Models

Screening includes fixed physics and the read-only established Initial-D,
Initial-RQT/RQT, and Full reference results where their metrics are compatible,
plus newly trained WR-MLP, WR-TCN-small, WR-GRU-small, PPN-Affine, PPN-Teff, and
W-E2E. WR-TCN-medium is a capacity diagnostic. An offline bidirectional upper
bound is optional and never eligible as the primary candidate.

- WR-MLP: 2--3 LayerNorm/SiLU hidden layers, width 64 or 96.
- WR-TCN: left-causal dilated blocks (1,2,4,8), masked pooling, width 48/64.
- WR-GRU: packed causal GRU, hidden 48/64.
- PPN-Affine: bounded scale +/-0.15 and drift rate +/-0.05 m/s.
- PPN-Teff: `T0*exp(0.10*tanh(raw))` and bounded drift.
- W-E2E: causal sequence model with physics as an input but no additive physics
  shortcut, capacity matched to WR-TCN.

Free residual models compare a linear head with `B*tanh(raw/B)`, where B is a
fixed inner-training absolute-residual quantile. PPN limits live in YAML and
boundary-hit rates are always reported.

## Loss configurations and staged budget

Huber delta is 0.10 m. The base multi-task weights are consistency 0.1,
long-horizon 0.1, sequence-terminal 0.1, physics deviation 0.001, and PPN
smoothness 0.01. The following ten preregistered variants are searched by
successive halving, not a Cartesian grid:

| ID | consistency | long | terminal | physics | smooth |
|---|---:|---:|---:|---:|---:|
| L0 | 0.0 | 0.1 | 0.1 | 0.001 | 0.00 |
| L1 | 0.1 | 0.1 | 0.1 | 0.001 | 0.01 |
| L2 | 0.5 | 0.1 | 0.1 | 0.001 | 0.01 |
| L3 | 0.1 | 0.5 | 0.1 | 0.001 | 0.01 |
| L4 | 0.1 | 0.1 | 0.5 | 0.001 | 0.01 |
| L5 | 0.5 | 0.5 | 0.1 | 0.001 | 0.01 |
| L6 | 0.5 | 0.1 | 0.5 | 0.001 | 0.01 |
| L7 | 0.1 | 0.5 | 0.5 | 0.010 | 0.01 |
| L8 | 0.0 | 0.5 | 0.5 | 0.010 | 0.00 |
| L9 | 0.5 | 0.5 | 0.5 | 0.010 | 0.01 |

1. Smoke: fold 0, seed 260730, 10 epochs; no selection.
2. Screening: six families, five folds, seed 260730, at most 35 epochs with
   patience 7; retain three families by mean validation composite score subject
   to hard constraints.
3. Focused search: all ten loss variants on fold 0/seed 260730; retain three per
   family, evaluate those on five folds/seed 260730; choose one fixed setting
   per family, then train all five folds and all three seeds for up to 90 epochs
   with patience 15. Only inner validation is visible.
4. Safe fusion: for the best two learned candidates, fit GlobalBlend and
   Shrinkage over alpha/beta = 0.0,0.1,...,1.0. Fit SafeGate from sequence-level
   cross-fitted inner-training predictions with gate penalties 0, 0.001, 0.01.
   Each OOF base learner also refits its normalizer after excluding the complete
   prediction sequences. Gate coefficients optimize Huber fused-height error
   plus the frozen conservative penalty; inner validation selects the penalty.
5. Freeze one primary candidate and all training/fusion settings in
   `frozen_final_config.yaml`, then write and verify its SHA-256.
6. Execute exactly one final command covering outer ADVIO, 22-sequence fusion,
   and target-blind PerfLoc prediction followed by label merge.

If the first-stage candidate does not beat fixed physics on inner validation,
Mode-MoE may be attempted only after recording class reliability and imbalance;
otherwise that optional branch is not run.

## Selection score and constraints

The fixed score is

```text
0.30*(16s RMSE / physics 16s RMSE)
+ 0.20*(terminal absolute error / physics terminal absolute error)
+ 0.15*(mean absolute mismatch penalty / 0.10 m)
+ 0.15*(rate-stress RMSE / physics rate-stress RMSE)
+ 0.20*(fusion ATE / physics fusion ATE)
```

Mismatch is the mean of the two frozen native<->0.5-Hz directional absolute
penalties. No weight may change after seeing an outer result. Candidate
eligibility additionally requires both directional penalties <=0.10 m,
terminal <=1.20 times physics, fusion ATE <=1.15 times physics, finite outputs,
and complete fold/seed coverage.

## Conservative fusion

GlobalBlend and Shrinkage scale the learned correction by a validation-selected
coefficient in [0,1]. SafeGate uses only correction magnitude, fold-ensemble
disagreement, event count/rate, pressure dynamics, IMU activity, anomaly/OOD,
duration, and predicted variance. Its base predictions are sequence-level OOF
within inner training. It reports mean gate, fallback rate (`g<0.05`),
gain correlation, and rate-view distributions. It is never refit on outer or
PerfLoc.

Fusion scoring and the locked confirmatory run use the established
Phase-10A/12D validation-static protocol, including native-event VIO alignment,
pressure/tracking validity, validation-fitted VIO and method-specific
barometer variances, anomaly variance inflation, and the same robust solver.
The frozen fold calibration stores these variances before outer-test access.

## Final metrics and inference units

The final command reports the requested ADVIO height horizons, terminal/drift/
bias, native/0.5/0.25/random-thinning robustness, event-count partial R2,
PerfLoc pooled and four-run macro metrics, factor-graph vertical ATE, efficiency,
all seed summaries with population and sample SD, and per-sequence/run values.
Paired bootstrap and Wilcoxon use complete ADVIO sequences (22 for fusion) and
PerfLoc is descriptive at four-run level. The confirmatory Holm family is fixed
to candidate height vs physics, candidate fusion vs physics, and candidate
fusion vs VIO-only.

## Ablations and stop rules

All thirteen requested mechanism comparisons plus small/medium capacity are
kept, including failed runs. Ablations reuse the selected family and validation
protocol; they never choose the primary after final lock. Larger capacity stops
if validation worsens. Any NaN, missing fold/seed, overwritten locked result,
test-label access during development, or modified frozen hash aborts execution.
The report assigns Tier A/B/C/D exactly from the preregistered thresholds and
does not revise the config to improve the tier.

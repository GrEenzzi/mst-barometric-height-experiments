# Phase 5 experiment protocol

## Scope and frozen invariants

This document freezes the data protocol prepared in Phase 5. Phase 5 builds
indexes, grouped splits, training-only normalizers, samplers, and lazy CPU data
loaders. It does not train a network and does not start Phase 6.

The following rules are mandatory for every later experiment:

- A pressure event is one observed pressure sample at its native timestamp.
  Pressure is never resampled or interpolated to the IMU rate.
- The shared learning target is a residual relative to the fixed physical
  formula. Globally fitted scale/drift parameters from Phase 4 remain baselines
  and never define network labels.
- Every row inherits the split role of its complete ADVIO sequence or PerfLoc
  collection run. Events, horizons, anchor intervals, and devices are never
  independently randomized across roles.
- Normalization statistics are fitted only on the declared training groups.
- ADVIO candidate events are QA annotations only and never supply targets.
- `all_valid_anchor_pair` rows are correlated descriptive indexes, not
  independent evaluation units or core training-loader rows.

## Fixed physical trunk and targets

For two consecutive pressure observations, in Pa, the fixed prediction is

```text
delta_h_phy = -(R_d * T0 / g) * log(p_k / p_(k-1))
R_d = 287.05 J/(kg K)
T0  = 288.15 K
g   = 9.80665 m/s^2
```

Upward height is positive. ADVIO event supervision is

```text
residual_target_m = reference_delta_height_m - physical_delta_height_m
```

PerfLoc has no event-level target. Its sparse anchor target is available only
as an interval sum:

```text
residual_sum_target_m = delta_height_m - physical_height_sum_m
```

No dataset-specific `a`, `b`, or fitted temperature enters either target.

## Native asynchronous event index

`data/processed/indexes/baro_events.parquet` contains one row per real pressure
sample for every barometer-equipped device. Event zero is the local pressure
reference and is not a training increment. For event `k > 0`, the IMU interval
is `(t_(k-1), t_k]`. `imu_start_index` is inclusive and `imu_end_index` is
exclusive, so the source slice is `[start, end)` and no IMU subsequence is
copied into the index.

The index preserves identity, raw/canonical timestamps, native `delta_t_s`,
current and previous pressure row indexes, source pressure validity/anomaly
flags, source IMU indexes and coverage, relative log pressure, pressure
derivative, the fixed physical increment, ADVIO reference/target fields, and a
`sequence_run_block_id`. The adjacent residual pair is explicit through
`previous_residual_target_m`, `residual_pair_previous_event_index`, and
`adjacent_residual_pair_valid`.

An event is training-valid only when pressure endpoints and native elapsed time
are valid, the gap does not exceed the sequence discontinuity threshold, and
the complete IMU interval has both accelerometer and gyroscope observations.
ADVIO additionally requires both reference endpoints. PerfLoc event targets
remain missing by design.

## ADVIO multi-scale indexes

`advio_event_horizons.parquet` indexes `H = 1, 2, 4, 8` consecutive native
pressure increments. `actual_delta_t_s` is always retained; `H=8` must never be
described as eight seconds.

`advio_time_horizons.parquet` indexes requested durations of 2, 4, 8, and 16
seconds. The end event is the first native event at or after the requested end
time. Both `actual_duration_s` and `time_matching_error_s` are retained.

A horizon is valid only if all increments inside the same sequence are valid
and contiguous. It stores only start/end event indexes and accumulated physics,
reference, and residual values. Overlapping horizons are allowed within a
sequence but always inherit that sequence's split role.

## PerfLoc sparse supervision

`perfloc_anchor_intervals.parquet` is an index-only table and retains three
families:

1. `adjacent_anchor_interval`: sparse training candidates;
2. `non_overlapping_eval_interval`: primary independent statistical units;
3. `all_valid_anchor_pair`: correlated, descriptive multi-scale analysis only.

Rows store collection/device identity, anchor and sensor endpoints, real
duration, height target, fixed physical sum, residual sum, native sample counts,
coverage, anomaly and validity fields. They do not contain sensor subsequences.
The same physical anchor pair may have more than one family membership; this is
intentional metadata, not extra independent evidence.

OnePlus rows remain available for IMU-only/missing-modality extensions but have
`has_barometer=false`, zero core eligibility, and no fabricated pressure.
Nexus pressure anomalies remain unmodified and propagate through anomaly and
quality flags. Adjacent intervals are the default training family;
non-overlapping intervals are the default statistical family. All-pairs have
zero sampling weight and `eligible_for_core_dataloader=false`.

## Frozen grouped protocols

The versioned YAML files in `splits/` are authoritative:

- `advio_grouped_cv.yaml`: deterministic, complete-sequence 5-fold outer
  protocol with a complete validation fold rotated inside each outer split;
- `perfloc_leave_one_run_out.yaml`: four-fold leave-one-collection-run-out,
  with every device in a run inheriting the run role;
- `perfloc_paired_leave_one_device_out.yaml`: within-run device analysis only,
  explicitly `independent_route_generalization=false`;
- `cross_dataset.yaml`: ADVIO-to-PerfLoc zero-shot, PerfLoc-to-ADVIO zero-shot,
  and the deterministic Cartesian mapping for joint dense+sparse outer folds.

The split rationale and exact assignments are documented in
`docs/SPLIT_RATIONALE.md`.

## Training-only normalization

Each saved normalizer records the precise training sequence/run list, row
counts, statistics, and SHA-256 state hash. It standardizes six IMU channels,
relative log pressure, pressure derivative, and real `delta_t_s`. It does not
fit an absolute-pressure statistic.

ADVIO-to-PerfLoc zero-shot evaluation uses the normalizer of the corresponding
ADVIO source training fold. PerfLoc-to-ADVIO uses a normalizer fitted on the
declared PerfLoc source training runs. Target-domain statistics and target
height labels are prohibited. A target sequence may use its first valid
pressure only as a label-free local reference.

## Samplers and statistical units

Supported sampling modes are uniform interval, scenario-balanced,
collection-run-balanced, hierarchical run/scenario/device, and ADVIO
sequence-balanced. Sampling is with replacement from a frame already restricted
to the training role; the sampler validates the declared split boundary.

The recommended PerfLoc sampler chooses collection runs approximately equally,
then the scenario and device available within the chosen run. With the frozen
training folds this also makes AS4/AS5 approximately equal and prevents the
large AS4 interval count from dominating. ADVIO uses sequence-balanced sampling
when native sequence lengths would otherwise dominate. The realized epoch-zero
distributions are written to `outputs/audits/sampler_balance_report.csv`.

The independent units for inference remain complete ADVIO sequences and
PerfLoc collection runs/devices or predefined non-overlapping intervals. Native
events, overlapping horizons, adjacent anchors, and all-pairs are correlated.
Lag 1--8 residual correlations are diagnostics only and never modify labels.

## Lazy datasets and batch contract

The CPU-capable datasets are:

- `ADVIOEventSequenceDataset`;
- `ADVIOMultiHorizonDataset`;
- `PerfLocSparseAnchorDataset`.

They retain only a small LRU cache of requested canonical IMU tables. A sample
materializes source slices on demand. The collator pads both event history and
the variable-length IMU interval and returns six-channel `imu_values`, a
per-channel `imu_mask`, `event_history_mask`, barometer features, actual event
times, fixed physics increments/sums, target and availability masks,
missing-modality mask, sample weight, quality flags, and identity metadata.

Core IMU+barometer loading rejects missing pressure. An explicit non-core mode
can return OnePlus as IMU-only with the pressure-missing mask set.

## Reproducible Phase 5 commands

Run from the repository root in the project environment:

```bash
.venv/bin/python scripts/build_event_indices.py
.venv/bin/python scripts/build_splits.py
.venv/bin/python scripts/smoke_test_dataloader.py
.venv/bin/pytest -q
```

Phase 5 uses CPU only. Index construction and deterministic physics use no
random seed. Sampler audits and the smoke test use one development seed,
`20260728`; single-seed outputs are engineering validation, not final paper
results.

## Post-Phase-9 decision and Phase 10A protocol amendment

Phase 9A completed the preregistered PerfLoc K=0/1/3/5 sparse-anchor
calibration gate. No main target-adapted method improved matched fixed physics,
and the best K=3 method improved only one of four held-out collection runs.
Accordingly:

- **Phase 9B = cancelled**;
- **Phase 9C = cancelled**;
- **cancellation reason = Phase 9A preregistered adaptation gate failed**;
- target-domain neural adapters and ADVIO+PerfLoc joint training are no longer
  authorized by this execution plan.

The replacement Phase 10A is ADVIO-only. It inherits
`splits/advio_grouped_cv.yaml` without modification. Its one-dimensional
height nodes occur only at native pressure-event timestamps. VIO may be
linearly interpolated to those timestamps; pressure is never upsampled.
Reference height is evaluation-only for outer test sequences and is absent
from the factor-graph solver API.

The main population is the 22 sequences with valid ARKit tracking. `advio-23`
is excluded from every main aggregate and retained only as an explicitly
labelled tracking-failure stress test. Candidate motion annotations remain QA
metadata, never ground truth.

Covariance and bias settings are fitted on the declared validation sequences
of each outer fold. Dynamic Phase 7 variance is experimental, bounded by a
positive floor and finite ceiling, and must be compared with static,
validation-calibrated, shuffled, and constant-mean covariance. It is not
factor-graph-qualified unless it beats all those controls at the complete
sequence level. Phase 10A must stop after its report and cannot automatically
start another phase.

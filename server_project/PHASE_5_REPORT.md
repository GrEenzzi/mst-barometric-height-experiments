# Phase 5 report: asynchronous samples, grouped splits, and leakage controls

## Outcome

**Phase 5 is complete. Acceptance recommendation: Pass; the Phase 4 project
decision remains Conditional Go. Phase 6 has not started.**

The phase produced native pressure-event indexes, ADVIO multi-scale supervision,
PerfLoc sparse anchor supervision, frozen grouped YAML splits, training-only
normalizers, balanced grouped samplers, three lazy asynchronous datasets, and
leakage tests. All execution used CPU.

Implementation commit: `201ec890e5959bb72b8a0acae5905b15352a4ccd`
(core implementation commit `09d2711`). The final report commit is recorded in
the repository history after report generation.

## Phase 4 findings carried into the protocol

- Shared targets are residuals from the fixed physical formula with
  `R_d=287.05`, `T0=288.15 K`, and `g=9.80665`. Phase 4 fitted `a,b` values are
  baseline parameters only and were not used to generate Phase 5 labels.
- Every event and horizon retains native elapsed time. Event-count horizons and
  time-duration horizons are separate tables.
- PerfLoc main evaluation is leave-one-complete-collection-run-out.
- The default PerfLoc sampler balances run/scenario/device instead of following
  the raw AS4/AS5 interval ratio.
- Residual correlations are measured and recorded; no event-level independence
  assumption is made.

## Generated index tables

All tables are under the configured persistent `processed_root/indexes/` and
contain indexes/metadata rather than copied sensor subsequences.

| Table | Rows | Columns | Size (bytes) | SHA-256 |
|---|---:|---:|---:|---|
| `baro_events.parquet` | 116,980 | 45 | 6,067,205 | `c5ece9d0c783e81cc8a9a4224320714fedecb73080ca77ab9937e49cb991a3d5` |
| `advio_event_horizons.parquet` | 14,063 | 15 | 435,850 | `452fb27667a10aff895be9ab9a204fcf746277365a09edf8030d541599a5067a` |
| `advio_time_horizons.parquet` | 13,741 | 17 | 492,883 | `8aaae830b8b27ff847f29d379691b476088aec303f51c186e9be821df2521489` |
| `perfloc_anchor_intervals.parquet` | 82,170 | 39 | 2,430,352 | `b628e2bf1876060a3c72b3606472ff680fa5bd2ec7eceb3609bb7a700fcb5826` |

Total index size is 9,426,290 bytes. Canonical source integrity passed before
and after construction: 186 files, 162,790,311 bytes, aggregate SHA-256
`295af7e1971092e1650ad44f7eeff3db290638adb1d1abca85396ee13747166a`.
No canonical sequence file changed.

### Native pressure events

| Dataset | Event rows | Training-valid increments | Event targets | Pressure anomalies | Valid adjacent residual pairs |
|---|---:|---:|---:|---:|---:|
| ADVIO | 3,602 | 3,579 | 3,579 | 0 | 3,556 |
| PerfLoc | 113,378 | 111,449 | 0 | 4 | 0 |

The index is one row per observed pressure sample and stores native `delta_t_s`,
raw/canonical time information, fixed physics, half-open source IMU indexes, and
quality flags. ADVIO has reference and fixed-physics residual targets. PerfLoc
event targets are intentionally unavailable. Explicit previous/current residual
pair fields prepare lag analysis without changing labels.

Nexus's four anomalous pressure observations remain raw and flagged. OnePlus
creates zero pressure events.

### ADVIO horizons

| Event horizon | Rows/valid | Median actual duration (s) | Actual range (s) |
|---:|---:|---:|---:|
| 1 | 3,579 / 3,579 | 1.120 | 0.975--1.121 |
| 2 | 3,556 / 3,556 | 2.241 | 1.983--2.241 |
| 4 | 3,510 / 3,510 | 4.481 | 3.999--4.482 |
| 8 | 3,418 / 3,418 | 8.962 | 8.030--8.964 |

This confirms that event-count horizons are not seconds. Time-duration indexes
for requested 2, 4, 8, and 16 s contain 3,556, 3,510, 3,418, and 3,257 valid
rows respectively. Their median actual durations are 2.241, 4.481, 8.962, and
16.804 s, and every row retains the matching error.

### PerfLoc sparse anchor families

| Scenario | Family | Metadata rows | Core barometer rows | Independent units |
|---|---|---:|---:|---:|
| AS4 | adjacent | 910 | 724 | 0 |
| AS4 | non-overlapping | 455 | 364 | 455 |
| AS4 | all valid pairs | 80,105 | 0 | 0 |
| AS5 | adjacent | 90 | 40 | 0 |
| AS5 | non-overlapping | 30 | 24 | 30 |
| AS5 | all valid pairs | 580 | 0 | 0 |

All 80,685 all-pairs memberships are descriptive/correlated only, have zero
sampling weight, and cannot enter the core DataLoader. They do not contain
sensor subsequences. Primary inference uses non-overlapping intervals;
adjacent intervals are sparse training candidates.

There are 16,434 OnePlus metadata interval rows across its two sequences. All
have `has_barometer=false` and zero core eligibility; pressure is neither filled,
interpolated, nor borrowed from another device.

## Frozen grouped splits

### ADVIO

Ordinary five-fold GroupKFold was rejected because one candidate test fold had
zero sequences with reference z range at least 3 m. The versioned deterministic
five-fold assignment keeps each complete sequence intact and places 2--3 such
sequences in every test fold.

| Fold | Test sequences | Valid events | Sequences with z range >=3 m | Sum z range (m) | Sum pressure range (Pa) |
|---|---:|---:|---:|---:|---:|
| 0 | 4 | 756 | 2 | 26.074 | 331.29 |
| 1 | 4 | 711 | 2 | 29.219 | 340.47 |
| 2 | 5 | 772 | 2 | 30.635 | 395.91 |
| 3 | 5 | 706 | 3 | 21.966 | 322.69 |
| 4 | 5 | 634 | 3 | 18.506 | 276.52 |

The next fold cyclically supplies validation and the remaining three supply
training. Candidate stairs/elevator/escalator counts were inspected only as QA
balance evidence and remain non-ground-truth.

### PerfLoc

The main four folds each test one complete collection run and reserve a second
complete run for validation. All devices, including OnePlus, inherit their run
role. Test-run core adjacent/non-overlapping counts are:

| Test run | Scenario | Device sequences (barometer) | Core adjacent | Core non-overlapping |
|---|---|---:|---:|---:|
| `as4-2017101603` | AS4 | 1 (1) | 181 | 91 |
| `as4-2017111601` | AS4 | 4 (3) | 543 | 273 |
| `as5-2017111702` | AS5 | 4 (3) | 30 | 18 |
| `as5-2017111703` | AS5 | 1 (1) | 10 | 6 |

The auxiliary paired-device protocol has eight folds across the two multi-phone
runs. It always uses a barometer-equipped validation device and is explicitly
not independent-route generalization. OnePlus test folds are metadata-only for
the core barometer task.

Cross-dataset YAML freezes five ADVIO-to-all-PerfLoc zero-shot mappings, four
PerfLoc source rotations evaluated over five ADVIO folds, and 20 joint
dense+sparse mappings. Zero-shot target statistics are never fitted.

## Normalization and sampling

Thirteen immutable normalizers were saved with training group lists and state
hashes: five ADVIO grouped-CV, four PerfLoc leave-one-run-out, and four PerfLoc
source rotations for zero-shot transfer. They fit six IMU channels, relative
log pressure, pressure derivative, and actual `delta_t`; none uses an absolute
pressure statistic or validation/test rows.

The sampler audit used the single development seed `20260728` and 4,000 draws.
In the audited PerfLoc training fold, uniform interval sampling produced
98.50% AS4 and 1.50% AS5. The recommended hierarchical sampler produced 50.675%
AS4 and 49.325% AS5, balanced the two available runs to the same proportions,
and split the multi-device AS4 run approximately equally among its three
barometer devices. ADVIO sequence-balanced sampling covered 15 training
sequences at 5.975%--7.275% each.

These are one-seed engineering audits only and are not paper results.

## Residual dependence audit

Mean lag correlations across frozen fold training aggregates are:

| Lag | ADVIO native event residual | PerfLoc adjacent-anchor residual |
|---:|---:|---:|
| 1 | 0.585 | -0.123 |
| 2 | 0.108 | -0.209 |
| 3 | -0.115 | -0.102 |
| 4 | -0.143 | 0.192 |
| 5 | -0.123 | 0.132 |
| 6 | -0.090 | -0.145 |
| 7 | -0.079 | -0.126 |
| 8 | -0.065 | 0.138 |

The ADVIO lag-1 value (fold range 0.562--0.611) is strong evidence against
treating native events as independent. PerfLoc estimates are less stable and
must be interpreted with only four runs. The audit contains per-ADVIO-sequence,
per-PerfLoc-device-sequence, per-PerfLoc-run, and training-fold aggregate rows.
It did not alter test labels.

## DataLoader smoke test

One ADVIO training fold and one PerfLoc leave-one-run-out training fold were
loaded on CPU. Each Dataset produced two batches of four:

| Dataset | Batches | Maximum event history observed | Maximum IMU rows observed | Channels | Target rows |
|---|---:|---:|---:|---:|---:|
| `ADVIOEventSequenceDataset` | 2 | 1 | 227 | 6 | 8/8 |
| `ADVIOMultiHorizonDataset` | 2 | 8 | 227 | 6 | 8/8 |
| `PerfLocSparseAnchorDataset` | 2 | 274 | 37 | 6 | 8/8 |

Padding, per-channel IMU masks, event-history masks, target masks, metadata, and
quality flags were present. All tensors were CPU tensors, and no OnePlus row
entered a core batch.

## Eligibility and special cases

- All 23 ADVIO sequences have dense-height eligibility. `advio-23` has 181
  valid events and may enter dense pressure/reference learning, but
  `eligible_for_vio_fusion_later=false` because ARKit tracking failed.
- Eight PerfLoc device sequences have barometers. Two OnePlus sequences are
  retained for missing-modality work and excluded from core pressure training.
- Nexus anomalies remain present and flagged; Phase 5 performs no repair.
- ADVIO candidate annotations never supply labels.
- No final model features, pseudo-labels, network, or model training were
  created.

## Verification

- Full test suite: **91 passed in 17.38 s**.
- Phase 5 leakage-specific suite: 18 tests passed after final index generation.
- Index, split, and smoke stderr logs: zero bytes.
- Split validation proves complete-group disjointness and horizon ownership.
- Normalizer tests prove validation/test mutations cannot change training state.
- Sampler tests prove split boundaries cannot be expanded by sampling.
- Canonical source hash before/after index construction is identical.
- Git worktree was clean before report generation and is clean after the report
  commit.

## Deliverables

Required versioned artifacts:

- `docs/EXPERIMENT_PROTOCOL.md`
- `docs/SPLIT_RATIONALE.md`
- `splits/advio_grouped_cv.yaml`
- `splits/perfloc_leave_one_run_out.yaml`
- `splits/perfloc_paired_leave_one_device_out.yaml`
- `splits/cross_dataset.yaml`
- Phase 5 source modules, scripts, and tests
- `PHASE_5_REPORT.md`

Required persistent generated artifacts were written under configured
`processed_root/indexes/`, `outputs/audits/`, and `outputs/reports/`, including
the four index Parquet files, split/sample/sampler/autocorrelation audits,
normalizer states, execution logs, configuration snapshot, smoke report, and a
copy of this report.

## Gate

Phase 5 meets its acceptance criteria. The leakage-free data layer is ready for
review under the existing **Conditional Go** decision. The remaining scientific
risks are unchanged: only four PerfLoc runs, sparse AS5 supervision, strong
within-sequence dependence, and dataset/device domain shift. Phase 6 must not
start until explicitly approved.

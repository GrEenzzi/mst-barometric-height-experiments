# Phase 6.5 Report: IMU and event-temporal contribution diagnostics

## Decision

Phase 6.5 finds **no fold-stable evidence that the current IMU interval branch or event GRU improves the ADVIO residual-mean model** under the frozen Phase 5 protocol.

- IMU criterion A: **not satisfied**.
- GRU criterion B: **not satisfied**.
- Recommended Phase 7 primary mean backbone: **Barometer MLP**.
- Required Phase 7 learned baseline: **Independent-event model**.
- Full TCN+GRU: retain as an auxiliary temporal backbone, not the default mean model.
- Phase 7 should still compare multiple backbones, but it must not claim stable IMU or GRU gains from the present results.

Phase 7 was not started. Every result below uses one seed (`260730`) per outer fold and is a diagnostic/screening result, not a final paper result.

## Fixed protocol and scope

The analysis reused without modification:

- the Phase 5 frozen ADVIO 5-fold grouped split;
- the same complete train/validation/test sequences in every fold;
- each fold's frozen train-only normalizer;
- fixed physical pressure-to-height increments;
- the Phase 6 event, event-count, and time-duration multi-horizon Huber objectives;
- validation-only checkpoint selection and early stopping;
- one seed per fold.

No split, target, physical calibration, or normalizer was refit. No test result selected a configuration. No variance/NLL, PerfLoc training, few-shot calibration, VIO fusion, three-seed/five-seed expansion, or Phase 7 work was performed.

## Implemented diagnostics

### IMU content interventions

The following models were compared:

1. Barometer MLP;
2. independent-event barometer+IMU model without event GRU;
3. Full causal IMU TCN + event GRU with real IMU;
4. Full with zero-valued IMU;
5. Full with IMU content shuffled within each sequence;
6. Full with IMU content shuffled across sequences inside the same partition;
7. IMU-only causal TCN+GRU.

Zero and shuffled Full models retain the same 50,833-parameter architecture. Only IMU values change. Target event order, labels, pressure/event features, `delta_t`, interval length, channel mask, horizon records, and sample count remain unchanged.

Shuffles are deterministic. Within-sequence shuffles never change source sequence. Cross-sequence shuffles use a different source sequence drawn only from the current train, validation, or test partition; data never cross those boundaries. Source content is retargeted to the original interval mask and length, so missingness and duration do not become treatment confounders. Train, validation, and test receive the same intervention rule.

### Structural ablations

The structural comparison includes:

- Barometer MLP;
- barometer features + causal GRU;
- independent-event IMU TCN + pooling with no event GRU;
- Full TCN+GRU;
- Full without sequence elapsed time;
- Full without causal rolling pressure statistics;
- Full without the IMU branch.

“Full without IMU” is exactly the barometer-features + causal-GRU architecture, so it is trained once and represented under both names in the structure CSV. The zero-IMU experiment is separate: it preserves the Full branch and parameter count, whereas structural removal reduces the model to 24,745 parameters.

Other parameter counts are 40,873 for IMU-only and 50,833 for real/zero/shuffled/no-feature Full variants.

## Causality and shortcut audit

Implementation and tests verify that:

- causal rolling pressure features are unchanged when a later pressure event is modified;
- sequence identity is not read by the elapsed-time feature constructor;
- the normalizer contains no absolute-pressure statistic and remains train-only;
- horizon targets and endpoint metadata are not model features;
- the event GRU starts from zero for every sequence and batch members do not share state;
- padded IMU values cannot affect valid outputs;
- zero/shuffled interventions preserve target masks, interval lengths, event order, timestamps, labels, and `delta_t`;
- cross-sequence IMU sources are a different allowed sequence in the same partition;
- the barometer+GRU model is invariant to IMU changes;
- the IMU-only model is invariant to event-feature changes.

All 35 new fold/variant prediction files were compared against the corresponding Phase 6 real-IMU event keys and labels. Every comparison matched exactly. Candidate stair/elevator/escalator intervals remain candidate/QA annotations and are used only for descriptive analysis.

## Limited validation-only configuration diagnostic

Four Full configurations were considered on outer fold 0: the Phase 6 baseline plus compact, wide, and dropout-0.15 variants. The three new diagnostics used `--skip-test`; their run summaries confirm that the test split was not loaded.

| Configuration | Parameters | Best validation composite | Change vs baseline |
|---|---:|---:|---:|
| Phase 6 baseline | 50,833 | 0.019381 | reference |
| Compact | 27,753 | 0.019442 | -0.31% |
| Wide | 108,241 | 0.019077 | +1.57% |
| Dropout 0.15 | 50,833 | 0.018904 | +2.46% |

The predeclared “clear improvement” threshold was 5%. No configuration reached it, so no validation-selected configuration was rerun across five folds. The diagnostic used 4 configurations, below the limit of 12.

## Training completion

Phase 6.5 completed 35/35 new runs: 5 folds x 7 new variants x 1 seed. Phase 6 results for Barometer MLP, Independent-event, and real-IMU Full were reused because their split, normalizer, loss, seed, and training protocol are identical.

All new runs contain config snapshots, split and normalizer hashes, provenance, seed, best/last checkpoints, validation history, predictions, and stdout/stderr. All screening stderr files are empty. No run produced NaN, OOM, or an incomplete artifact set.

## Main results

The following values average macro-sequence metrics over the five outer folds.

### IMU causal-utility comparison

| Model | Event RMSE (m) | Multi-horizon RMSE (m) | Mean abs. accumulated drift (m) | Corrected lag-1 autocorrelation |
|---|---:|---:|---:|---:|
| Barometer MLP | 0.0950 | **0.2299** | **0.5764** | **0.4415** |
| Independent event | 0.0948 | 0.2315 | 0.6076 | 0.4571 |
| Full, real IMU | **0.0934** | 0.2347 | 0.6880 | 0.4700 |
| Full, zero IMU | 0.0947 | 0.2384 | 0.8819 | 0.4598 |
| Full, within-sequence shuffled IMU | 0.0958 | 0.2559 | 1.0642 | 0.4794 |
| Full, across-sequence shuffled IMU | 0.0967 | 0.2576 | 1.0636 | 0.4932 |
| IMU only | 0.1023 | 0.2725 | 0.8096 | 0.5464 |

Real IMU is better on mean magnitude than zero IMU (0.2347 vs 0.2384 m), but only in 2/5 folds. It improves accumulated drift over zero IMU in only 2/5 folds. At complete-sequence event RMSE level it beats zero IMU in 16/23 sequences, which is not enough to overcome the fold instability.

Real IMU beats both shuffled treatments on multi-horizon RMSE in 5/5 folds and beats them at sequence event RMSE in 18/23 and 20/23 sequences, respectively. This shows that destroying temporal correspondence is harmful. It does **not** establish a robust positive IMU contribution because zero IMU is better than real IMU in 3/5 folds, and IMU-only is worse than fixed physics and all learned pressure models.

Therefore criterion A is not satisfied:

| IMU condition | Folds satisfied |
|---|---:|
| Real better than zero, multi-horizon | 2/5 |
| Real better than within-sequence shuffle, multi-horizon | 5/5 |
| Real better than across-sequence shuffle, multi-horizon | 5/5 |
| Real better than zero, accumulated drift | 2/5 |

### GRU and structure comparison

| Model | Event RMSE (m) | Multi-horizon RMSE (m) | Accumulated drift (m) | H=8 RMSE (m) | 16 s RMSE (m) |
|---|---:|---:|---:|---:|---:|
| Barometer MLP | 0.0950 | **0.2299** | 0.5764 | **0.2975** | 0.3597 |
| Barometer + GRU | 0.0953 | 0.2300 | **0.5720** | 0.2979 | **0.3547** |
| Independent event | 0.0948 | 0.2315 | 0.6076 | 0.3006 | 0.3657 |
| Full TCN+GRU | **0.0934** | 0.2347 | 0.6880 | 0.3050 | 0.3866 |
| Full without rolling pressure | 0.0946 | 0.2393 | 0.8212 | 0.3108 | 0.3951 |
| Full without elapsed time | 0.0943 | 0.2449 | 0.8440 | 0.3209 | 0.4191 |

Full beats Independent-event on mean multi-horizon RMSE in 2/5 folds, accumulated drift in 1/5, H=8 in 2/5, and 16 s in 1/5. Barometer+GRU is essentially tied with Barometer MLP for multi-horizon RMSE and wins only 2/5 folds; its small average drift/16-second advantage is not fold-stable.

Criterion B is not satisfied. The GRU does not provide a consistent long-horizon or drift benefit.

Removing elapsed time worsens the Full mean multi-horizon RMSE from 0.2347 to 0.2449 m; removing rolling statistics worsens it to 0.2393 m. These causal pressure-context features are helpful on average and are not the explanation for Full underperforming Barometer MLP. Their gains are still fold-dependent and do not override the backbone decision.

## Why Full is below Barometer MLP

The evidence supports the following interpretation:

1. Full has the best native-event RMSE (0.0934 m), but its small event corrections retain more lag-1 correlation and accumulate more drift than Barometer MLP.
2. The aligned IMU representation is better than deliberately misaligned IMU, so temporal correspondence contains some signal.
3. Zero IMU matches or beats real IMU in 3/5 folds, showing that the current TCN features do not extract that signal robustly across held-out sequence groups.
4. IMU-only performance is poor, so IMU cannot presently carry the residual target independently.
5. Adding a GRU to barometer features gives essentially no aggregate multi-horizon benefit, while adding it to the barometer+IMU representation is worse than Independent-event at long horizons.
6. Full's corrected lag-1 autocorrelation is 0.4700, compared with 0.4415 for Barometer MLP and 0.4571 for Independent-event. The temporal encoder has not removed the slow residual structure and can compound small signed errors.

The current failure is therefore most consistent with heterogeneous/weak IMU residual information plus temporal accumulation sensitivity, rather than leakage, missing multi-horizon supervision, or a simple model-width/dropout problem.

## Sequence and candidate-interval analysis

The sequence table contains 2,277 rows: 23 held-out sequences x 11 models x 9 metric/horizon entries. It includes native-event, H=1/2/4/8, and 2/4/8/16-second metrics; terminal signed/absolute error; accumulated drift; bias; corrected lag-1 correlation; real event `delta_t`; physical-height magnitude; acceleration/gyroscope magnitude statistics; dense-reference vertical range; duration; and candidate stair/elevator/escalator counts and durations.

The Full-minus-Barometer event-RMSE gain has modest descriptive association with acceleration magnitude mean (Pearson 0.421), gyroscope magnitude standard deviation (0.404), and reference vertical range (Spearman 0.369). Sequences containing candidate stair/elevator/escalator intervals show slightly larger mean event-RMSE gains than sequences without them. However, only 5, 3, and 4 sequences contain those candidate types, respectively, and the intervals are non-formal QA annotations. These observations are hypotheses for future analysis, not ground-truth mode results or evidence of classification performance.

## Phase 7 backbone recommendation

If the user authorizes Phase 7:

1. use **Barometer MLP** as the primary residual-mean backbone;
2. retain **Independent-event** as the principal learned baseline;
3. retain **Full TCN+GRU** only as an auxiliary temporal backbone;
4. compare multiple backbones when adding uncertainty, because uncertainty results should not be conflated with a weaker mean model;
5. do not state that IMU or GRU gives stable gains unless a later pre-registered multi-seed study establishes it.

This recommendation follows the specified fallback rule because both IMU criterion A and GRU criterion B fail.

## Outputs and verification

Generated artifacts include:

- `outputs/metrics/phase6_5_imu_ablation.csv`;
- `outputs/metrics/phase6_5_structure_ablation.csv`;
- `outputs/metrics/phase6_5_sequence_analysis.csv`;
- validation diagnostics, gain correlations, decision JSON, and residual autocorrelation CSVs;
- `outputs/predictions/phase6_5/`;
- six figures in `outputs/figures/phase6_5/`;
- this root report and its output-report mirror.

Final full-suite result: **112 passed in 7.04 s**.

The repository will be committed with a clean worktree. Phase 6.5 is complete and stops here pending user confirmation; Phase 7 was not entered.


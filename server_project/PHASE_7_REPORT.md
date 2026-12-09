# Phase 7 Report: Heteroscedastic Uncertainty and Long-Horizon Calibration

## Decision

**Conditional Go.** Phase 8 may proceed with the frozen Barometer MLP mean as
the primary learned model. Dynamic variance is useful for ranking risky events,
but it is **not qualified for direct use as a factor-graph covariance**: the
pre-registered three-seed gate failed, and long-horizon coverage collapsed in
at least one test fold for every learned backbone.

Phase 8 should use:

- primary mean: frozen Phase 6 Barometer MLP;
- primary probabilistic diagnostic: Barometer MLP heteroscedastic event variance
  with validation-only scalar calibration;
- long intervals: report both independent-sum and direct-horizon variance with
  validation-only horizon-specific calibration;
- safety fallback: validation-calibrated fixed variance;
- learned baselines: Independent-event, then Full TCN+GRU as an auxiliary
  temporal model only.

No Phase 8 work was started.

## Frozen protocol and leakage controls

- Frozen split: `splits/advio_grouped_cv.yaml`, SHA-256
  `2f4413579815f4a5ed3769a98ff0df63d561246c38cb430b5ba8d343fb466012`.
- Five outer folds, complete train/validation/test sequences, seed `260730`.
- Phase 5 fold normalizers and Phase 6 fixed-physics residual targets were reused.
- PerfLoc was not used for training, selection, or calibration.
- Mean checkpoints were frozen during the selected uncertainty training strategy.
- Event variance is in m² and is `softplus(s_clipped) + sigma_min²`, with
  configurable `sigma_min=0.01 m` and finite bounds `[-12, 8]` on the
  unconstrained value.
- Global and horizon-specific variance scales were fitted only from each fold's
  validation sequences with Gaussian NLL as the pre-registered objective.
- Test labels were not accepted by trainer or calibration APIs.
- Direct horizon heads pool only representations in `[start, end)` and never
  read events after the horizon endpoint.
- Sequence identifiers, targets, horizon targets, and future pressure are not
  model inputs.
- Full-zero-IMU preserves event order, masks, interval lengths, and `delta_t`;
  only IMU values are zeroed.

The implementation was captured in commit `ab8e451`. Long-running jobs started
from base commit `ffdfd08` with this code present as an unchanged working-tree
patch. Each run provenance records both facts instead of rewriting the temporal
history. Final calibration artifacts name `ab8e451` as the fitting code commit.

## Compute protocol

### Smoke

- 1 fold, 1 seed, 2 epochs, at most 2 train batches and 1 validation batch.
- Verified CUDA forward/backward, NLL, positive variance, direct horizon head,
  test prediction materialization, and checkpoint resume.
- Smoke results are not formal results.

### Validation-only strategy screen

One representative fold (`advio_outer_0`) compared joint-from-scratch,
frozen-mean, and staged fine-tuning for all three learned backbones. The test
split was not loaded (`--skip-test`).

| Backbone | Strategy | Validation composite | Mean RMSE before (m) | Mean RMSE after (m) | Selected |
|---|---:|---:|---:|---:|---:|
| Barometer MLP | frozen mean | -2.242 | 0.09645 | 0.09645 | yes |
| Barometer MLP | joint scratch | -2.062 | 0.11765 | 0.09322 | no |
| Barometer MLP | staged | -2.217 | 0.09645 | 0.09646 | no |
| Independent-event | frozen mean | -2.331 | 0.09042 | 0.09042 | yes |
| Independent-event | joint scratch | -2.618 | 0.15554 | 0.09187 | no: 1.59% worse than frozen mean |
| Independent-event | staged | -2.331 | 0.09042 | 0.09042 | no additional gain |
| Full TCN+GRU | frozen mean | -2.428 | 0.09005 | 0.09005 | yes |
| Full TCN+GRU | joint scratch | -2.464 | 0.21749 | 0.09081 | no: auxiliary model and less isolated variance test |
| Full TCN+GRU | staged | -2.428 | 0.09005 | 0.09005 | no additional gain |

Frozen mean was selected before the five-fold test evaluation. This preserves
the Phase 6.5 model decision and makes changes attributable to variance heads.

### Formal screening

- 5 folds, 1 seed per fold.
- 35 completed runs: 3 backbones × 2 variance types × 5 folds, plus
  Full-zero-IMU heteroscedastic × 5 folds.
- 70 event prediction files and 70 horizon prediction files for validation/test.
- No three-seed or five-seed experiment was run.
- Results are screening results, not final-paper five-seed estimates.

## Event-level results

Sequence-macro averages are shown. Calibration is validation-only global
variance scaling. Fixed variance has constant uncertainty, so Spearman is zero
and AUROC is 0.5 by construction.

| Backbone | Variance | RMSE (m) | NLL | CRPS (m) | Cov. 68% | Cov. 95% | ENCE | Spearman | High-error AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Barometer MLP | fixed, calibrated | 0.0950 | -0.772 | — | 0.839 | 0.929 | 0.668 | 0.000 | 0.500 |
| Barometer MLP | hetero, uncalibrated | 0.0950 | -0.862 | — | 0.855 | 0.949 | 0.582 | 0.231 | 0.706 |
| Barometer MLP | hetero, calibrated | 0.0950 | -0.954 | 0.0464 | 0.826 | 0.937 | 0.545 | 0.231 | 0.706 |
| Independent-event | fixed, calibrated | 0.0948 | -0.785 | — | 0.830 | 0.930 | 0.637 | 0.000 | 0.500 |
| Independent-event | hetero, calibrated | 0.0948 | -0.970 | 0.0476 | 0.810 | 0.923 | 0.499 | 0.235 | 0.738 |
| Full TCN+GRU | fixed, calibrated | 0.0934 | -0.791 | — | 0.828 | 0.928 | 0.630 | 0.000 | 0.500 |
| Full TCN+GRU | hetero, calibrated | 0.0934 | **-1.001** | 0.0466 | 0.813 | 0.930 | 0.519 | **0.282** | **0.779** |
| Full zero-IMU | hetero, calibrated | 0.0981 | -0.817 | 0.0503 | 0.804 | 0.914 | 0.575 | 0.141 | 0.700 |

The 68% intervals are too wide while the 95% intervals are slightly too narrow,
which is inconsistent with a perfectly calibrated Gaussian and points to tail
shape/model mismatch. Validation NLL scaling improves average NLL but does not
guarantee closer nominal coverage because coverage was not its fitting objective.

Heteroscedastic NLL beat fixed variance in:

- Barometer MLP: 2/5 folds;
- Independent-event: 3/5 folds;
- Full TCN+GRU: 4/5 folds.

All dynamic models beat constant uncertainty for high-error AUROC in 5/5 folds.
Thus input-dependent uncertainty has useful ranking information, but only Full
meets the NLL fold-count condition, and Full fails the long-horizon condition.

## Mean accuracy and backbone choice

Event RMSE is numerically lowest for Full (`0.0934 m`), followed by Independent
(`0.0948 m`) and Barometer MLP (`0.0950 m`). This does not overturn Phase 6.5:
the all-horizon sequence-macro RMSE remains best for Barometer MLP.

| Backbone | Macro multi-horizon RMSE (m) |
|---|---:|
| Barometer MLP | **0.2299** |
| Independent-event | 0.2315 |
| Full TCN+GRU | 0.2347 |
| Full zero-IMU | 0.2709 |

Fixed physics event RMSE is `0.1022 m`; train-only scale+drift calibrated physics
is `0.0993 m`. The learned means improve event RMSE without using test-sequence
calibration.

## Long-horizon variance

For Barometer MLP, validation-calibrated sequence-macro coverage is:

| Horizon | Independent sum 95% | Direct head 95% |
|---|---:|---:|
| H=1 | 0.937 | 0.941 |
| H=2 | 0.937 | 0.939 |
| H=4 | 0.922 | 0.930 |
| H=8 | 0.915 | 0.918 |
| tau=2 s | 0.937 | 0.939 |
| tau=4 s | 0.922 | 0.930 |
| tau=8 s | 0.915 | 0.918 |
| tau=16 s | 0.906 | 0.908 |

The independent sum does not uniformly underestimate variance before
calibration; its uncalibrated long-horizon coverage is often conservative.
However, the residual correlation makes a single event-level scale insufficient:
coverage becomes fold- and horizon-dependent. Examples include Barometer MLP
tau=16 coverage `0.795` in fold 1 and Full tau=16 coverage `0.651` in fold 4
after horizon-specific calibration.

On the two longest horizons, the direct calibrated head improves average NLL
relative to calibrated independent sums:

- Barometer MLP: `0.289` vs `0.352`;
- Independent-event: `0.456` vs `0.560`;
- Full: `0.584` vs `0.663`.

Direct heads and horizon-specific scales are therefore useful, but neither
delivers stable nominal coverage in every fold. They are required diagnostics,
not yet a production covariance solution.

## IMU contribution to uncertainty

Full-real versus Full-zero-IMU after validation-only calibration:

| Input | Event NLL | Cov. 95% | Spearman | AUROC | ENCE |
|---|---:|---:|---:|---:|---:|
| Real IMU | -1.001 | 0.930 | 0.282 | 0.779 | 0.519 |
| Zero IMU | -0.817 | 0.914 | 0.141 | 0.700 | 0.575 |

Real IMU is consistently better for uncertainty ranking in this diagnostic.
This is suggestive evidence that motion context helps variance prediction, but
it is not a claim of stable mean benefit: zeroing IMU also changes the frozen
Full mean path, and Phase 6.5 did not establish generalized IMU mean gains.

## Risk and quality analysis

For the Barometer MLP heteroscedastic model, rejecting the highest predicted
uncertainty reduces mean retained event RMSE:

| Rejected | Retained RMSE (m) |
|---|---:|
| 0% | 0.0954 |
| 5% | 0.0904 |
| 10% | 0.0871 |
| 20% | 0.0863 |

The canonical ADVIO event index contains no event with
`pressure_anomaly_flag=true` and no non-`ok` pressure quality flag, so this
phase cannot validate pressure-anomaly detection on ADVIO. The model assigns
higher variance to large physical changes (`0.0267 m²`) than normal events
(`0.0080 m²`), and somewhat higher variance to large `delta_t` (`0.0116 m²`)
and high-IMU-motion events (`0.0108 m²`).

ADVIO-23 contributes 181 test events across the cross-validation predictions.
It has event RMSE `0.0531 m` and 95% coverage `0.967`; it remains eligible for
the pressure-height study. Its invalid ARKit tracking was not used.

## Pre-registered three-seed gate

| Backbone | NLL improved folds | 95% closer folds | AUROC improved folds | Mean within 1% | Long horizon stable | Triggered |
|---|---:|---:|---:|---:|---:|---:|
| Barometer MLP | 2/5 | 4/5 | 5/5 | yes | no | no |
| Independent-event | 3/5 | 1/5 | 5/5 | yes | no | no |
| Full TCN+GRU | 4/5 | 3/5 | 5/5 | yes | no | no |

No candidate passed all conditions. **No three-seed run was triggered.** No
five-seed run is permitted in Phase 7.

## Factor-graph pre-registration gate

Dynamic variance is **not qualified** for Phase 10 because:

1. 95% coverage is not stable across long horizons and folds;
2. uncertainty-error correlations are positive but modest;
3. high-error AUROC is useful, but does not compensate for long-horizon
   overconfidence;
4. shuffled/constant controls are worse for ranking, yet fixed variance remains
   a necessary safety fallback;
5. three-seed reproducibility was not triggered under the pre-registered rule.

A later factor-graph phase must not consume the current event variance as a
trusted covariance without a new calibration/reliability gate.

## Outputs

- `outputs/metrics/phase7_uncertainty_cv.csv`: 10,674 rows.
- `outputs/metrics/phase7_calibration.csv`: 685 validation-only calibration rows.
- `outputs/metrics/phase7_risk_coverage.csv`: 644 rows.
- `outputs/metrics/phase7_strategy_screen.csv`: 9 validation-only strategy rows.
- `outputs/predictions/phase7/`: uncalibrated and calibrated event/horizon predictions.
- `outputs/figures/phase7/`: coverage, risk-coverage, horizon coverage, and
  uncertainty-error figures.
- `outputs/checkpoints/phase7/`: checkpoints, logs, configuration snapshots,
  provenance, validation histories, and run summaries.

## Verification

- Phase 7 directed suite plus affected Phase 6 tests: 23 passed.
- Full repository test suite: **125 passed in 6.42 s**.
- No invalid variance was found in screening logs.
- 35/35 formal screening run summaries are present.
- 70/70 event-role and 70/70 horizon-role formal prediction files are present.
- Calibration rows contain only `fit_split_role=validation`, the frozen split
  hash, validation sequence lists, and fitting code commit.

## Answers required by Phase 7

1. **Best mean:** Barometer MLP for the registered multi-horizon objective;
   Full has the lowest event-only RMSE.
2. **Best uncertainty:** Full at event level; Barometer MLP is more reliable for
   the primary multi-horizon study.
3. **Heteroscedastic better than fixed:** useful on average and for ranking, but
   not fold-stable for the primary Barometer MLP.
4. **Coverage:** uncalibrated 95% coverage is near nominal; NLL calibration
   narrows intervals and reveals non-Gaussian tail mismatch.
5. **Independent long-horizon variance:** not uniformly low, but a single
   event-scale model is inadequate because errors are correlated and fold-specific.
6. **Horizon calibration/direct head:** necessary for analysis and improves
   some long-horizon NLL, but does not fully solve coverage.
7. **IMU for uncertainty:** suggestive positive contribution; not a stable mean
   contribution claim.
8. **Factor-graph qualification:** no.
9. **Phase 8 model:** frozen Barometer MLP mean, heteroscedastic variance as a
   calibrated diagnostic, direct/horizon-calibrated long variance, and fixed
   variance fallback; keep Independent and Full as baselines.
10. **Three-seed trigger:** no.

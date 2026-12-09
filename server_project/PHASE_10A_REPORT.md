# Phase 10A Report: ADVIO-only Height Factor Fusion

## Verdict

**Go.** Phase 10A completed and no later phase was started. Phase 9B and Phase 9C remain cancelled because the Phase 9A preregistered adaptation gate failed.

The main table contains 22 complete ADVIO sequences with valid ARKit tracking. `advio-23` is excluded from every main aggregate and evaluated only as a forced raw-tracking stress test.

## Main sequence-level result

- VIO-only macro vertical ATE: **1.1567 m**; endpoint error: 1.9538 m.
- Numerically best auxiliary comparison: **full_static**, macro vertical ATE **0.7414 m** (-35.90% versus VIO-only), better on 17/22 complete sequences. `full_static` was preregistered as auxiliary and is not promoted to the main contribution.
- Primary supported fusion result, fixed-physics/static: 0.7763 m (-32.89% versus VIO-only), better on 18/22 sequences; endpoint error 1.1374 m.
- Barometer MLP/static fusion: 0.7796 m (+0.43% versus fixed-physics/static).

## Covariance conclusion

- Dynamic calibrated: 0.8777 m.
- Shuffled dynamic covariance: 0.7834 m.
- Constant covariance with validation dynamic mean: 0.7690 m.
- Dynamic covariance is **not qualified**. It is not the default covariance and is not claimed as factor-graph-ready unless it beats static, shuffled, and constant controls.
- Every variance has floor `0.0025` m2 and ceiling `4.0` m2. Raw, calibrated, clipped variance, information weight, and clipping reason are stored per event.

## Protocol and safety audit

VIO was interpolated only to native barometer timestamps; pressure was never upsampled. The factor solver accepts no reference trajectory. VIO covariance, static barometer covariance, and dynamic calibration provenance use only each outer fold's validation sequences. Test reference is held in a separate evaluation-only structure and is first consumed by the metric call after optimization. Candidate mode annotations are unused.

Huber IRLS and raw weighted least squares are both retained. For fixed-physics/static, robust ATE is 0.7763 m versus 0.7868 m without Huber. Anomaly-included/excluded sensitivity is explicit; ADVIO contains no flagged pressure anomalies in the evaluated native-event intervals, so those two policies coincide. The `advio-23` stress VIO-only ATE is 4670.624 m; forced inclusion would make the aggregate scientifically meaningless, so it cannot influence the main verdict.

Source-fold disagreement covariance was not run: the frozen ADVIO artifacts contain one out-of-fold source prediction per test sequence, not five aligned member predictions at every test event. The protocol permits this comparison only where an existing ensemble is available and does not authorize new target-evaluated model fitting.

## Decision answers

1. A majority-sequence fusion improvement is **present**.
2. Stable fixed-physics fusion value is **present**.
3. The Barometer MLP mean is **not better** than fixed-physics fusion under matched validation-static covariance.
4. Phase 7 dynamic covariance is **not supported** by static/shuffled/constant controls.
5. `advio-23` remains a tracking-failure stress test and does not alter the main conclusion.

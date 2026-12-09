# Phase 4 Feasibility Gate

Date: 2026-07-28
Decision: Conditional Go
Scope: Physical barometric height feasibility only; no neural training

## Executive conclusion

The project should continue to Phase 5 and, if Phase 5 freezes balanced leakage-free groups, to Phase 6. The decision is Conditional Go rather than unconditional Go because the data are informative but uneven: only 12 of 23 ADVIO sequences contain at least 3 m of vertical range, PerfLoc AS5 has only two independent collection runs, and calibration parameters do not transfer reliably across datasets.

The fixed physical model has the correct direction on meaningful height changes, but simple calibration does not remove all error and can worsen long-horizon or cross-dataset performance. This leaves a scientifically useful residual-learning problem while ruling out a single globally calibrated pressure model as an adequate universal solution.

## Evidence snapshot

- ADVIO meaningful-direction accuracy at |Δh_ref| ≥ 0.25 m: 92.7% at H=1 and 93.2% at H=8.
- PerfLoc meaningful-direction accuracy on non-overlapping intervals: 92.4%.
- ADVIO fixed log-pressure: H=1 MAE 0.0686 m; H=8 MAE 0.2658 m; terminal absolute error 0.6245 m.
- PerfLoc fixed raw non-overlapping MAE: AS4 0.2656 m; AS5 0.3025 m.
- Best fixed AS4 non-overlapping filter: causal 2 s moving average, MAE 0.2245 m.
- AS5 raw MAE 95% collection-run cluster CI: [0.2645, 0.3152] m, with only two independent runs.
- Diagnostic global scale: ADVIO a=0.8629 versus PerfLoc a=1.0243.
- Diagnostic drift: ADVIO b=-0.00133 m/s versus PerfLoc b=+0.01069 m/s.
- Cross-dataset calibration is unsafe: ADVIO-trained scale increases AS5 MAE from 0.3025 m to 0.6646 m.
- Processed input tree remained byte-identical.

## Answers to the ten feasibility questions

### 1. Is the fixed physical model directionally correct?

Yes for meaningful vertical changes.

The required literal nonzero direction metric is lower on ADVIO because dense-reference differences near zero have unstable sign: pooled accuracy is 47.6% at H=1 and 57.1% at H=8. This should not be hidden. At the prespecified QA sensitivity |Δh_ref| ≥ 0.25 m, accuracy rises to 92.7% and 93.2%. PerfLoc rises from 82.5% over all nonzero non-overlapping intervals to 92.4% over meaningful intervals. This supports correct physical direction without converting the threshold into an event label.

### 2. What is the best training-only global calibration error?

There is no single winner across horizons.

- ADVIO five-fold out-of-fold scale+drift H=1 MAE is 0.0664 m, slightly better than fixed 0.0686 m.
- The same calibration worsens H=8 from 0.2658 m to 0.2769 m and terminal error from 0.6245 m to 1.1872 m.
- PerfLoc leave-one-run-out AS4 run-mean MAE is 0.2366 m for scale and 0.2433 m for scale+drift.
- PerfLoc leave-one-run-out AS5 run-mean MAE is 0.2905 m for scale and 0.2521 m for scale+drift, but the independent-run count is only two.

A short-horizon fit cannot be claimed as a long-horizon solution.

### 3. Do ADVIO and PerfLoc need different scale or drift parameters?

Yes.

ADVIO diagnostics give a about 0.863 and b about -0.00133 m/s. PerfLoc gives a about 1.026 and b about +0.01069 m/s. Opposite drift signs and a roughly 19% scale separation are strong evidence of dataset/domain dependence. These all-data fits describe parameter shift; they are not test results.

### 4. Is there clear cross-device variation?

Yes.

AS4 raw non-overlapping MAE ranges from 0.1638 m on Pixel to 0.3534 m on LGE. AS5 ranges from 0.2121 m on Samsung to 0.3958 m on Nexus. Paired leave-one-device-out does not consistently improve over fixed physics, so the difference cannot be solved by a single same-route device calibration.

### 5. Is there clear time-varying residual?

Not as a simple universal linear trend.

Signed residual correlation with elapsed time is weak on both datasets. However, terminal/accumulated ADVIO error is much larger than local event error, and fitted drift has opposite signs across datasets. The evidence supports sequence- and domain-dependent drift structure, not one universal b.

### 6. Could IMU provide additional explanatory information?

Plausibly, but this phase does not prove it.

Simple IMU magnitude statistics have weak correlation with signed residual. Their association with absolute error is more visible, including r=-0.276 for ADVIO acceleration-magnitude variability and r=-0.244 for PerfLoc mean magnitude. Together with known motion-dependent pressure disturbances, this justifies testing IMU-conditioned residuals in Phase 6. It does not justify claiming improvement before grouped evaluation.

### 7. Is heteroscedastic modelling warranted?

Yes.

ADVIO absolute error correlates with vertical displacement magnitude at r=0.532 and pressure timing jitter at r=0.204. PerfLoc has device, sampling-rate, and timing-jitter error differences. Error variance is therefore not constant across the observed conditions. A heteroscedastic or uncertainty-aware model is justified, provided calibration is assessed honestly.

### 8. Are ADVIO and PerfLoc suitable for a joint study?

Yes, with domain-aware evaluation.

Both have valid nonzero height supervision and useful pressure signals. They should not be pooled under one learned scale or one drift rate. ADVIO supplies dense sequence supervision; PerfLoc supplies sparse device/run supervision. The joint study should treat dataset and device shift as a research question and retain explicit cross-dataset tests.

### 9. What must be excluded, downweighted, or isolated?

- OnePlus: exclude from core barometer training and height evaluation; retain for IMU-only/missing-modality extensions.
- ADVIO-23: retain for pressure/reference and height QA; exclude ARKit/VIO from normal fusion; its small 0.363 m vertical range means it should not carry substantial-vertical evidence.
- Eleven ADVIO sequences below 1 m vertical range: retain for closure/drift, but do not let them dominate vertical-event balance.
- Nexus anomaly intervals: keep in primary raw evaluation with flags; use exclusion only as sensitivity. Do not repair the raw values.
- PerfLoc all-pairs: descriptive multiscale analysis only; never independent test samples or calibration observations.
- ADVIO candidate events: not ground truth until human review.
- AS5: retain, but report collection-run counts and uncertainty every time because only two independent runs exist.

### 10. Should the project continue to Phase 5 and Phase 6?

Yes, conditionally.

Phase 5 should proceed only to construct and freeze grouped evaluation after explicitly checking vertical-motion balance. Phase 6 is recommended if those frozen groups preserve enough meaningful vertical motion and keep all calibration/normalization train-only.

## Gate criteria

| Criterion | Result | Status |
|---|---|---|
| Correct direction on meaningful vertical motion | About 92–93% on both datasets | Pass |
| Valid nonzero supervision on ADVIO and PerfLoc | 12 substantial-vertical ADVIO sequences; 388 core PerfLoc non-overlap intervals | Pass |
| Simple model leaves structured error | 0.22–0.30 m PerfLoc MAE; long-horizon ADVIO drift; device/domain effects | Pass |
| Error above a useful modelling margin | Yes empirically, but an official reference-noise floor is not yet frozen | Conditional |
| Cross-device/data residual structure | Strong scale and device differences | Pass |
| No unresolved unit/time-axis failure | Phase 3 canonical audit and Phase 4 integrity checks pass | Pass |
| Adequate independent AS5 evidence | Only two collection runs | Conditional |
| Balanced final folds | Not yet frozen by design | Conditional |

## Mandatory conditions for Phase 5

1. Inspect fold-level vertical content before freezing any split. Do not retain five folds if a test fold lacks meaningful vertical motion.
2. Allow four-fold, leave-one-sequence-out, or deterministic manually balanced grouped folds as previously approved.
3. Keep complete ADVIO sequence and complete PerfLoc collection_run inheritance; never randomize anchor intervals across groups.
4. Define primary vertical evaluation separately from low-vertical closure/drift evaluation.
5. Keep adjacent/non-overlapping PerfLoc intervals primary and all-pairs descriptive.
6. Preserve real pressure delta_t and native pressure timestamps.
7. Fit calibration and normalization on training groups only.
8. Keep AS5 uncertainty clustered by collection run.
9. Quantify or document the expected reference/anchor noise floor before claiming a model has reached it.
10. Do not promote candidate ADVIO modes to ground truth.

## Final gate

Conditional Go to Phase 5. Phase 5 was not started. No authorization is inferred for Phase 6 until Phase 5 is reviewed and accepted.

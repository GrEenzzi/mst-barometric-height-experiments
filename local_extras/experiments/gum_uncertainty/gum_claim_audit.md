# Final GUM claim audit

This audit applies to the frozen numerical artifacts in this directory and to
`measurement_submission_v5`. The uncertainty protocol was locked before outer
sensor propagation with SHA-256
`4dcc99ed6a660afdd9646e4f151c7e035affc7e3dd16b3503928180c6a3f0df7`.
The convergence execution amendment changes no scientific assumption and is
separately hashed.

## 1. What exactly is the measurand?

The measurand is the individual relative height
`Y_i = h(t_b,i) - h(t_a,i)` over a specified physical-time interval. The
reported uncertainty quantity is attached to the corresponding measured
quantity value produced by a frozen measurement function, not to an aggregate
RMSE, MAE, terminal error, or ATE.

## 2. What uncertainty components are included?

The included influence quantities are (i) fold-specific empirical short-term
pressure repeatability under inner-training low-motion conditions, with its
event-lag AR(1) correlation, and (ii) the fold-specific full 6x6 empirical
accelerometer/gyroscope residual covariance under those conditions. The fixed
hypsometric result includes the characterized pressure component. PPN-Affine
propagates both pressure and IMU components from raw sensor indications through
all 34 recomputed features, the archived normalizer, three fixed checkpoints,
their deterministic ensemble mean, and the fixed foldwise local beta.

## 3. What components are excluded?

Separate pressure quantization, timestamp accuracy, atmospheric effective-
temperature uncertainty, public-reference uncertainty, neural-parameter or
training-seed uncertainty, the configured sampling-policy descriptor, adopted
hypsometric constants, and model-derived predictive variance are excluded from
`u_in`. PerfLoc inputs are outside the primary ADVIO propagation.

## 4. Why are they excluded?

The hardware pressure step and sensor timing accuracy are not documented in a
dataset-tied form; adding a pressure rectangular term would also risk double
counting the empirical residual. No synchronized ambient-temperature
measurement or defensible temperature distribution is available. Public
reference quantity values lack propagation-ready uncertainty. Three training
seeds do not define a defensible probability distribution for neural
parameters. The sampling descriptor and adopted constants are configured
algorithmic values, while predictive variance is a factor-covariance proxy.

## 5. Which components are Type A or Type B?

None is formally labelled Type A or Type B. The pressure and IMU terms are
called empirical short-term repeatability components under inner-training
low-motion conditions because formal calibration repeatability conditions are
not demonstrated. No unsupported Type-B specification is introduced.

## 6. Is reference uncertainty included?

No. The public datasets do not supply uncertainty of their reference quantity
values in a form that supports propagation. Consequently the result is not a
complete traceable uncertainty budget.

## 7. Is atmospheric model-form uncertainty included?

No probability distribution is assigned. The fixed-model derivative and the
PPN frozen-path finite difference at `T0 +/- 1 K` are reported only as
atmospheric-model sensitivity in metres per kelvin.

## 8. Is neural parameter uncertainty included?

No. The same three archived checkpoints are deterministic parts of the frozen
ensemble measurement function. Their training variability remains a separate
algorithmic-repeatability issue.

## 9. Are assumptions derived from final-test references?

No. Low-motion selection and input-uncertainty parameters use only sensor data
from the relevant inner-training roles. Outer reference quantity values are
neither loaded by the propagation scripts nor used to select a distribution,
scale, correlation, source, or convergence window.

## 10. Is any final model choice changed by this study?

No. There is no retraining, checkpoint modification, architecture change,
feature change, split change, or change to beta, tau, `Dmax`, final metrics, or
model selection. The study is downstream analysis of the frozen measurement
functions.

## 11. Does the manuscript confuse RMSE confidence intervals with measurement uncertainty?

No. RMSE is identified as empirical error relative to available reference
values. Sequence-bootstrap intervals quantify sampling uncertainty of paired
aggregate performance estimates. `u_in` instead describes conditional
propagation for one measured relative-height value.

## 12. Does the manuscript call predictive variance GUM uncertainty?

No. It is consistently called a model-derived factor-covariance proxy and is
explicitly excluded from `u_in`.

## 13. Is the uncertainty analysis reproducible?

Yes within the archived dataset and model environment. The source audit,
fold-specific parameters, covariance matrices, exact checkpoint hashes,
deterministic seed, raw-level perturbation scripts, protocol hash, execution
amendment, per-window parquet outputs, summaries, and convergence tables are
stored together. The original 10,000-draw endpoint criterion and the extended
50,000-draw result are both preserved, including the endpoint convergence
failure.

## 14. Is the word “complete” used incorrectly?

No. The manuscript calls the result a **conditional input-propagated standard
uncertainty**, not a complete combined standard measurement uncertainty. Uses
of “complete” elsewhere refer only to complete sequences, complete matrices, or
complete lists and do not describe the uncertainty budget.

## Final claim decision

The defensible claim is conditional propagation of characterized sensor-input
components. It is not a complete GUM uncertainty budget and does not establish
metrological traceability. The finding that 16-s PPN-Affine median `u_in`
(0.1524 m) is below its frozen empirical RMSE (0.3741 m) is interpreted as
evidence that the characterized short-term input components do not explain the
entire empirical discrepancy. No input component is inflated to reconcile the
two quantities, and the existing scientific conclusion is unchanged.

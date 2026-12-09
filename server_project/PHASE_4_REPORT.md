# Phase 4 Report: Physical Barometric Height Baselines

Date: 2026-07-28
Status: Complete; stopped before Phase 5
Compute: CPU only
Feasibility decision: Conditional Go

## 1. Scope and provenance

Phase 4 evaluated deterministic barometric relative-height models on the Phase 3 canonical ADVIO and PerfLoc data. No neural network was trained, no pseudo-label was generated, no final cross-validation split was frozen, and no test sequence or test device was individually calibrated.

- Baseline runs: 1 deterministic run.
- Bootstrap uncertainty: 2,000 collection-run cluster resamples with one fixed seed, 20260728. Bootstrap randomness is used only for confidence intervals.
- Implementation commit used for the final run: 9f07f8440eabc3f4f361a492c6af45c04c040ebf.
- Phase 4 config SHA-256: 6f35e902d7a8c27485f99516a8b793012643554952b1691ad424c46ce3de8512.
- Processed input tree: 187 files, 162,790,356 bytes.
- Processed tree SHA-256 before and after: 3895ef4a0f1d1986d41f27523e43599dba23f2f7831ef06ecf25632655f85e7b.
- Input integrity result: identical; Phase 4 did not modify canonical data.

The split files produced here are explicitly provisional. They are not the frozen Phase 5 protocol.

## 2. Implemented models and conventions

All reported height changes use canonical +Z upward.

### 2.1 Fixed log-pressure model

The hypsometric baseline is:

Δh = -(R_d T0 / g) ln(p_end / p_start)

with R_d = 287.05 J/(kg K), g = 9.80665 m/s², and T0 = 288.15 K. A pressure drop therefore gives a positive upward height change.

### 2.2 Standard-atmosphere model

The ISA tropospheric baseline is:

h(p) = (T_sl / L) [1 - (p / p_sl)^(R_d L / g)]

with p_sl = 101325 Pa, T_sl = 288.15 K, and L = 0.0065 K/m. Its nominal scope is the standard-atmosphere troposphere from sea level to about 11 km. It is a deterministic reference formula and does not claim that local temperature or weather equals ISA.

### 2.3 Other baselines

- ADVIO vendor relative altitude is evaluated only on ADVIO.
- Raw pressure is always retained and evaluated.
- A causal trailing 2.0 s moving average and causal trailing 2.0 s median are evaluated at the original pressure timestamps.
- Savitzky–Golay was optional and was not used.
- Filtering never changes sample count and never interpolates pressure to IMU rate.
- The 2.0 s filter window was fixed before inspecting test-fold results and was not tuned per sequence.

### 2.4 Training-only calibration

Two global calibration forms were implemented:

- Scale only: Δh_cal = a Δh_phy, with a > 0.
- Scale plus drift: Δh_cal = a Δh_phy + b Δt, with a > 0 and b in m/s.

Parameters are immutable after fitting. The application API accepts physical predictions and durations but no test labels. ADVIO fitting uses adjacent native pressure-event increments from training sequences with equal sequence weight. PerfLoc fitting uses valid non-overlapping anchor intervals from training groups. No endpoint, target-sequence scale, target temperature, or target drift was fitted.

A per-test-sequence temperature fit was not performed. A global fitted temperature would be algebraically confounded with the scale-only coefficient in this setup, so it was not presented as a separate result.

## 3. Evaluation protocol

### 3.1 ADVIO

Reference z was queried by linear interpolation only at native barometer timestamps. This creates no additional pressure samples.

Evaluations include:

- event-count horizons H = 1, 2, 4, and 8 native pressure events;
- time-duration horizons τ = 2, 4, 8, and 16 s, using the first pressure event at or after the target duration;
- accumulated height relative to the first pressure sample;
- terminal net height;
- sequence-closure flag when the reference terminal change has magnitude at most 1 m;
- per-sequence drift and all requested error metrics.

Temporary calibration evaluation uses five-fold GroupKFold over complete sequence_id groups. ADVIO candidate/QA events are not read as ground truth. ADVIO-23 uses only pressure and dense reference; ARKit/VIO is not used.

### 3.2 PerfLoc

The primary interval families are valid adjacent_anchor_intervals and valid non_overlapping_eval_intervals. Pressure endpoints use the Phase 3 frozen pressure start/end indices.

- Leave-one-collection-run-out tests a new complete run.
- Paired leave-one-device-out fits on the other barometer devices from the same collection run and tests device variation under shared route conditions.
- These two evaluations are never described as the same generalization problem.
- all_valid_anchor_pairs are retained only for descriptive multiscale residual structure. They are not calibrated, bootstrapped, or treated as independent samples.
- OnePlus remains in canonical metadata but is absent from pressure baselines.
- Nexus raw anomalies remain untouched. Raw, fixed-median, and anomaly-interval-exclusion sensitivity results are all retained.

### 3.3 Metrics and statistical units

Reported metrics are MAE, RMSE, median absolute error, P90, P95, signed bias, endpoint/net-height error, absolute error per metre, absolute error accumulated per observed minute, direction accuracy, and prediction/reference correlation.

The required direction accuracy uses every nonzero reference interval. Dense ADVIO reference jitter makes that number dominated by very small changes, so a clearly labeled QA sensitivity at |Δh_ref| ≥ 0.25 m is also reported. This threshold is not an event label and is not used to create ground truth.

- ADVIO primary unit: complete sequence.
- PerfLoc primary hierarchy: collection run, device, and predefined non-overlapping interval.
- AS5 confidence intervals cluster by complete collection_run, so synchronized devices are not resampled as independent runs.
- Overlapping all-pairs intervals are descriptive only.

## 4. Data eligibility

### 4.1 ADVIO

- 23/23 sequences have usable pressure and dense reference and enter the pressure-height baseline.
- 3,579 native adjacent pressure intervals are available.
- 12 sequences have reference vertical range at least 3 m.
- 11 sequences have reference vertical range below 1 m. They remain useful for closure/drift analysis but provide weak evidence for substantial vertical motion.
- ADVIO-23 has only 0.363 m reference z range; it remains included for pressure/reference QA and height baseline, while its failed ARKit track remains excluded.

### 4.2 PerfLoc

| Scenario | Barometer devices | Adjacent intervals | Non-overlapping intervals |
|---|---:|---:|---:|
| AS4 stairs | 4 | 724 | 364 |
| AS5 elevator | 4 | 40 | 24 |

There are 10 canonical device sequences and 8 have barometers. The two OnePlus sequences are retained for IMU-only and missing-modality work but are excluded from this baseline with no zero fill, interpolation, or cross-device substitution.

The canonical interval tables retain 80,685 valid all-pairs intervals across all devices. Phase 4 can evaluate 64,548 of them on the eight barometer devices. They remain correlated descriptive rows only.

## 5. ADVIO results

The following values are the mean of complete-sequence metrics for the fixed log-pressure model.

| Event horizon | Actual median Δt | MAE (m) | RMSE (m) | Required nonzero direction accuracy |
|---:|---:|---:|---:|---:|
| H=1 | 1.120 s | 0.0686 | 0.1027 | 0.500 |
| H=2 | 2.240 s | 0.1220 | 0.1774 | 0.560 |
| H=4 | 4.481 s | 0.1934 | 0.2709 | 0.588 |
| H=8 | 8.962 s | 0.2658 | 0.3553 | 0.609 |

H=8 is therefore not eight seconds. Across pooled intervals with meaningful |Δh_ref| ≥ 0.25 m, fixed-physics direction accuracy is 92.7% at H=1 (344 intervals) and 93.2% at H=8 (659 intervals). Restricting H=8 to the 12 sequences with at least 3 m vertical range gives 96.3% on 630 meaningful intervals. The low required nonzero direction score is driven mainly by dense-reference changes close to zero, not by large vertical moves.

Time-duration results also retain actual elapsed time:

| Target τ | Actual median Δt | Actual mean minimum Δt | MAE (m) | RMSE (m) |
|---:|---:|---:|---:|---:|
| 2 s | 2.240 s | 2.016 s | 0.1222 | 0.1777 |
| 4 s | 4.481 s | 4.014 s | 0.1933 | 0.2708 |
| 8 s | 8.962 s | 8.033 s | 0.2658 | 0.3553 |
| 16 s | 16.804 s | 16.098 s | 0.3268 | 0.4219 |

Other sequence-level results:

- Fixed log-pressure terminal absolute error: 0.6245 m mean across 23 sequences.
- Fixed log-pressure accumulated-trajectory MAE: 0.7195 m mean across sequences.
- Vendor altitude and ISA are nearly identical to the fixed log model at these pressure ranges; terminal errors are 0.6244 m and 0.6242 m.
- The fixed 2 s filters do not improve ADVIO: H=8 MAE rises from 0.2658 m to 0.2846 m.
- Provisional five-fold scale-only calibration improves H=1 MAE from 0.0686 m to 0.0664 m, but worsens H=8 to 0.2769 m and terminal error to 1.1821 m.
- Scale-plus-drift behaves similarly: H=1 MAE 0.0664 m, H=8 MAE 0.2769 m, and terminal error 1.1872 m.
- The short-horizon fit therefore must not be presented as a universal long-horizon improvement.

## 6. PerfLoc results

Fixed-model scenario aggregates are:

| Scenario and interval family | n | Best fixed model | MAE (m) | RMSE (m) | Direction | Correlation |
|---|---:|---|---:|---:|---:|---:|
| AS4 adjacent | 724 | moving average 2 s | 0.2562 | 0.3456 | 0.820 | 0.800 |
| AS4 non-overlapping | 364 | moving average 2 s | 0.2245 | 0.3134 | 0.841 | 0.844 |
| AS4 non-overlapping raw | 364 | log pressure | 0.2656 | 0.3617 | 0.824 | 0.801 |
| AS5 adjacent raw | 40 | log pressure | 0.3322 | 0.4342 | 0.725 | 0.994 |
| AS5 non-overlapping raw | 24 | log pressure | 0.3025 | 0.3943 | 0.833 | 0.997 |

Across all PerfLoc non-overlapping barometer intervals, raw direction accuracy is 82.5% for every nonzero delta and 92.4% for the 304 intervals with |Δh_ref| ≥ 0.25 m.

AS5 has only 24 non-overlapping intervals from four barometer device sequences and two collection runs. The raw MAE 95% collection-run cluster bootstrap interval is [0.2645, 0.3152] m using 2,000 resamples and one fixed seed. This interval reflects only two independent collection runs and must be interpreted cautiously.

Per-device fixed raw non-overlapping MAE shows substantial variation:

- AS4: Pixel 0.1638 m, Nexus 0.2446 m, Samsung 0.3007 m, LGE 0.3534 m.
- AS5: Samsung 0.2121 m, Pixel 0.2645 m, LGE 0.3377 m, Nexus 0.3958 m.

Training-group-only provisional calibration:

- Leave-one-run-out AS4 run-mean MAE: scale 0.2366 m; scale+drift 0.2433 m.
- Leave-one-run-out AS5 run-mean MAE: scale 0.2905 m; scale+drift 0.2521 m.
- Paired leave-one-device-out AS4 device-fold mean MAE: scale 0.2736 m; scale+drift 0.2703 m.
- Paired leave-one-device-out AS5 device-fold mean MAE: scale 0.2943 m; scale+drift 0.3264 m.

Paired leave-one-device-out is a same-route device test and is not evidence of new-route generalization.

## 7. Nexus anomaly sensitivity

The four Nexus raw anomalies remain in canonical pressure and raw results. On AS4 non-overlapping intervals:

- Raw, including anomaly: 91 intervals, MAE 0.2446 m.
- Fixed median: 91 intervals, MAE 0.2900 m.
- Excluding anomaly-flagged intervals for sensitivity only: 90 intervals, MAE 0.2467 m.

The anomaly-containing interval does not drive the reported AS4 error. The raw result remains primary; neither filtering nor exclusion silently replaces the four values.

## 8. Calibration domain shift and physical transfer

All-data fits below are parameter diagnostics only, not test results:

| Fit dataset | Model | a | b (m/s) |
|---|---|---:|---:|
| ADVIO | scale only | 0.8629 | 0 |
| ADVIO | scale + drift | 0.8635 | -0.00133 |
| PerfLoc | scale only | 1.0243 | 0 |
| PerfLoc | scale + drift | 1.0265 | +0.01069 |

The parameter differences are large enough that a single pooled calibration is not justified.

Cross-dataset transfer confirms this:

- PerfLoc-trained scale applied to ADVIO slightly worsens H=1 MAE from 0.0686 m to 0.0694 m and H=8 from 0.2658 m to 0.2702 m.
- PerfLoc-trained scale+drift worsens ADVIO H=8 to 0.2874 m.
- ADVIO-trained scale improves AS4 device-unit mean non-overlapping MAE from 0.2656 m to 0.2481 m, but severely worsens AS5 from 0.3025 m to 0.6646 m.
- Fixed physical constants are consequently safer than blindly transferring a global calibration.

## 9. Residual structure

Simple correlation analysis is descriptive and trains no model.

- ADVIO absolute error correlates with |reference vertical displacement| at r = 0.532 and pressure-dt jitter at r = 0.204.
- PerfLoc absolute error correlates with pressure sampling rate at r = 0.190 and pressure-dt jitter at r = 0.189.
- Device-level error ranges are large in both AS4 and AS5.
- Signed residual correlation with elapsed time is weak: ADVIO r = -0.047; PerfLoc r = -0.014.
- IMU acceleration magnitude statistics have weak signed-residual correlation, but absolute error correlates with acceleration-magnitude standard deviation at r = -0.276 on ADVIO and with mean magnitude at r = -0.244 on PerfLoc.

These are associations, not causal evidence. They show residual and variance structure that a later physics-residual or uncertainty model can test without proving that an IMU model will improve accuracy.

## 10. Required special-case handling

- ADVIO-23: pressure and dense reference retained; ARKit/VIO unused; included in height baseline with low-vertical-range warning.
- OnePlus: has_barometer=false; no pressure table substitution and no pressure-baseline result.
- Nexus: all four raw values preserved and flagged; raw, median, and exclusion sensitivity all reported.
- ADVIO 121 annotations: candidate/QA only; no mode classifier and no classification accuracy.
- all-pairs: index-only canonical source; no copied sensors; descriptive only.
- No pressure resampling, no pressure-to-IMU interpolation, no neural training, and no final split freeze.

## 11. Outputs

Required outputs were generated:

- outputs/metrics/physics_baselines_advio.csv
- outputs/metrics/physics_baselines_perfloc.csv
- outputs/metrics/physics_cross_dataset.csv
- outputs/metrics/physics_residual_analysis.csv
- outputs/figures/physics_baselines/
- outputs/audits/phase4_data_eligibility.csv
- outputs/audits/phase4_calibration_parameters.csv
- outputs/audits/phase4_provisional_groups.yaml
- outputs/audits/phase4_processed_integrity.json
- outputs/metrics/physics_interval_details.parquet
- PHASE_4_REPORT.md and its outputs/reports mirror
- PHASE_4_FEASIBILITY.md and its outputs/reports mirror

The interval-detail Parquet contains only indices, timestamps, scalar measurements, predictions, flags, and metadata. It does not duplicate sensor subsequences.

## 12. Verification

- Full pytest result: 73 passed.
- Real data run covered all 23 ADVIO sequences, AS4, and AS5.
- OnePlus, all-pairs, Nexus anomaly, event-vs-time horizon, ADVIO vendor scope, ADVIO-23, candidate-label, and processed-integrity policies have explicit tests.
- Processed tree hash is identical before and after evaluation.
- Final Git worktree is required to be clean after the report commit.

Phase 4 is complete. Phase 5 was not started.

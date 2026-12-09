# Phase 8 Report: ADVIO -> PerfLoc Strict Zero-Shot Transfer

## Decision

**Conditional Go.** This phase used no PerfLoc value to train a network, fit a normalizer, select a checkpoint, calibrate variance, choose a filter, or tune an error threshold. PerfLoc anchor heights were unlocked only after the target-blind audit and its SHA-256 gate had been written.

## Frozen protocol and provenance

- Git start: `000d7e1`; source seed count: **1** (`260730`) per ADVIO outer fold.
- Source models: all five frozen Phase 6/7 ADVIO outer-fold checkpoints and their fold-specific ADVIO-train normalizers.
- Variance calibration: Phase 7 ADVIO-validation-only global and nearest-bin horizon scales. No PerfLoc recalibration.
- Ensemble type: `advio_source_fold_ensemble`; it is **not** a five-random-seed deep ensemble.
- Native pressure events only; no resampling, anchor-time interpolation, boundary pseudo-samples, or endpoint calibration.
- High-error threshold: fixed engineering threshold 0.50 m. Negative transfer threshold: fixed 10% relative MAE degradation.
- OnePlus sequences: 2, recorded as `cannot_predict_missing_barometer`; no pseudo-pressure or predictions.
- Nexus anomalies: all four raw values remain in the main raw path and anomaly/non-anomaly results are both retained.

## Primary non-overlapping mean results

Scenario-macro MAE (simple mean of separate AS4 and AS5 scenario results):

| Model | AS4 MAE (m), n=364 | AS5 MAE (m), n=24 | Scenario macro MAE (m) |
|---|---:|---:|---:|
| Fixed physical | 0.2656 | 0.3025 | 0.2841 |
| Fixed 2 s source-selected filter + physics | 0.2245 | 0.3201 | 0.2723 |
| ADVIO-only scale physics ensemble | 0.2461 | 0.8491 | 0.5476 |
| ADVIO-only scale+drift physics ensemble | 0.2458 | 0.8491 | 0.5475 |
| Barometer MLP source-fold ensemble | 2.0429 | 7.6723 | 4.8576 |
| Independent-event source-fold ensemble | 6.2131 | 22.3522 | 14.2826 |
| Full TCN+GRU source-fold ensemble | 1.6601 | 7.4703 | 4.5652 |
| Full zero-IMU diagnostic | 6.2015 | 22.3227 | 14.2621 |

- Barometer MLP improves 0/4 collection runs relative to fixed physics (run-level device macro comparison).
- The harder scenario for the primary Barometer MLP is **AS5**.
- Run/scenario negative-transfer rows flagged at the preregistered 10% threshold: **22**.
- Barometer MLP negative-transfer collection runs: **perfloc-additional-as4-2017101603, perfloc-additional-as4-2017111601, perfloc-additional-as5-2017111702, perfloc-additional-as5-2017111703**.
- Device/run pairs with Barometer MLP negative transfer: **perfloc-additional-as4-2017101603/Google_Pixel_XL_google, perfloc-additional-as4-2017111601/LGE_VS986_lge, perfloc-additional-as4-2017111601/motorola_Nexus_6_google, perfloc-additional-as4-2017111601/samsung_SM_G920V_Verizon, perfloc-additional-as5-2017111702/LGE_VS986_lge, perfloc-additional-as5-2017111702/motorola_Nexus_6_google, perfloc-additional-as5-2017111702/samsung_SM_G920V_Verizon, perfloc-additional-as5-2017111703/Google_Pixel_XL_google**.
- Adjacent intervals are reported descriptively only; all-pairs are scale analysis only and never treated as independent statistical units.
- The one anomaly-containing primary Nexus interval is retained: fixed physics error is 0.050 m and Barometer MLP error is 3.123 m. The other 363 AS4 non-anomaly intervals still have Barometer MLP MAE 2.040 m, so anomalies do not drive the negative-transfer conclusion.

## Uncertainty transfer

- Primary Barometer MLP dynamic ensemble uncertainty/error Spearman: **0.933**.
- Primary Barometer MLP dynamic high-error AUROC: **0.937**; fixed-variance-plus-disagreement ensemble AUROC: **0.936**. The difference is not large enough for a strong uncertainty-only Go.
- Source-fold total variance is decomposed into ADVIO-derived aleatoric variance and source-fold prediction disagreement in m².
- No PerfLoc anchor interval has an exact event-count match to H=(1, 2, 4, 8); no event-count direct-head output is fabricated. Direct-head results are limited to time-duration intervals passing the preregistered tolerance rule.
- Full zero-IMU uses identical event order, masks, interval lengths, delta_t, and barometer inputs; only IMU values are zeroed.
- Dynamic variance remains a diagnostic output only and is not authorized for factor-graph use.

## Answers to the Phase 8 questions

1. **Barometer MLP vs fixed physics:** negative transfer overall on the scenario-macro primary metric.
2. **Independent-event robustness:** not more robust than Barometer MLP by scenario-macro MAE.
3. **Full temporal uncertainty:** retains positive ranking signal; see `phase8_uncertainty.csv` for AS4/AS5 separation.
4. **ADVIO calibration:** scale/scale+drift improves AS4 slightly but fails badly on AS5 (about 0.85 m MAE vs 0.30 m fixed physics); fixed physics remains the mandatory reference.
5. **Single model vs source-fold ensemble:** both are reported. The ensemble is close to the mean source-fold performance, but target labels cannot select the much better individual fold; it does not rescue cross-domain mean failure.
6. **Disagreement as OOD detector:** disagreement-only AUROC/Spearman and risk coverage are reported separately from aleatoric variance.
7. **Scenario difficulty:** AS5 is harder for the primary learned mean.
8. **Failing devices/runs:** every preregistered failure is enumerated in `phase8_negative_transfer.csv`; no post-hoc threshold change was made.
9. **Dynamic uncertainty:** may continue only as a diagnostic if the reported ranking/risk curves are useful; it is not factor-graph qualified.
10. **Phase 9 motivation:** supported; the 0/1/3/5 complete-interval pool is frozen but unused.
11. **Final verdict:** **Conditional Go**.

## Domain shift and limitations

PerfLoc Android pressure event rates span roughly 5--80 Hz while ADVIO is about 0.893 Hz. This produces severe delta_t, derivative, rolling-context, and event-count shift. Absolute pressure, phone sensor axes/magnitudes, device vendors, and sparse anchor timing also differ from the iPhone source domain. The target-blind range and z-score audit is in `outputs/audits/phase8_target_blind_shift.csv`. LGE pressure events frequently contain no complete accelerometer+gyroscope sample within each very short pressure interval even though the full anchor interval is IMU-covered; this is retained as missingness/OOD context, not silently imputed.

Duplicate PerfLoc sensor timestamps remain native events. Their otherwise undefined pressure-derivative input uses the preregistered 0 Pa/s feature fallback; raw timestamps, pressures, interval ordering, physical pressure ratios, and anomaly flags are unchanged. This rule is recorded in the Phase 8 config and is not selected from target errors.

The all-pairs analysis is correlated and descriptive. AS5 has few independent vertical intervals, so its uncertainty estimates and confidence bounds must be interpreted cautiously. The Phase 9 pool is interval-ID-disjoint from the Phase 8 primary set and is not used here; Phase 9 must exclude every selected calibration ID from its own evaluation.

## Artifacts and tests

Required metrics, predictions, target-blind/eligibility audits, risk curves, failure figures, and `splits/phase9_few_shot_pool_draft.yaml` were generated. The full test suite passed: **143 tests passed**. Execution stdout/stderr, config, seed, source checkpoint provenance, and the final repository commit provide the completion record.

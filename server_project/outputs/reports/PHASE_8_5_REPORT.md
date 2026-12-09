# Phase 8.5 Report: PerfLoc Negative Transfer and Sampling-Rate-Invariant Residuals

## Decision

**Conditional Go. Phase 9 was not started.** PerfLoc labels were cryptographically gated until the target-blind feature, prediction, resampling, and source-threshold artifacts were complete. Every model, bound, bias correction, and gate mapping was selected or fitted on ADVIO train/validation only.

## Frozen source protocol

- Frozen split/normalizers: Phase 5 ADVIO 5-fold; one seed per fold (`260730`).
- ADVIO-validation-only candidate frozen before target evaluation: `dynamic_scale`. It is retained as an honest frozen failure, not automatically promoted to Phase 9.
- The Phase 6 Barometer MLP already excludes absolute pressure and already includes explicit delta_t and pressure rate; those three requested checks are input-contract checks, not fabricated retraining comparisons.
- Limited best-parameterization source validation for alternate backbones (composite loss): full=0.02041, independent_event=0.02063; these runs do not alter the frozen Barometer MLP selection.
- Source-only gate thresholds: OOD=0.310867, disagreement=0.0124283 m, event uncertainty sigma=0.20626 m.

## Primary PerfLoc non-overlapping results

| Method | MAE (m) | RMSE (m) | Catastrophic rate | Run negative-transfer rate | Mean absolute correction (m) |
|---|---:|---:|---:|---:|---:|
| Fixed physics | 0.2679 | 0.3638 | 0.000 | 0.000 | 0.0000 |
| Original direct residual | 2.3911 | 4.0394 | 0.438 | 1.000 | 2.3904 |
| Bounded residual-rate | 0.2680 | 0.3634 | 0.000 | 0.000 | 0.0086 |
| Bounded dynamic scale+drift | 4.9820 | 79.5106 | 0.188 | 0.750 | 4.8330 |

## Mechanism diagnosis

1. **Accumulation:** the direct head correction sum has Spearman correlation -0.979 with event count and -0.443 with duration; the stronger descriptor is **event-count accumulation**. The per-interval identities `sum = mean/event × count` and `sum = mean-rate × duration` are stored explicitly, not treated as regressions with independent samples.
2. **Sampling-rate dependence:** direct native MAE is 2.3911 m and the causal ~1 Hz diagnostic MAE is 0.2786 m. This is a greater-than-twofold reduction, so sampling-rate dependence is strongly supported.
3. **Largest target-blind shifts:** model_feature::previous_delta_t_normalized, model_feature::delta_t_normalized, delta_t_s, pressure_event_rate_hz, model_feature::rolling_relative_pressure_mean, model_feature::elapsed_time_scaled, elapsed_time_s, model_feature::rolling_relative_pressure_range. PSI, Wasserstein, KS, standardized mean shift, and source-min/max exceedance are all reported descriptively.
   **Shortcut audit:** absolute pressure is not a model input. Fold-0 target-blind correction amplitudes are: base bounded scale+drift=0.032209 m/event; without elapsed time=0.050864 m/event (1.58x base); without rolling mean=0.022052 m/event (0.68x base); relative-pressure-only=0.049391 m/event (1.53x base). These amplitude checks use no PerfLoc height error.
4. **Residual-rate vs direct:** bounded rate MAE 0.2680 m vs direct 2.3911 m; rate parameterization wins.
5. **Scale/scale+drift stability:** bounded scale+drift MAE is 4.9820 m, and the source-selected dynamic-scale model is also unsafe. A time-varying per-event scale does not telescope: high-rate pressure noise is multiplied by different `a_k` values before summation, so bounding `a_k` alone does not guarantee a bounded interval correction.
6. **Physical device/scenario shift:** fixed physics remains 0.2656 m MAE on AS4 and 0.3025 m on AS5. This is far below the original learned failure, so a true physical-domain change alone cannot explain the catastrophe; rate accumulation plus feature shift is the supported combination.
7. **Fallback safety:** best frozen diagnostic gate MAE is 0.2675 m vs fixed physics 0.2679 m. The <=10% safety criterion is met.

## Answers required for Phase 9

- Event-count accumulation dominant: **yes**.
- Sampling-rate dependence: **yes**.
- Residual-rate better than direct: **yes**.
- Dynamic scale+drift robust: **no**.
- Fallback verdict: **OOD and source-fold disagreement succeed; uncertainty alone fails**. The best safe-gate criterion is met.
- Phase 9 parameterization: **`bounded_residual_rate`**. `dynamic_scale` was the frozen ADVIO-only candidate but failed the one-shot target evaluation; no further PerfLoc-driven tuning is authorized. Fixed physics remains the mandatory fallback.
- Few-shot adaptation: **few-shot adaptation remains justified, but only with bounded_residual_rate and a mandatory target-label-free OOD/disagreement fallback.**

## Scope and artifacts

AS4/AS5, collection-run, device, source-fold, duration-bucket, and event-count-bucket rows are retained in the CSV/Parquet artifacts. OnePlus remains excluded from barometer prediction; Nexus raw anomalies are unmodified. Downsampling is a label-independent diagnostic only and is not promoted as the final method. No PerfLoc calibration, no target normalizer fit, no Phase 9 training, and no resampling of canonical data occurred.

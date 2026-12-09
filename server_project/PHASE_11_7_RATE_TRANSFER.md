# Phase 11.7 — Sampling-Rate Transfer

## Verdict

**Strong Support**

The primary causal comparison changes only the ADVIO pressure-event view while
keeping the sequence, device, trajectory, reference, fold, architecture,
optimization protocol, raw pressure endpoints, and train-rate normalizer rule
fixed. Native-to-native predictions and all 30 native checkpoints were reused.

## Tau=16 s RMSE mismatch penalties

| model | direction | mean_penalty_m | sequence_count | positive_seed_count |
| --- | --- | --- | --- | --- |
| barometer_mlp_direct | 0p5_train | 0.93687 | 23 | 3 |
| barometer_mlp_direct | native_train | 0.33308 | 23 | 3 |
| bounded_residual_rate | 0p5_train | 0.021587 | 23 | 2 |
| bounded_residual_rate | native_train | 0.020058 | 23 | 2 |

## Sequence-cluster bootstrap

| effect | model | direction | metric | tau_s | estimate | ci_lower | ci_upper | cluster_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mismatch_penalty | barometer_mlp_direct | 0p5_train | cumulative_drift_m | 16 | 6.0658 | 4.2052 | 8.0896 | 23 |
| mismatch_penalty | barometer_mlp_direct | 0p5_train | rmse_m | 8 | 0.4617 | 0.34258 | 0.57906 | 23 |
| mismatch_penalty | barometer_mlp_direct | 0p5_train | rmse_m | 16 | 0.93687 | 0.70816 | 1.1602 | 23 |
| mismatch_penalty | barometer_mlp_direct | 0p5_train | terminal_error_m | 16 | 10.952 | 7.4973 | 14.758 | 23 |
| mismatch_penalty | barometer_mlp_direct | native_train | cumulative_drift_m | 16 | 2.3789 | 1.8543 | 2.9329 | 23 |
| mismatch_penalty | barometer_mlp_direct | native_train | rmse_m | 8 | 0.15975 | 0.12047 | 0.20046 | 23 |
| mismatch_penalty | barometer_mlp_direct | native_train | rmse_m | 16 | 0.33308 | 0.26094 | 0.40505 | 23 |
| mismatch_penalty | barometer_mlp_direct | native_train | terminal_error_m | 16 | 4.424 | 3.4019 | 5.4989 | 23 |
| mismatch_penalty | bounded_residual_rate | 0p5_train | cumulative_drift_m | 16 | 0.30424 | 0.13793 | 0.4593 | 23 |
| mismatch_penalty | bounded_residual_rate | 0p5_train | rmse_m | 8 | 0.012082 | 0.0060669 | 0.018394 | 23 |
| mismatch_penalty | bounded_residual_rate | 0p5_train | rmse_m | 16 | 0.021587 | 0.0081003 | 0.035843 | 23 |
| mismatch_penalty | bounded_residual_rate | 0p5_train | terminal_error_m | 16 | 0.50135 | 0.21084 | 0.78906 | 23 |
| mismatch_penalty | bounded_residual_rate | native_train | cumulative_drift_m | 16 | 0.29934 | 0.11607 | 0.4781 | 23 |
| mismatch_penalty | bounded_residual_rate | native_train | rmse_m | 8 | 0.018027 | 0.0022608 | 0.034487 | 23 |
| mismatch_penalty | bounded_residual_rate | native_train | rmse_m | 16 | 0.020058 | -0.012777 | 0.054084 | 23 |
| mismatch_penalty | bounded_residual_rate | native_train | terminal_error_m | 16 | 0.50413 | 0.19629 | 0.79555 | 23 |
| delta_penalty_direct_minus_rate | paired | 0p5_train | cumulative_drift_m | 16 | 5.7616 | 3.9861 | 7.7069 | 23 |
| delta_penalty_direct_minus_rate | paired | 0p5_train | rmse_m | 8 | 0.44962 | 0.33101 | 0.56498 | 23 |
| delta_penalty_direct_minus_rate | paired | 0p5_train | rmse_m | 16 | 0.91528 | 0.68843 | 1.1351 | 23 |
| delta_penalty_direct_minus_rate | paired | 0p5_train | terminal_error_m | 16 | 10.45 | 7.111 | 14.145 | 23 |
| delta_penalty_direct_minus_rate | paired | native_train | cumulative_drift_m | 16 | 2.0795 | 1.6605 | 2.5132 | 23 |
| delta_penalty_direct_minus_rate | paired | native_train | rmse_m | 8 | 0.14173 | 0.11472 | 0.16946 | 23 |
| delta_penalty_direct_minus_rate | paired | native_train | rmse_m | 16 | 0.31302 | 0.26909 | 0.35657 | 23 |
| delta_penalty_direct_minus_rate | paired | native_train | terminal_error_m | 16 | 3.9199 | 3.0349 | 4.8637 | 23 |
| combined_direction_mismatch_penalty | barometer_mlp_direct | combined | rmse_m | 16 | 0.63497 | 0.50773 | 0.76085 | 23 |
| combined_direction_mismatch_penalty | bounded_residual_rate | combined | rmse_m | 16 | 0.020823 | -0.00081617 | 0.042997 | 23 |
| combined_direction_delta_penalty_direct_minus_rate | paired | combined | rmse_m | 16 | 0.61415 | 0.49617 | 0.72939 | 23 |

## Fairness and invariance gates

- Native/0.5/0.25 Hz event rows: {'causal_0p25hz': 1032, 'causal_0p5hz': 2028, 'native': 3602}.
- Frozen physical intervals: 13741.
- Primary non-overlapping 16 s intervals: 227.
- Unsupported counts were reported jointly by rate view: {'causal_0p25hz': 5654, 'causal_0p5hz': 1136, 'native': 0}.
- Canonical modification count: 0.
- Maximum fixed-physics cross-view difference: 0 m (tolerance 1e-09 m).
- Event-count horizons were auxiliary only; all cross-rate primary comparisons used true-time horizons.

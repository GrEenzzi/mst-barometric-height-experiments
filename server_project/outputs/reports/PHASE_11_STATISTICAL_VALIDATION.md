# Phase 11 Statistical Validation

Primary difference is candidate minus baseline; negative values favor the candidate. Learned methods are averaged over the three seeds within each complete sequence before primary inference.

```text
                                  comparison              baseline               candidate         metric  sample_count  mean_difference  median_difference  bootstrap_ci_low  bootstrap_ci_high  wilcoxon_statistic  wilcoxon_pvalue  rank_biserial  improved_count  equal_count  worse_count      primary_unit  event_level_bootstrap_primary  bootstrap_repetitions  bootstrap_seed  hierarchical_sequence_count  hierarchical_repetitions  hierarchical_bootstrap_seed  hierarchical_mean_difference  hierarchical_ci_low  hierarchical_ci_high  holm_adjusted_pvalue
     VIO-only vs fixed physics/static fusion              vio_only          physics_static vertical_ate_m            22        -0.380467          -0.144044         -0.663511          -0.155423                31.0         0.001091      -0.754941              18            0            4 complete_sequence                          False                  10000         1100314                           22                     10000                      1100314                     -0.380963            -0.659166             -0.161646              0.007640
fixed physics/static vs Barometer MLP/static        physics_static              mlp_static vertical_ate_m            22         0.069204           0.006489         -0.129729           0.282067               107.0         0.544590       0.154150              11            0           11 complete_sequence                          False                  10000         1100314                           22                     10000                      1100314                      0.069696            -0.144855              0.286464              1.000000
         fixed physics/static vs Full/static        physics_static             full_static vertical_ate_m            22         0.073165           0.004227         -0.125005           0.357647               126.0         1.000000      -0.003953               9            0           13 complete_sequence                          False                  10000         1100314                           22                     10000                      1100314                      0.072590            -0.132079              0.367739              1.000000
      Full static vs Full dynamic covariance           full_static full_dynamic_calibrated vertical_ate_m            22         0.047036           0.044695          0.020145           0.072884                39.0         0.003239       0.691700               5            0           17 complete_sequence                          False                  10000         1100314                           22                     10000                      1100314                      0.041564             0.001171              0.081203              0.018425
         Full dynamic vs shuffled covariance full_dynamic_shuffled full_dynamic_calibrated vertical_ate_m            22         0.006679           0.009795         -0.048058           0.051716                81.0         0.146517       0.359684               8            0           14 complete_sequence                          False                  10000         1100314                           22                     10000                      1100314                      0.001182            -0.053456              0.043620              0.439550
fixed physics height vs Barometer MLP height         fixed_physics           barometer_mlp         rmse_m            23        -0.006829          -0.004622         -0.010637          -0.003111                45.0         0.003453      -0.673913              17            0            6 complete_sequence                          False                  10000         1100314                           23                     10000                      1100314                     -0.006797            -0.010732             -0.003085              0.018425
    direct residual vs bounded residual-rate         barometer_mlp   bounded_residual_rate         rmse_m            23         0.004081           0.003921          0.001698           0.006615                44.0         0.003071       0.681159               5            0           18 complete_sequence                          False                  10000         1100314                           23                     10000                      1100314                      0.004057             0.001476              0.006783              0.018425
```

Preregistered verdict payload:

```json
{
  "fixed_fusion": {
    "conditions": {
      "macro_ate_improved": true,
      "at_least_16_of_22_improved": true,
      "bootstrap_ci_supports_improvement": true,
      "wilcoxon_and_effect_direction": true
    },
    "qualified": true,
    "macro_vio_ate_m": 1.1567340797599375,
    "macro_physics_ate_m": 0.7762675426222873,
    "relative_improvement_percent": 32.89144357332415,
    "improved_sequences": 18
  },
  "full": {
    "conditions": {
      "three_of_three_seed_macro_wins": false,
      "three_seed_mean_win": false,
      "paired_bootstrap_direction_stable": false,
      "not_driven_by_one_or_two_sequences": false,
      "at_least_15_of_22_not_worse": false,
      "terminal_or_multihorizon_not_clearly_worse": false
    },
    "qualified": false,
    "seed_macro_wins": 1,
    "mean_full_ate_m": 0.8494328821731186,
    "mean_physics_ate_m": 0.776267542622287,
    "not_worse_sequence_count": 9,
    "maximum_long_metric_ratio": 2.0629511806559035
  },
  "dynamic": {
    "conditions": {
      "at_least_two_seeds_better_static": false,
      "mean_better_shuffled": false,
      "mean_better_constant": false,
      "majority_sequences_improved": false,
      "not_single_sequence_dependent": false
    },
    "qualified": false,
    "seed_wins_vs_static": 0,
    "mean_dynamic_ate_m": 0.894512413142169,
    "mean_static_ate_m": 0.8494328821731186,
    "mean_shuffled_ate_m": 0.8897903086529096,
    "mean_constant_ate_m": 0.8467763572507216
  },
  "sampling": {
    "direct_conditions": {
      "positive_error_rate_correlation": true,
      "one_hz_error_lower": true,
      "multiple_seed_run_reproduction": true
    },
    "direct_sampling_rate_failure": true,
    "error_event_rate_spearman": 0.3241032951263998,
    "error_event_rate_pvalue": 7.224778162701347e-297,
    "native_mae_m": 1.7433576766377465,
    "one_hz_mae_m": 0.2749158062159871,
    "bounded_conditions": {
      "zero_catastrophic_all_rates": true,
      "mae_within_110_percent_physics": false,
      "no_event_count_accumulation": true,
      "per_second_more_stable": true
    },
    "bounded_safe": false,
    "correction_per_event_cv": 4.621776004293358,
    "correction_per_second_cv": 2.894988822471455,
    "gates_not_all_fallback": false,
    "mean_ood_fallback_rate": 0.9634862052436584,
    "mean_disagreement_fallback_rate": 0.8864746364746363
  }
}
```

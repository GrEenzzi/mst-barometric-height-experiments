# Phase 11 Report: Final Multiseed Validation and Paper Evidence

## Final scope

Phase 11 completed from required start commit `2a5bb0ee7255a33914648612d3857300ae0c5275` with frozen Phase 5 splits and normalizers. The logical training matrix contained 60 mean and 30 uncertainty fold-seed runs: 20/10 original s0 runs were reused and exactly 40/20 new runs were added. Seeds were `[260730, 20260731, 314159]`. No new architecture, Phase 9B/9C, Phase 12, target-test tuning, or canonical-data write was performed.

## Preregistered conclusions

1. **Barometer MLP domain-internal stability:** it beat deterministic fixed-physics event RMSE in 3/3 seeds. Therefore the domain-internal gain is **stable**.
2. **Full fusion seed stability:** Full/static mean ATE was 0.8494 m versus physics/static 0.7763 m; it won 1/3 seeds.
3. **Full promotion decision:** **not qualified; retain as an auxiliary learned comparison**. Conditions: `{"at_least_15_of_22_not_worse": false, "not_driven_by_one_or_two_sequences": false, "paired_bootstrap_direction_stable": false, "terminal_or_multihorizon_not_clearly_worse": false, "three_of_three_seed_macro_wins": false, "three_seed_mean_win": false}`.
4. **Direct residual rate dependence:** **reproduced**; event-rate/error Spearman=0.324 (p=7.22e-297), native MAE=1.7434 m and causal ~1 Hz MAE=0.2749 m.
5. **Bounded residual-rate:** **did not satisfy every safety condition**. If near physics, this is only *sampling-rate robustness and safe retention of the physical baseline*, not cross-domain accuracy improvement.
6. **OOD/disagreement gates:** they fail the nontrivial-fallback audit; mean fallback rates were OOD=0.963, disagreement=0.886.
7. **Fixed-physics fusion:** VIO-only 1.1567 m to physics/static 0.7763 m (32.89% improvement), 18/22 sequences. Sequence-level statistical support is **present**.
8. **Dynamic covariance:** it won against Full/static in 0/3 seeds and is **not qualified** against static/shuffled/constant controls. Dynamic uncertainty is diagnostically informative but is not suitable as a direct factor covariance in the present formulation.
9. **Paper contributions:** frozen-physics native-event height baseline; statistically supported ADVIO fixed-physics factor fusion when the preregistered gate passes; systematic diagnosis of direct-head sampling-rate failure; bounded rate parameterization as a safety retention mechanism when its gate passes.
10. **Auxiliary/negative results:** learned means without all seed gates, Full unless promoted above, sparse-run PerfLoc descriptive comparisons, and the dynamic covariance failure remain auxiliary or negative evidence.
11. **Further model experiments:** none are required or authorized by Phase 11. Outstanding work is reporting/reproduction packaging, not architecture development.
12. **Project disposition:** **ready for paper writing and final reproducibility organization**, with every claim limited by the preregistered verdicts above and PerfLoc's four-run statistical power.

## Uncertainty evidence

The final uncertainty CSV contains 1720 macro probabilistic rows covering NLL, CRPS, 68/95% coverage and widths, ENCE, error-uncertainty Spearman, high-error AUROC/AUPRC, risk-coverage, H=8, and tau=16 s. Variance calibration remains ADVIO-validation-only.

## Deterministic figure selection

`{"largest_physics_fusion_degradation": "advio-03", "largest_physics_fusion_improvement": "advio-14", "largest_valid_vertical_range": "advio-07", "median_physics_fusion_improvement": "advio-08", "tracking_failure_stress_advio_23": "advio-23"}`. `advio-23` is shown only as a tracking-failure stress case and never enters the 22-sequence main statistics.

## Reproducibility

Every fold-seed job records command, split/config/normalizer/checkpoint/prediction hashes, GPU/CUDA/PyTorch, separate stdout/stderr, timestamps, and exit status in `outputs/manifests/phase11_experiment_manifest.csv`. Main intervals use complete sequences; the primary CI uses 10,000 sequence bootstrap draws, with a two-level sequence/seed bootstrap only as sensitivity analysis. OnePlus receives no pressure prediction. Raw data, canonical data, and Phase 5 index hashes remain unchanged.

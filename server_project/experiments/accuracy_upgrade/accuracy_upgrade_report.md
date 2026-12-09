# Accuracy Upgrade Final Report

## Protocol and locked choice

The experiment completed with one metric-bearing locked outer evaluation. The selected source-only configuration was `ppn_affine` with `bounded_cumulative_anchor`, loss set `L0`, and seeds [260730, 20260731, 314159]. The frozen configuration SHA-256 is `2d1c9734b88f9a25cfebf0b1db72ec10da978e51036841a4eea351d90d0f177e`. Development used complete-sequence inner validation only; the valid final run wrote ADVIO and PerfLoc target-blind predictions before loading their separate label files.

The physical anchor operates only on chronologically composable, non-overlapping increments. For learned-minus-physics residual r_k, it updates a cumulative correction state as D_tilde_k = exp(-dt_k/tau) D_(k-1) + beta r_k, hard-clips the state to +/-Dmax, and applies only the state difference D_k-D_(k-1) to the physical increment. Thus cumulative learned compensation cannot leave the validation-selected physical corridor. Foldwise settings were: fold 0: beta=0.75, tau=inf, Dmax=0.25 m; fold 1: beta=1, tau=inf, Dmax=0.25 m; fold 2: beta=0.75, tau=inf, Dmax=1.5 m; fold 3: beta=0.25, tau=inf, Dmax=1.5 m; fold 4: beta=1, tau=inf, Dmax=0.75 m. All beta/tau/Dmax values came from the corresponding inner-validation fold; outer ADVIO labels, PerfLoc labels, and final fusion results were not used.

The bounded anchor achieved validation composite 0.7720, improving on the prior GlobalBlend winner (0.7894) by 0.0174 while satisfying all five hard-constraint folds. This comparison is reported in `tables/table6b_postprocessor_validation_comparison.csv`.

The optional Mode-MoE branch was not triggered because wr_gru_small achieved 0.3539 m versus its 0.4203-m physics reference. This decision was made from first-stage inner-validation height accuracy before final evaluation.

## Confirmatory result

- ADVIO 16-s sequence-macro RMSE: 0.3741 m (target baseline 0.4219 m).
- ADVIO terminal sequence-macro absolute error: 0.7860 m (target baseline 0.6245 m).
- 22-sequence vertical fusion ATE: 0.8025 m (target baseline 0.7763 m).
- PerfLoc native interval-pooled MAE: 0.2647 m (target baseline 0.2679 m).
- PerfLoc native four-run macro MAE: 0.3415 m (target baseline 0.2608 m).
- Final preregistered success level: **Tier C**.

This is a mixed result, not a general victory over fixed physics. The candidate improved the ADVIO 16-s sequence-macro error and its paired bootstrap interval excluded zero, but the raw Wilcoxon p-value (0.0605) and Holm-adjusted p-value (0.1210) did not cross 0.05. PerfLoc interval-pooled MAE improved slightly, while terminal error, fusion ATE, and especially PerfLoc equal-run macro MAE regressed. It therefore remains Tier C and should not replace the physical baseline as a universally safer estimator.

The paired complete-sequence 16-s difference (candidate minus physics) was -0.0478 m with 95% bootstrap CI [-0.0916, -0.0095], raw Wilcoxon p=0.0605183, and matched rank-biserial effect -0.4493. Fusion candidate-minus-physics was +0.0263 m, CI [-0.0137, +0.0639], p=0.186976; candidate-minus-VIO was -0.3542 m, CI [-0.6393, -0.1329], p=0.00285149. Holm-adjusted p-values for the fixed three-test family are [0.12103652954101562, 0.18697643280029297, 0.008554458618164062].

The 16-s seed mean was 0.3741 m, median 0.3745 m, best 0.3643 m, and worst 0.3836 m. Population SD (ddof=0) was 0.0079 m; sample SD (ddof=1) was 0.0097 m.

Fusion ATE across the three seeds had mean 0.8025 m, median 0.8003 m, best 0.7924 m, worst 0.8150 m, population SD 0.0094 m, and sample SD 0.0115 m.

## Required questions

1. **Fixed-time windows versus event outputs.** They were comparable, not uniformly better. The best Phase 11 learned row (`barometer_mlp`) had 16-s RMSE 0.3722 m and terminal error 0.8265 m; the locked fixed-window anchor had 0.3741 m and 0.7860 m. The new method was +0.0020 m on 16-s RMSE and -0.0405 m on terminal error. Protocol differences prevent treating this historical comparison as a randomized causal ablation.
2. **Window residual versus end-to-end.** The best free window-residual screening model (`wr_gru_small`) beat W-E2E: composite 1.1433 versus 1.6044, and 16-s RMSE 0.3539 m versus 0.4751 m. W-E2E remains fully reported.
3. **Physics parameters versus free residual.** PPN-Affine beat the best free-residual screening family: composite 0.9432 versus 1.1433, with 2 versus 0 eligible folds. This supports constrained parameter learning on source validation; it is not evidence of universal cross-domain superiority.
4. **Rate augmentation and consistency.** Removing rate augmentation worsened matched-budget composite from 0.9129 to 0.9578. The locked L0 consistency weight was already zero, so `no_consistency_loss` is explicitly labeled as the matching-budget reference rather than falsely presented as an independent removal. Final 0.5/0.25-Hz penalties are in Table 3.
5. **Long/terminal supervision.** Removing long-horizon supervision worsened matched-budget composite by +0.0512; removing terminal supervision worsened it by +0.0741. Terminal supervision was the stronger supported training-loss contribution.
6. **Capacity.** The medium WR-TCN scored 1.3616 with 1/5 eligible folds. The retained small screening reference scored 1.7069 with 0/5, but budgets/heads differ, so this is not a clean width-only causal contrast. Neither result beat the matched PPN reference (0.9129); expansion is not recommended.
7. **IMU gain.** Removing IMU changed matched-budget composite from 0.9129 to 0.8855 (improvement +0.0274). Thus these ablations do not support a stable IMU gain. `remove_imu` and `pressure_only` share one execution because pressure and IMU are the only two learned modalities. Removing physics-deviation regularization also improved composite to 0.8455, so that regularizer is not a supported gain in this reduced-budget analysis.
8. **GlobalBlend, SafeGate, and the physical anchor.** Raw learned, GlobalBlend, shrinkage, cross-fitted SafeGate, leaky/full anchors, and the bounded anchor are retained in Tables 6 and 6b. The bounded anchor won on source-only validation (0.7720 versus 0.7894 for GlobalBlend) and was frozen before outer labels.
9. **ADVIO height improvement.** Yes for 16-s RMSE: 0.3741 m versus 0.4219 m, with mean paired difference -0.0478 m and CI [-0.0916, -0.0095]. However terminal error worsened to 0.7860 m versus 0.6245 m.
10. **Fusion improvement.** No versus fixed physics: ATE was 0.8025 m versus 0.7763 m and the paired CI crossed zero. It remained clearly better than VIO-only, with mean paired difference -0.3542 m and a fully negative CI.
11. **PerfLoc preservation.** Interval-pooled MAE was slightly better (0.2647 m versus 0.2679 m), but the primary equal-run macro MAE was materially worse (0.3415 m versus 0.2608 m). Four per-run rows are primary; the 388 intervals are not treated as independent experiments.
12. **Tier.** The locked result is Tier C; thresholds were not revised.
13. **Main source of improvement.** At the final postprocessing stage, the bounded cumulative physical anchor improved validation composite over GlobalBlend by 0.0174; this is the clearest supported safety/selection gain. Within the matched 20-epoch/one-seed training ablations, the largest validation degradation relative to `full_selected_configuration_matched_budget` was `no_terminal_loss` (+0.0741 composite-score units). A negative degradation would mean none of the tested removals supported a positive contribution.
14. **Failures.** The worst screening families were wr_mlp_small, wr_tcn_small, w_e2e. They remain in the ranking and are not deleted; failure is interpreted through source accuracy, mismatch, terminal, fusion, and capacity rather than best-seed cherry-picking.
15. **Publication recommendation.** The Tier C result supports a source-domain accuracy/safety analysis or follow-up paper, but not replacement of the current physical baseline in the main paper's general cross-domain or fusion claim. If integrated, it must be labeled exploratory and must retain the terminal, fusion, and run-macro regressions.

## Statistical and leakage audit

The independent ADVIO unit is a complete sequence; fusion uses 22 sequences. PerfLoc uses four collection runs. Confirmatory Holm adjustment covers height versus physics, fusion versus physics, and fusion versus VIO-only. All three seeds, including the worst seed, are reported. No final result was used to refit a model, coefficient, gate, anchor, normalizer, or threshold. The metric-bearing final run ordinal is one, and `results/final_locked` refuses overwrite.

Before that valid run, the first final command failed during PerfLoc cache construction because millisecond-resolution application timestamps collided. It produced no ADVIO, PerfLoc, or fusion performance metric. The technical amendment restored the already-existing high-resolution `sensor_timestamp_local_s` event clock and changed no model, loss, checkpoint, beta, Dmax, validation score, fusion calibration, or reference-label-dependent choice. Amendment hashes and the archived failed attempt are retained under `audit/final_lock_amendments/`; its recorded outcome is `cache-build failure before any final performance metric was produced`.

The first three-worker ablation attempt was separately killed by the server's 2-GiB cgroup (foreground exit 137). Partial artifacts and the pre-retry manifest were archived. The retry changed only in-memory row storage and, for PPN losses with exactly zero consistency weight, omitted the mathematically unused second view/forward pass. Compact-row batches and zero-consistency PPN gradients passed exact equivalence checks. The retry used one worker, never loaded outer/PerfLoc labels, and did not modify or rerun `final_locked`.

The worst 16-s sequence case was `advio-17` with candidate-minus-physics RMSE +0.1109 m. The worst fusion regression was `advio-19` at +0.1597 m. The highest-error native PerfLoc run was `perfloc-additional-as5-2017111702` with MAE 0.4993 m. These cases are retained in the machine-readable per-sequence/per-run files and representative plots.

## Artifacts

Tables 1--7 plus the postprocessor comparison are under `tables/`; the ten requested figures plus the anchor comparison are under `figures/`. Per-sequence, per-run, ablation, raw statistics, blind predictions, evaluated predictions, fusion pairs, terminal details, rate robustness, efficiency, logs, checkpoint provenance, technical amendments, and failure manifests remain machine-readable in this experiment directory.

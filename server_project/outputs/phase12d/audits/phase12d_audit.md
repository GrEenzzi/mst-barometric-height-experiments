# Phase 12D Pre-Modification Audit

Audit date: 2026-08-05 (Asia/Shanghai)

## Protected state and scope

- Canonical experiment repository: `/root/autodl-tmp/baro_height_fusion`
- Canonical repository HEAD: `f47947d07b8c3689d68c5b2c5b4b65058d69b642`
- Canonical repository status before Phase 12D: clean
- Local code mirror used for editing: `/Users/yrw/Documents/imu+气压计科研/.phase12c_edit`
- Local manuscript project: `/Users/yrw/Documents/imu+气压计科研/latex_paper`
- Main source: `latex_paper/main.tex`
- Supplement source: `latex_paper/supplement.tex`
- Protected Phase 12C outputs: `outputs/phase12c/` (read-only for this revision)
- New experiment and analysis outputs: `outputs/phase12d/`

The server copies of `scripts/run_phase12c_fusion.py`, `scripts/run_advio_height_fusion.py`, `src/barofusion/fusion/robust_solver.py`, and `configs/experiments/phase12c_factorial.yaml` have the same SHA-256 values as the local Phase 12C mirror. No Phase 12C checkpoint, prediction, metric, audit, log, figure, or report will be overwritten.

## Pipeline inventory

| Function | Script or configuration |
|---|---|
| ADVIO fold construction | `scripts/build_splits.py`; frozen split `splits/advio_grouped_cv.yaml` |
| Historical ADVIO mean training | `scripts/train_advio.py`; `configs/experiments/phase6_advio_cv.yaml` |
| Historical residual-rate training/evaluation | `scripts/train_phase8_5.py`, `scripts/evaluate_phase8_5.py`; `configs/experiments/phase8_5_domain_diagnostics.yaml` |
| Historical 0.5-Hz transfer training | `scripts/run_phase11_7_training.py`; `configs/experiments/phase11_7_rate_transfer.yaml` |
| Factorial DU/DB/RU/RB training | `scripts/run_phase12c_factorial_training.py`; `configs/experiments/phase12c_factorial.yaml` |
| Factorial inference and sequence aggregation | `scripts/evaluate_phase12c_factorial.py` |
| Common fusion backend | `scripts/run_advio_height_fusion.py`; `configs/experiments/phase10a_advio_fusion.yaml` |
| Phase 12C fusion orchestration | `scripts/run_phase12c_fusion.py` |
| Bootstrap, Wilcoxon, Holm, and fusion table generation | `scripts/run_phase12c_fusion.py` |
| Factorial sequence-cluster bootstrap | `scripts/evaluate_phase12c_factorial.py` |
| Event-count mechanism statistics | `scripts/run_phase11_statistics.py`; `configs/analysis/phase11_7_accumulation.yaml` |
| PerfLoc zero-shot evaluation | `scripts/evaluate_perfloc_zero_shot.py`, `scripts/evaluate_phase8_5.py`, `scripts/run_sampling_rate_sweep.py` |
| Sparse adaptation | `scripts/run_perfloc_few_shot.py`; `configs/experiments/phase9a_few_shot.yaml`; `splits/phase9_few_shot_protocol.yaml` |
| Uncertainty training/evaluation | `scripts/train_advio_uncertainty.py`, `scripts/evaluate_advio_uncertainty.py`; `src/barofusion/models/uncertainty_heads.py`; `src/barofusion/calibration/variance_calibration.py` |

## Frozen ADVIO fusion sequences

The five test folds contain 23 sequences. `advio-23` is the preregistered tracking-invalid stress sequence and is excluded from the main fusion estimand. The 22 main sequences are:

`advio-01`, `advio-02`, `advio-03`, `advio-04`, `advio-05`, `advio-06`, `advio-07`, `advio-08`, `advio-09`, `advio-10`, `advio-11`, `advio-12`, `advio-13`, `advio-14`, `advio-15`, `advio-16`, `advio-17`, `advio-18`, `advio-19`, `advio-20`, `advio-21`, and `advio-22`.

## Model-family and checkpoint mapping

| Manuscript name | Configuration and checkpoint family | Training signature | Downstream use |
|---|---|---|---|
| Historical-Direct (H-Direct) | Native: `outputs/checkpoints/phase6/screening/barometer_mlp/{fold}/seed_{seed}/best_checkpoint.pt`; 0.5-Hz: `outputs/checkpoints/phase11_7/causal_0p5hz/barometer_mlp_direct/{fold}/seed_{seed}/best_checkpoint.pt` | 2 complete sequences/batch, 80 epochs maximum, patience 12 | Historical transfer, PerfLoc, mechanism; reused by Factorial-DU |
| Historical-Rate-QT (H-Rate-QT) | Native: `outputs/checkpoints/phase8_5/bounded_residual_rate/{fold}/seed_{seed}/best_checkpoint.pt`; 0.5-Hz: `outputs/checkpoints/phase11_7/causal_0p5hz/bounded_residual_rate/{fold}/seed_{seed}/best_checkpoint.pt` | 16 complete sequences/batch, 20 epochs maximum, patience 5 | Historical transfer, PerfLoc, mechanism, historical fusion |
| Factorial-DU | `outputs/phase12c/checkpoints/direct_unbounded/{train_rate}/{fold}/seed_{seed}/best_checkpoint.pt` | Matched 2-sequence/80-epoch/patience-12 signature; imports H-Direct weights after an explicit training-signature check | Factorial Table VI and fusion Table VIII |
| Factorial-DB-QT | `outputs/phase12c/checkpoints/direct_bounded/{train_rate}/{fold}/seed_{seed}/best_checkpoint.pt` | Matched factorial signature | Factorial Table VI and fusion Table VIII |
| Factorial-RU | `outputs/phase12c/checkpoints/rate_unbounded/{train_rate}/{fold}/seed_{seed}/best_checkpoint.pt` | Matched factorial signature | Factorial Table VI and fusion Table VIII |
| Factorial-RB-QT | `outputs/phase12c/checkpoints/rate_bounded/{train_rate}/{fold}/seed_{seed}/best_checkpoint.pt` | Matched factorial signature | Factorial Table VI and prespecified learned method in fusion Table VIII |

The historical H-Rate-QT versus H-Direct comparison changes training settings, physical-time composition, and the scaled-tanh head. It is a motivating observation, not a component-isolating contrast.

## Current seed-by-sequence fusion coverage

All rows below refer to the 22 main sequences and the three seeds 260730, 20260731, and 314159.

| Method in Phase 12C artifact | 260730 | 20260731 | 314159 | Valid total |
|---|---:|---:|---:|---:|
| VIO-only | 22/22 | 22/22 | 22/22 | 66/66 |
| Fixed physics/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Historical-Direct/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Factorial-DU/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Factorial-DB-QT/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Factorial-RU/static | 22/22 | 22/22 | 21/22 | 65/66 |
| Factorial-RB-QT/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Full/static | 22/22 | 22/22 | 22/22 | 66/66 |
| Full/dynamic | 22/22 | 22/22 | 21/22 | 65/66 |
| Full/shuffled | 22/22 | 22/22 | 22/22 | 66/66 |
| Full/constant | 22/22 | 22/22 | 22/22 | 66/66 |

The two nonvalid rows contain finite ATE values but are marked as failures because Huber IRLS reached the configured 100-iteration limit without satisfying the strict absolute solution-change tolerance of `1e-6`:

- Factorial-RU, seed 314159, `advio-11`: ATE 0.346022 m, `robust_irls_nonconvergence`.
- Full/dynamic, seed 314159, `advio-14`: ATE 1.867010 m, `robust_irls_nonconvergence`.

The Phase 12C summarizer filters `failure_rate != 0`, causing the imbalance. The values must not be silently reclassified; Phase 12D will retain the same objective and tolerance, record an iteration trace, and extend only the numerical iteration allowance needed to reach the same fixed point. Coverage checks will fail hard unless every three-seed method is 66/66.

## Current estimand and Holm defects

`scripts/run_phase12c_fusion.py` computes the displayed ATE by first averaging each seed across available sequences and then averaging seeds, but computes paired deltas after seed averaging within each sequence. These differ when coverage is 65/66. Phase 12D will use one sequence-first estimand everywhere:

`A_bar[m,i] = mean_s A[m,i,s]`, `ATE[m] = mean_i A_bar[m,i]`, and `Delta[m] = mean_i(A_bar[m,i] - A_physics[i])`.

Bootstrap confidence intervals, Better/VIO counts, and Wilcoxon tests will use the same 22 paired sequence values. Seed dispersion will be reported as population SD (`ddof=0`) consistently with the archived three-seed convention and will be labeled explicitly.

The current Holm family contains 18 tests: each of nine nonbaseline method rows is tested against VIO-only and fixed physics/static. It includes duplicate Historical-Direct and Factorial-DU tests. The Phase 12D confirmatory family will be frozen before analysis to exactly three comparisons: fixed physics/static versus VIO-only; Factorial-RB-QT/static versus VIO-only; and Factorial-RB-QT/static versus fixed physics/static. All other comparisons will be exploratory with raw p-values and paired CIs.

## Bound provenance

- Existing q_max tables: `outputs/phase12c/audits/qmax_values.csv`, `outputs/phase12c/audits/qmax_source_audit.csv`, and `outputs/phase12c/metrics/qmax_values.csv`.
- Existing factorial manifest and checkpoint hashes: `outputs/phase12c/metrics/factorial_training_manifest.csv`.
- Direct r_max rule: per fold and training view, NumPy linear 95th percentile of eligible source-training `abs(residual_target_m)`, no secondary clipping.
- Rate q_max rule: per native fold, NumPy linear 95th percentile of `abs(residual_target_m)/max(delta_t_s, 0.001)`, clipped to [0.01, 0.50] m/s. The 0.5-Hz rate-training branch reuses the matching native-fold value.
- The direct and rate bounded branches therefore use asymmetric source-bound policies. Bounded-branch contrasts cannot be interpreted as a pure time-scaling causal effect. The unbounded DU-versus-RU contrasts are the cleanest evidence for the direction of the time-scaling effect.

Phase 12D will reconstruct r_max event counts and hashes from the actual source-training rows and join them with the preserved q_max/checkpoint provenance in `phase12d_bounds.csv`.

## Secondary analyses and reproducibility status

### 0.25-Hz stress view

Complete. There are 120 expected and 120 present 0.25-Hz factorial prediction files (four conditions by two train views by five folds by three seeds). At 16 s, all 24 model/train-view/seed cells cover five folds and all 23 ADVIO sequences with finite RMSE. The stress view can be retained and tabulated in the supplement.

### OOD and source-fold-disagreement gates

Recoverable. The implementation is in `scripts/evaluate_phase8_5.py` and `src/barofusion/evaluation/domain_shift.py`; frozen thresholds are in `outputs/predictions/phase11/phase11_source_gate_thresholds.json`. The OOD score is the feature-average of excess absolute z-score beyond 3 plus a source 1--99% range indicator. The disagreement score is the standard deviation of the five source-fold correction predictions. For score x and source validation threshold t, the gate is `exp(-max(x-t,0)/t)` and the prediction is `physics + gate * learned_correction`. Thresholds are fitted on ADVIO only, target labels are not used, and fallback rate is the observed fraction with near-zero gate in the archived metrics. These methods can remain if this definition and the seed-specific thresholds are supplied in the supplement.

### Sparse adaptation

Recoverable. Configuration and support identities are frozen in `configs/experiments/phase9a_few_shot.yaml` and `splits/phase9_few_shot_protocol.yaml`; outputs include `outputs/metrics/phase9a_few_shot.csv`, `phase9a_support_draw_sensitivity.csv`, `phase9a_parameter_stability.csv`, and `outputs/audits/phase9a_support_query_audit.csv`. Adaptation is analytic ridge regression over low-dimensional physical/rate parameters, not neural fine-tuning; optimizer, learning rate, and gradient steps are therefore not applicable. Ridge is selected from {0.01, 0.1, 1, 10, 100} using other PerfLoc collection runs only. K=1/3/5 uses a chronological nested prefix plus five fixed random sensitivity draws; no best draw is selected. Query interval identity, anchor pair, and temporal overlap with support are all excluded. Results cover four collection runs/devices.

### Dynamic covariance

Recoverable. The heteroscedastic head is Linear(D,32)-SiLU-Linear(32,1). Its unconstrained scalar is clipped to [-12,8] and transformed to variance as `softplus(raw)+0.01^2`; it is not a precision head and the archived `unconstrained_log_variance` column name is only a historical label. Training uses sequence-normalized Gaussian NLL for event, event-count horizon, time-duration horizon, and direct-horizon terms. Validation-only multiplicative calibration uses the analytic Gaussian-NLL scale `alpha = mean(error^2/raw_variance)`, clipped to [0.05,20]. Fusion inserts the calibrated event variance as each barometric increment-factor variance, then clips it to [0.0025,4] m^2 and raises anomaly-tagged factors to at least 0.25 m^2. The shuffled control permutes calibrated variances within each test sequence while preserving means and the variance marginal distribution. The constant control uses the mean calibrated dynamic variance on that fold's validation events. Definitions and limitations can be retained in the supplement.

## Pre-modification decisions

1. Do not add a B*tanh(g/B) head, rerun symmetric bound-policy sensitivity, or extend PerfLoc/mechanism experiments to all factorial models.
2. Rename bounded models as source-quantile-scaled tanh (QT) models. The implemented output is `B*tanh(raw)`, so the head changes magnitude and gradients throughout the operating range; it is not a pure saturation-only intervention.
3. Treat historical transfer, PerfLoc, and mechanism results as descriptive evidence for the combined H-Rate-QT design, not factorial attribution.
4. Retain 0.25-Hz, gates, sparse adaptation, and dynamic covariance because their code, configuration, thresholds, support identities, controls, and result artifacts are recoverable.
5. Repair the two solver nonconvergences in an isolated Phase 12D evaluation, regenerate all fusion statistics from row-level artifacts, and require explicit 66/66 coverage.
6. Rebuild the confirmatory family from an independent YAML file before reading adjusted results.

## Unresolved items at audit close

No required checkpoint, configuration, fold definition, gate threshold, support draw, covariance definition, or 0.25-Hz prediction is missing. The only unresolved numerical item is how many additional Huber IRLS iterations the two finite nonconverged cases require. Phase 12D will record this through a targeted trace before accepting the replacement evaluations.

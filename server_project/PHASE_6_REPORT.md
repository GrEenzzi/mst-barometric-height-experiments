# Phase 6 Report: ADVIO-only residual mean learning

## Decision

**Conditional Go.** Phase 6 demonstrates a reproducible residual-learning signal over fixed and train-only calibrated physics, and the multi-horizon objective is useful. It does **not** establish that the full IMU TCN + causal GRU model is better than the learned barometer-only or independent-event baselines. Phase 7 was not started.

All screening results in this report use **one seed** (`260730`) per outer fold. They are development/screening results, not final five-seed paper results. The pre-registered three-seed repeat condition was not met, so no three- or five-seed expansion was run.

## Scope and leakage controls

Phase 6 predicts only the mean event residual

`r_k = delta_h_reference_k - delta_h_phy_k`

and combines it with fixed physics as

`delta_h_hat_k = delta_h_phy_k + r_hat_k`.

The physical backbone uses `R_d=287.05 J/(kg K)`, `g=9.80665 m/s^2`, and `T0=288.15 K`. Phase 4 fitted scale/drift parameters were not used to construct learning targets. No variance head, NLL, PerfLoc training, few-shot calibration, VIO fusion, or Phase 7 work was performed.

Leakage controls enforced in code and tests:

- the Phase 5 frozen 5-fold grouped split is used unchanged;
- each fold's frozen train-only normalizer is loaded and hash-checked;
- complete validation sequences select the best checkpoint and early stopping epoch;
- test labels are read only after model selection;
- causal pressure features use only current and previous events;
- each IMU interval ends at the current pressure event, with masked causal convolution and masked pooling;
- the causal GRU starts from zero independently for every sequence;
- sequence/device identifiers are metadata only, not model inputs;
- train-only scale and scale+drift baselines remain frozen on each test fold.

## Server and preflight

Phase 6 started from the required clean commit `ffb7a8befae31fb9dd16ea2be4771f44c7e21745` in `/root/autodl-tmp/baro_height_fusion` on `autodl-container-71f24fb92a-2c7ed3da`.

The server provides one NVIDIA GeForce RTX 3080 Ti with 12,288 MiB VRAM and NVIDIA driver `580.76.05` (`nvidia-smi` compatibility CUDA 13.0). The project virtual environment initially contained CPU-only PyTorch `2.13.0+cpu`; only the isolated project environment was updated to PyTorch `2.5.1+cu124`. Final run provenance records CUDA 12.4 and the RTX 3080 Ti. The system Python and global environment were not modified.

Both the processed data and persistent read-only ADVIO source paths were accessible. The frozen split SHA-256 is `2f4413579815f4a5ed3769a98ff0df63d561246c38cb430b5ba8d343fb466012`. The initial full test suite passed before implementation.

During the first real GPU smoke run, checkpoint loading exposed that `map_location=cuda` also mapped the saved CPU RNG tensor to CUDA. Restoration now explicitly moves CPU and CUDA RNG states to CPU before calling the corresponding PyTorch setters. A GPU checkpoint-resume regression test was added. The repaired clean smoke completed successfully.

## Implementation

The implemented pipeline includes:

- a causal TCN interval encoder with an explicit padding mask and masked mean/max pooling;
- 13 causal event features, including log pressure ratio, pressure difference/rate, fixed physical height, real `delta_t`, previous `delta_t`, elapsed time, causal rolling pressure statistics, anomaly/validity flags, and IMU coverage;
- a causal event GRU whose hidden state is reset at every sequence boundary;
- a scalar residual-mean head only;
- sequence-balanced Huber event loss plus event-count `H={1,2,4,8}` and time-duration `tau={2,4,8,16}s` cumulative losses;
- sequence/horizon-balanced loss aggregation so long sequences and overlapping windows do not dominate;
- deterministic training, best/last checkpoints, validation histories, full RNG state, resume support, and CPU/GPU inference;
- per-event diagnostic predictions and macro-sequence/micro-event evaluation.

Parameter counts:

| Learned variant | Parameters |
|---|---:|
| Barometer-feature MLP | 3,625 |
| Independent event model | 14,353 |
| Full causal TCN + GRU | 50,833 |
| Full without multi-horizon loss | 50,833 |

The full model is well below the 500k limit and does not output a variance.

## Training protocol and completion

The repaired smoke used one fold, one seed, one epoch, and limited batches. It completed a forward/backward pass, wrote best/last checkpoints, restored the checkpoint, and produced 756 held-out event predictions. The single-fold complete development run stopped after 40 epochs with best epoch 27 and improved the fold's macro multi-horizon RMSE from 0.2179 m (fixed physics) to 0.1668 m.

Screening completed all 20 registered learned runs: 5 outer folds x 4 variants x 1 seed. No run produced stderr, NaN, OOM, or an incomplete artifact set. Epoch ranges reflect validation-only early stopping:

| Variant | Runs | Epoch range | Median epochs |
|---|---:|---:|---:|
| Barometer MLP | 5 | 29-80 | 64 |
| Independent event | 5 | 44-80 | 77 |
| Full | 5 | 40-71 | 53 |
| Full without multi-horizon | 5 | 25-43 | 33 |

Each run stores its configuration snapshot, split/normalizer hashes, seed, Git commit, PyTorch/CUDA/GPU metadata, validation history, best and last checkpoint, stdout/stderr, summary, and test predictions. Screening checkpoints record experiment-code commit `912df7e7edb508bfe83df6468b258942b6d0af5b`.

## Main results

The tables below average **macro-sequence metrics over the five outer folds**. Every one of the 23 eligible ADVIO sequences appears in a test fold exactly once. Seed count is 1 per fold.

### Native pressure-event metrics

| Model | MAE (m) | RMSE (m) | P95 (m) | Direction accuracy | Mean abs. accumulated drift (m) |
|---|---:|---:|---:|---:|---:|
| Fixed physics | 0.0683 | 0.1022 | 0.2086 | 0.618 | 0.727 |
| Train-only scale | 0.0649 | 0.0993 | 0.1997 | 0.618 | 0.981 |
| Train-only scale+drift | 0.0650 | 0.0993 | 0.1999 | 0.688 | 0.982 |
| Barometer MLP | **0.0573** | 0.0950 | 0.1987 | 0.684 | **0.576** |
| Independent event | 0.0591 | 0.0948 | 0.1952 | 0.698 | 0.608 |
| Full TCN + GRU | 0.0583 | **0.0934** | **0.1907** | 0.735 | 0.688 |
| Full without multi-horizon | 0.0595 | 0.0940 | 0.1952 | **0.749** | 1.078 |

The full model lowers event RMSE by 8.7% relative to fixed physics and 5.9% relative to train-only scale+drift. It has the best event RMSE and P95, but not the best event MAE or accumulated drift. Its absolute terminal net-height error averaged 0.807 m, worse than fixed physics at 0.429 m and the barometer MLP at 0.366 m.

### Multi-horizon metrics

Mean over both horizon families and all registered horizons:

| Model | MAE (m) | RMSE (m) | Direction accuracy |
|---|---:|---:|---:|
| Fixed physics | 0.1940 | 0.2661 | 0.672 |
| Train-only scale | 0.1985 | 0.2733 | 0.672 |
| Train-only scale+drift | 0.1989 | 0.2738 | 0.685 |
| Barometer MLP | **0.1472** | **0.2299** | 0.684 |
| Independent event | 0.1569 | 0.2315 | 0.685 |
| Full TCN + GRU | 0.1616 | 0.2347 | 0.703 |
| Full without multi-horizon | 0.1874 | 0.2643 | **0.712** |

The full model beats fixed physics and train-only scale+drift on mean multi-horizon RMSE in 5/5 folds. It also beats the no-multi-horizon ablation in 5/5 folds, supporting the cumulative training objective. However, it beats the barometer MLP in only 1/5 folds and the independent-event model in only 2/5 folds.

At the longest requested horizons:

| Horizon | Fixed physics RMSE | Barometer MLP RMSE | Independent-event RMSE | Full RMSE | No-multi-horizon RMSE |
|---|---:|---:|---:|---:|---:|
| Event count H=8 | 0.3550 | **0.2975** | 0.3006 | 0.3050 | 0.3505 |
| Time duration 16 s | 0.4203 | **0.3597** | 0.3657 | 0.3866 | 0.4936 |

The full model improves H=8 over fixed physics in 5/5 folds and 16 s in 4/5 folds, but both learned core baselines have lower average error at these long horizons.

### Fold and sequence consistency

- Full improves mean multi-horizon RMSE over fixed physics in 5/5 folds.
- Full improves accumulated drift over fixed physics in only 2/5 folds.
- At the complete-sequence level, full improves native-event RMSE over fixed physics for 19/23 sequences.
- It improves sequence accumulated drift for 11/23 sequences.
- It improves sequence event RMSE over barometer MLP for 15/23 sequences and over independent-event for 17/23, but the folds where it loses contain larger errors and dominate the macro magnitude.
- ADVIO-23 remains included for height learning while ARKit is unused. Its full-model event RMSE is 0.0588 m versus 0.0835 m for fixed physics; this does not change its VIO ineligibility.

The improvement over fixed physics is therefore not driven by only one sequence, but the long-term drift benefit is not fold-stable.

## Residual diagnostics

For the full model, mean within-sequence lag-1 residual autocorrelation decreases from 0.5412 for raw physics to 0.4700 after correction, a relative reduction of about 13%. Mean absolute lag-1-to-8 autocorrelation decreases only from 0.2200 to 0.2119 (about 3.7%), leaving substantial slow error structure.

Diagnostic plots cover corrected residual versus elapsed time, physical height, and real `delta_t`; residual by sequence; cumulative drift; and lag 1-8 autocorrelation. Per-event CSV predictions preserve fold, seed, sequence/event identifiers, timestamps, physical/reference changes, target/predicted residuals, final predictions, real `delta_t`, and quality flags.

## Conditional-repeat gate

The pre-registered gate required all four majority-of-five conditions. Observed counts were:

| Condition | Folds satisfied |
|---|---:|
| Full beats fixed physics on multi-horizon RMSE | 5/5 |
| Full beats fixed physics on accumulated drift | 2/5 |
| Full beats barometer MLP on multi-horizon RMSE | 1/5 |
| Full beats independent-event on multi-horizon RMSE | 2/5 |

The gate failed. No conditional three-seed repeat and no final five-seed experiment were run. Single-seed screening values must not be used in a final paper table.

## Tests and artifact validation

Final full-suite result: **105 passed in 6.20 s**.

Coverage includes causality, padding/mask invariance, GRU state reset, absence of target leakage, train-only normalizer behavior, validation-only early stopping, event/time horizon distinction and accumulation, sequence/horizon-balanced losses, checkpoint resume including CUDA RNG restoration, CPU/GPU inference shape consistency, fixed-physics combination, ADVIO-23 height eligibility, and raw/processed data protections.

All 20 screening runs have non-empty run summaries, best checkpoints, last checkpoints, and prediction files. All per-run and worker stderr logs are empty. Generated predictions, checkpoints, metrics, figures, and logs remain ignored experiment artifacts rather than Git-tracked data.

## Interpretation and recommendation

Phase 6 supports these conclusions:

1. Residual mean learning is feasible and improves fixed physics across sequences and multi-horizon folds.
2. The multi-horizon objective is valuable: it consistently outperforms the otherwise identical event-only training ablation.
3. The current IMU interval encoder and causal GRU do not provide robust improvement over simpler learned baselines.
4. The corrected residual remains autocorrelated, and terminal/accumulated drift is not consistently improved.
5. The strongest current mean baseline is the barometer-feature MLP for macro multi-horizon and accumulated-drift metrics, while the full model has the best event RMSE/P95 and direction accuracy among models trained with the full loss.

The recommended status is **Conditional Go**, with the following conditions before treating the full architecture as the mean backbone of a later phase:

- retain the barometer MLP and independent-event models as mandatory primary learned baselines;
- audit IMU interval timing/magnitude features and GRU contribution using the frozen folds;
- optimize only on complete validation sequences and macro multi-horizon/drift criteria;
- require multi-seed confirmation before any final claim;
- do not present Phase 6 screening values as final paper results.

Phase 6 is complete and stops here pending user confirmation.

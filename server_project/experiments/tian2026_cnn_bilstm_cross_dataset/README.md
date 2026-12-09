# Adapted CNN-BiLSTM coarse–fine baseline (Tian et al., 2026)

This directory is one isolated cross-dataset experiment. It adapts the
lightweight parallel-CNN/BiLSTM coarse–fine idea of Tian et al. to the exact
six-channel inertial information budget and relative-height estimand of this
project. It is **not** an exact reproduction of the complete 3D-IMB-APDR
system: magnetometer processing, step-height-specific logic, and AEKF fusion
are intentionally absent.

The estimator is

```text
relative-height prediction = fixed hypsometric increment
                           + unconstrained CNN-BiLSTM IMU residual
```

No existing PPN-Affine checkpoint, prediction, statistic, or manuscript file
is modified.

## Locked execution order

1. `dataset_interval_sequence.py --build-advio-cache`
2. Train all 5 folds x 3 seeds with `train_baseline.py`.
3. Run `eval_advio.py`.
4. Run tests and `freeze_baseline.py`; this writes the immutable protocol and
   SHA-256 manifest.
5. Only after step 4, run `eval_perfloc_blind.py`. It reads no reference
   quantity, exports predictions, and hashes the blind CSV.
6. Run `score_perfloc.py`; this is the first code path that opens PerfLoc
   references.

The source-domain split, fixed-pressure equation, PerfLoc inventory, and
external ensemble rule are recovered in `protocol_recovery.md` and
`external_ensemble_rule.md`. Final metrics are under `results/`; the diagnostic
figure is under `figures/` and is not inserted into any paper.


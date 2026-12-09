# Phase 12C q_max Recovery Report

All 30 formal bounded residual-rate checkpoints (five folds, three seeds, two
training-rate views) contain the exact executed bound in
`checkpoint.provenance.b_max_mps_source_only`. Recovery status is therefore
`exact_metadata`, not inference from model outputs.

The native bounds reproduce exactly from ADVIO source-training events using
`abs(residual_target_m) / max(delta_t_s, 0.001)`, NumPy's `method="linear"`
95th percentile, and clipping to `[0.01, 0.50]` m/s. Historical 0.5-Hz
training explicitly reused the matching native-fold bound, as recorded by
`q_max_policy=fixed_from_matching_native_fold_checkpoint`.

Fold values: `{"advio_outer_0": 0.1943076808156376, "advio_outer_1": 0.17065271698374715, "advio_outer_2": 0.16367432804601592, "advio_outer_3": 0.1781328000958642, "advio_outer_4": 0.19861630110634354}`.

Prediction reproduction used each archived checkpoint, reconstructed model
configuration, train-rate normalizer, and archived validation view. The
maximum absolute difference is recorded in `qmax_prediction_reproduction.csv`
and is required not to exceed `1e-9`.

No legacy residual-rate result is classified as non-reproducible, and no
legacy result is overwritten. Phase 12C nevertheless trains the unmatched
factorial conditions under one common protocol to remove the comparison
confound.

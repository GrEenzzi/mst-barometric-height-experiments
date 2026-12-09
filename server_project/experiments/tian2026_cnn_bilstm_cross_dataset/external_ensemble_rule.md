# External source-model ensemble rule

The frozen PPN-Affine final runner produces one PerfLoc prediction from each of
the five ADVIO source folds and each of the three fixed seeds. Its primary
external prediction groups by interval identity and takes the arithmetic mean
of the resulting 15 model predictions directly; it does not select a target
fold, weight a source model using PerfLoc, or calibrate on PerfLoc labels.

`Tian2026-CNNBiLSTM-CF` reproduces that convention exactly: it applies each
fold's own inner-training normalization, runs its three seed checkpoints, and
equally averages all 15 final coarse–fine height predictions.


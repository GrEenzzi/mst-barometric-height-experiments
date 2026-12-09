# Cross-dataset generalization report

## A. ADVIO source-domain performance

The native held-out 16-s complete-sequence macro RMSE was
0.421939 m for fixed
hypsometric, 0.426679 m
for Tian2026-CNNBiLSTM-CF, and
0.374147 m for PPN-Affine.

## B. PerfLoc zero-shot performance

The four-run macro MAE was 0.260765 m,
0.275709 m, and 0.341518 m,
respectively. The interval-pooled MAEs were
0.267903 m,
0.270743 m, and
0.264653 m.

## C. Run-by-run results

The complete numerical table is `perfloc_run_results.csv`; the four runs, not
the 388 intervals, are the independent external analysis units.

## D. Device-level results

The complete run/device table is `perfloc_device_results.csv`. PPN-Affine has
lower MAE than the adapted CNN-BiLSTM on 4 of
8 represented run/device rows.

## E. Frozen-number interpretation

PPN-Affine has lower run MAE on 2 of four runs. Relative to the
adapted CNN-BiLSTM, the exact CNN-minus-PPN four-run macro difference is
-0.065810 m and the PPN-Affine reduction is -23.869204% (a
negative value means PPN-Affine is worse). No baseline choice,
normalization, checkpoint, or hyperparameter used PerfLoc, and no
interval-level significance test was performed.

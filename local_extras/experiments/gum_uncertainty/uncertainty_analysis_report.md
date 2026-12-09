# Conditional uncertainty-propagation analysis report

## Scientific status

This is a new metrological analysis of the already frozen measurement functions. It did not train, tune, select, or reevaluate a model and did not change any existing empirical error metric. The uncertainty protocol was frozen and hashed before outer-test sensor inputs were propagated. No outer reference quantity value entered the propagation.

The reported quantity is the **conditional input-propagated standard uncertainty** `u_in(Y_hat)` associated with an individual relative-height estimate. It is not a complete combined standard measurement uncertainty because atmospheric model-form, timestamp accuracy, public-reference uncertainty, and neural-parameter uncertainty are not fully characterized.

## Main 16-s findings

- Fixed hypsometric: median `u_in = 0.2241 m`; 5th--95th percentile across 3257 windows `0.1861--0.2619 m`.
- Frozen PPN-Affine three-checkpoint ensemble, all included pressure and IMU components: median `u_in = 0.1524 m`; 5th--95th percentile `0.0342--0.2604 m`.
- PPN source-wise sensitivity: pressure-only median `0.1492 m`; IMU-only median `0.0033 m`. These nonlinear source-wise propagations are not claimed to be additive variance fractions.
- The conditional 16-s PPN input uncertainty is smaller than the frozen empirical 16-s RMSE of 0.3741 m. Characterized short-term sensor-input variation therefore does not explain all empirical discrepancy; atmospheric/model/generalization/reference effects remain outside `u_in`.

## Included components

Fold-specific empirical short-term pressure residual scale with event-lag AR(1) correlation, and a fold-specific 6x6 accelerometer/gyroscope residual covariance, all estimated only from inner-training low-motion intervals. Raw pressure and IMU streams were perturbed and all 34 frozen scalar features were recomputed before normalization, neural inference, three-checkpoint averaging, and application of the fixed foldwise local beta.

## Excluded or sensitivity-only components

Separate pressure quantization was excluded because no hardware step is unambiguously documented and the empirical residual already contains quantization effects. Timestamp accuracy, reference-quantity uncertainty, and neural-parameter uncertainty were excluded for lack of a defensible distribution. Atmospheric effective temperature was not assigned an arbitrary uncertainty and is reported only as normalized/frozen-path sensitivity in `temperature_sensitivity.csv`. Predictive variance remains a factor-covariance proxy.

## Analytical and Monte Carlo checks

The fixed hypsometric analytical propagation retained endpoint covariance. Across 13,741 windows, the median relative difference between analytical and 10,000-draw Monte Carlo standard uncertainties was 0.47% (95th percentile 1.38%). In the original 5,000-to-10,000 comparison, pass fractions were `u`: 0.994, lower endpoint: 0.428, and upper endpoint: 0.443. An execution amendment corrected the subset to exactly three windows per fold and horizon and extended it to 50,000 draws without changing the uncertainty model. In the 20,000-to-50,000 comparison, the standard-uncertainty pass fraction was 1.000; the lower and upper endpoint fractions were 0.517 and 0.483. Median endpoint changes were 0.45 and 0.57 mm, respectively. Thus `u_in` is numerically stable for the reported summaries, whereas the deliberately strict 0.5-mm/95% endpoint criterion remains unmet even after extension. Coverage-interval endpoints are retained as descriptive per-window outputs and are not used for the main quantitative conclusion; the criterion was not relaxed after inspection.

## Interpretation boundary

RMSE remains empirical error relative to available reference quantity values. Bootstrap intervals remain sampling uncertainty of aggregate performance estimates. Training-seed dispersion is algorithmic repeatability. None of these is relabelled as `u_in`. The existing paper conclusion is unchanged: PPN-Affine improves local error and sampling-view stability, benefits fusion versus VIO-only, and does not establish universal superiority over the physical comparator.

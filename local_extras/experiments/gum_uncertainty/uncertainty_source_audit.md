# Uncertainty-source audit for the frozen PPN-Affine measurement function

## Scope and decision rule

The measurand is the relative height

\[
Y_i=h(t_{b,i})-h(t_{a,i})
\]

over a specified physical-time interval. This audit concerns uncertainty associated with one estimated value `Y_hat_i`. It does not reinterpret empirical error against the public reference, sequence-bootstrap uncertainty of RMSE/MAE/ATE, training-seed variability, or the fusion factor-covariance proxy as measurement uncertainty.

Evidence was examined in this order: sensor-specific calibration/specification, dataset documentation tied to the recorded device, and repeatability information obtained only from the corresponding inner-training sequences. No outer-test reference quantity value was read when estimating the input components.

## Dataset and pipeline evidence inspected

- Frozen measurement implementation: `.accuracy_upgrade_edit/experiments/accuracy_upgrade/scripts/window_data.py`, `models.py`, `train_window.py`, `run_final_locked.py`, `common.py`, `build_cache.py`, and the frozen configuration/checkpoint hashes.
- Canonical processing: `.accuracy_upgrade_edit/src/barofusion/datasets/{advio,perfloc,canonical}.py`, all files in `src/barofusion/preprocessing/`, and `src/barofusion/physics/barometric_height.py`.
- ADVIO raw files on the read-only server dataset root: `advio-XX/iphone/{barometer,accelerometer,gyro}.csv`; processed `data/processed/advio/advio-XX/{barometer,imu,dense_reference}.parquet` and `metadata.json`.
- PerfLoc raw protobuf/metadata/scenario files and processed `data/processed/perfloc/<device-sequence>/{barometer,imu,anchors}.parquet` and `metadata.json`.
- Dataset documentation in `docs/DATA_SOURCES.md`, `ADVIO_FORMAT_OBSERVED.md`, `PERFLOC_FORMAT_OBSERVED.md`, `DATA_SCHEMA.md`, `EXPERIMENT_PROTOCOL.md`, and the source publications already cited by the manuscript.

## Influence-quantity decisions

| Influence quantity | Exact source and columns | Unit and time base | Recorded numerical representation | Verified specification? | Inner-training repeatability / correlation | Distribution decision | Disposition |
|---|---|---|---|---|---|---|---|
| ADVIO pressure | Raw `iphone/barometer.csv`: time, pressure, vendor altitude; processed `barometer.parquet`: `timestamp_s`, `timestamp_raw`, `pressure_raw`, `pressure_pa`, `dt_s` | Raw kPa, canonical Pa; ADVIO shared sequence clock in s | Text decimals vary by record; processed binary64 Pa. No unique hardware quantization step can be inferred from formatting alone. | Dataset identifies `Apple_iPhone_6S`, but neither raw metadata nor dataset documentation binds a calibration certificate or pressure-chip specification to the observations. | Yes. Fold-specific local-linear pressure residuals were estimated only in inner-training low-motion intervals. AR(1) event-lag correlation is retained. | Zero-mean Gaussian marginal with fold-specific robust sigma and AR(1) covariance, explicitly conditional on the empirical low-motion component. | **INCLUDED** |
| PerfLoc pressure | Raw Android type-6 `SensorReading.values[0]`; processed `barometer.parquet`: `pressure_raw`, `pressure_pa`, `application_timestamp_raw_ms`, `sensor_timestamp_raw_ns` | Raw hPa, canonical Pa; application clock ms and elapsed-realtime sensor clock ns | Protobuf floating value; no independently verified sensor quantization step | Device manufacturer/model is retained, but no exact pressure-chip identity or calibration document is supplied. Marketing specifications were not used. | Could be estimated descriptively, but the primary numerical study is ADVIO native fixed-duration propagation. | None assigned for the main study. | **EXCLUDED FROM PRIMARY ADVIO PROPAGATION** |
| Pressure quantization | Same raw pressure indications | kPa for ADVIO, hPa for PerfLoc | Storage precision is observable; hardware resolution is not unambiguously documented. | No | Any quantization effect is already present in the empirical residual component. | No separate rectangular component, avoiding double counting. | **EXCLUDED AS SEPARATE COMPONENT** |
| ADVIO pressure timestamp | Raw first CSV field; processed `timestamp_s`, `timestamp_raw`, `dt_s` | seconds on shared sequence clock | Raw text is commonly written to six decimal places, but representation resolution is not evidence of timing accuracy. | No timing-accuracy specification | Numerical event intervals are observed, but timestamp accuracy cannot be estimated from the data without an external clock. | No probability distribution assigned. | **EXCLUDED** |
| PerfLoc timestamps | Raw application timestamp and Android elapsed-realtime timestamp; processed `application_timestamp_raw_ms`, `sensor_timestamp_raw_ns`, `sensor_timestamp_local_s` | ms, ns, s | Integer ms and ns representations are explicit; accuracy and cross-clock uncertainty are not supplied. | Resolution yes; accuracy no | Not estimated | No distribution in the primary ADVIO study. | **EXCLUDED** |
| Accelerometer x/y/z | ADVIO raw `iphone/accelerometer.csv`; processed/cached `acc_x_mps2`, `acc_y_mps2`, `acc_z_mps2` | m/s2; ADVIO shared sequence clock | Six-decimal text in observed raw files; processed binary32/64 | Device known as iPhone 6S; no dataset-tied calibration certificate or exact sensor specification | Yes. Per-window linear trends are removed in inner-training low-motion intervals. | Zero-mean multivariate Gaussian empirical component; full 6x6 covariance is retained with gyro after local synchronization. | **INCLUDED, CONDITIONAL** |
| Gyroscope x/y/z | ADVIO raw `iphone/gyro.csv`; processed/cached `gyro_x_rps`, `gyro_y_rps`, `gyro_z_rps` | rad/s; ADVIO shared sequence clock | Six-decimal text in observed raw files; processed binary32/64 | Same limitation as accelerometer | Yes, jointly with accelerometer | Same empirical 6x6 model | **INCLUDED, CONDITIONAL** |
| Sampling-policy descriptor | `target_rate_hz` / `view_target_rate_hz`; native value `-1` | configured algorithmic descriptor | Exact configured value | Not a physical sensor input | Not applicable | Held fixed; no probability distribution | **EXCLUDED AS RANDOM QUANTITY** |
| Hypsometric dry-air constant `R_d` | Frozen source code/configuration | J kg-1 K-1 | Adopted value 287.05 | Algorithmic constant for the fixed comparator | Not estimated | Held fixed | **EXCLUDED AS RANDOM QUANTITY** |
| Gravitational constant `g` | Frozen source code/configuration | m s-2 | Adopted value 9.80665 | Algorithmic constant for the fixed comparator | Not estimated | Held fixed | **EXCLUDED AS RANDOM QUANTITY** |
| Atmospheric effective temperature `T_0` | Frozen source code/configuration | K | Adopted comparator value 288.15 | No synchronized ambient-temperature measurement in the common ADVIO/PerfLoc interface | Cannot be estimated defensibly from these files | No uncertainty distribution. Report `|dY/dT|` in m/K and optional finite-difference model sensitivity only. | **SENSITIVITY ONLY** |
| Reference trajectory / anchors | ADVIO raw `ground-truth/pose.csv` and processed `dense_reference.parquet`; PerfLoc Dots/scenario anchors and processed anchor tables | m and dataset clocks | Numerical values supplied, with no propagation-ready uncertainty columns | No complete numerical uncertainty supplied by the public datasets | Must not be estimated from test discrepancies | No distribution assigned | **EXCLUDED** |
| Neural parameters / training seed | Fifteen frozen checkpoints (five folds x three seeds) | algorithmic | Exact hashed state dictionaries | Frozen algorithm artifacts, not calibrated influence quantities | Three seeds characterize algorithmic repeatability only | Seeds are kept fixed and reported separately; they are not sampled as a GUM input. | **EXCLUDED FROM u_in** |
| Model-derived predictive variance | Frozen variance head and validation-static fusion covariance | m2 proxy after calibration | Deterministic model output | Not a calibrated measurement-uncertainty model | Existing covariance controls show no superiority | Not propagated as an input distribution | **EXCLUDED; FACTOR-COVARIANCE PROXY ONLY** |

## Low-motion estimation and classification

No dataset-provided stationary annotation independent of the height reference was found. Low-motion intervals are therefore identified only from inner-training IMU observations. Candidate intervals are non-overlapping native 16-s windows. Within each fold, the selected stratum is the lowest quintile of the mean within-fold ranks of accelerometer-norm MAD and gyroscope-norm median. No pressure value, reference height, outer-test sequence, or final error is used for selection.

Pressure is locally linearly detrended in each selected interval. The fold-specific robust scale is `1.4826 * MAD(residual)`. Lag-one correlation is estimated from the same residuals and represented as an event-index AR(1) covariance. For IMU, each axis is locally detrended; gyro is locally interpolated only to form synchronized residual tuples for covariance estimation, and the complete 6x6 covariance is retained. Extreme residual tuples beyond six marginal robust scales are excluded before covariance calculation.

These observations are not demonstrated to satisfy formal calibration repeatability conditions. The resulting pressure and IMU terms are therefore called **empirical short-term repeatability components under inner-training low-motion conditions**, not calibration-certified uncertainty and not formally labelled GUM Type A.

## Reference and traceability boundary

The uncertainty of the public dataset reference quantity values is not included because it is not supplied in a form that supports propagation. Atmospheric model-form uncertainty is likewise not included because synchronized ambient temperature and a defensible distribution are unavailable. The study therefore cannot claim a complete traceable uncertainty budget.

## Decision

The audit supports a numerical **conditional input-propagation** study using fold-specific empirical pressure and IMU components. Pressure quantization, timestamp accuracy, ambient-temperature uncertainty, reference uncertainty, and neural-parameter uncertainty are not fabricated. Temperature is handled only through normalized atmospheric-model sensitivity. The protocol is frozen before any outer-test propagation or optional reference merge.

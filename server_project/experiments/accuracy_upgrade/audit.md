# Accuracy Upgrade: Pre-Experiment Audit

Audit completed before implementation or training. The audit is read-only with
respect to the established Phase 6--12D artifacts. The repository was at commit
`f47947d07b8c3689d68c5b2c5b4b65058d69b642`; pre-existing Phase 12D working-tree
changes are outside this experiment and are preserved.

## Isolation and machine paths

- New experiment root: `experiments/accuracy_upgrade/` only.
- ADVIO raw root: `/root/autodl-tmp/datasets/ADVIO`.
- PerfLoc raw root: `/root/autodl-tmp/datasets/PerfLoc/raw/extracted`.
- Canonical processed root: `/root/autodl-tmp/baro_height_fusion/data/processed`.
- Established output root: `/root/autodl-tmp/baro_height_fusion/outputs` (read-only
  inputs for this experiment).
- Server GPU: NVIDIA GeForce RTX 3080 Ti, 12 GiB; PyTorch 2.5.1+cu124.

No existing checkpoint, metric, table, figure, manuscript, or LaTeX file will
be overwritten. Development writes only to `results/dev`; confirmatory writes
only to a previously absent `results/final_locked` directory.

## Canonical data

### ADVIO

Raw sequence streams are under each official sequence directory:

- `iphone/barometer.csv`: timestamped pressure;
- `iphone/accelerometer.csv` and `iphone/gyro.csv`: native IMU;
- `iphone/arkit.csv`: VIO;
- `ground-truth/pose.csv`: dense metric pose/height reference;
- `ground-truth/fixpoints.csv`: sparse annotations (not treated as formal
  supervision by the current pipeline).

Canonical sequences are `data/processed/advio/advio-01` through `advio-23`.
Each contains `barometer.parquet`, `imu.parquet`, `dense_reference.parquet`,
`vio.parquet`, `events.parquet`, and `metadata.json`. For `advio-01`, for
example, pressure has 230 rows over 0.149--255.789 s, IMU has 52,609 rows,
dense reference has 26,000 rows, and VIO has 15,589 rows. The canonical vertical
reference is `dense_reference.z_m`; preprocessing aligns it to pressure event
times as `reference_height_at_event_m`. VIO is kept separately and is only
interpolated to pressure timestamps for fusion.

Global ADVIO indexes are:

- `data/processed/indexes/baro_events.parquet`;
- `advio_event_horizons.parquet` (14,063 valid H=1/2/4/8 event horizons);
- `advio_time_horizons.parquet` (13,741 valid 2/4/8/16-s requested horizons).

The event index contains dataset/sequence/run/device identity, native pressure,
previous pressure, time gap, pressure derivative, raw-source IMU slice indexes,
fixed-physics increment, aligned reference increment, residual target, anomaly
flags, and validity/provenance fields. ADVIO-01--22 are eligible for the main
fusion analysis. ADVIO-23 has invalid ARKit tracking and is excluded from the
main fusion table, but remains in the frozen height/rate stress protocol.

### PerfLoc

Raw data are the official NIST PerfLoc additional-training protobuf packages.
Canonical data comprise ten device sequences under `data/processed/perfloc/`.
Each sequence contains `barometer.parquet`, `imu.parquet`, `anchors.parquet`,
`anchor_intervals.parquet`, and `metadata.json`. Run identity is
`collection_run_id`; the four independent runs are:

- `perfloc-additional-as4-2017101603`;
- `perfloc-additional-as4-2017111601`;
- `perfloc-additional-as5-2017111702`;
- `perfloc-additional-as5-2017111703`.

The global `perfloc_anchor_intervals.parquet` has 82,170 correlated anchor
pairs with pressure/IMU slice indexes. The frozen zero-shot evaluation uses the
388 eligible adjacent anchor intervals and treats the four collection runs,
not windows, as the independent analysis units. The prediction stage must be
label-blind; `delta_height_m` is merged only by the final evaluator. PerfLoc is
never a training, normalizer, early-stopping, model-selection, blend, or gate
input.

## Fixed physical estimator

`src/barofusion/physics/barometric_height.py` implements

```text
delta_h = -(Rd * T / g) * log(p_end / p_start)
```

with default `T=288.15 K`. It is telescoping: summing adjacent native increments
equals the raw endpoint result up to floating-point precision. The accuracy
upgrade keeps this estimator and its endpoints immutable.

## Established learned estimators

- Initial-D / `EventResidualMeanModel`: one additive metre residual per native
  pressure event. The barometer-only form is an MLP.
- Initial-RQT / bounded residual-rate model: predicts a bounded residual rate
  and multiplies by native `delta_t`.
- Phase 12C factorial variants in `factorial_residual.py`: DU, DQT, RU, and RQT
  (direct/rate times unbounded/quantile-tanh).
- Full: causal IMU interval TCN plus barometer/event encoder and GRU.

The Phase 12C quantile-tanh direct head is `B*tanh(raw)`. This experiment adds
the separately required locally identity head `B*tanh(raw/B)` and does not
silently substitute the old head.

## Established event features and labels

`build_causal_event_features` emits 13 deployment-available features:

1. log pressure ratio;
2. pressure difference / 10;
3. normalized pressure rate;
4. fixed-physics height increment;
5. normalized current time gap;
6. normalized previous time gap;
7. scaled elapsed time;
8. rolling relative-pressure mean;
9. rolling relative-pressure standard deviation;
10. rolling relative-pressure range;
11. anomaly flag;
12. pressure-valid flag;
13. complete-IMU-interval flag.

Event targets are aligned reference increment minus fixed physics. Event-count
horizons sum consecutive valid event targets. Time horizons start at a native
event and end at the first native event at or after 2/4/8/16 s, then use the
same endpoint reference difference and the sum/telescoped physical increment.
The new cache reuses those audited endpoints, adds a deterministic one-second
training-stride flag, and stores view-specific event sequences without changing
reference endpoints.

## Splits, seeds, and normalization

The immutable file is `splits/advio_grouped_cv.yaml`, SHA-256
`2f4413579815f4a5ed3769a98ff0df63d561246c38cb430b5ba8d343fb466012`.
It defines five complete-sequence outer folds. Its existing `train_groups`,
`validation_groups`, and `test_groups` are retained verbatim: train is the
inner-training set, validation is the fixed inner-validation set, and test is
outer held-out. No window-level split is permitted. Seeds are exactly 260730,
20260731, and 314159.

The established `NormalizerState` records named training groups, statistics,
row counts, and a SHA-256 state hash. It fits relative pressure, pressure rate,
time gap, and six IMU channels using training-group rows only; it explicitly
does not fit an absolute-pressure statistic. Accuracy-upgrade normalization is
likewise fitted only from the fold's inner-training windows/events and carries
the split and feature provenance in every checkpoint.

## Rate views

`src/barofusion/data/causal_rate_views.py` constructs `native`,
`causal_0p5hz`, and `causal_0p25hz`. Controlled views retain the stable last
native observation in each closed time bin, keep source indexes, never create
timestamps or pressure values, never interpolate, and never upsample. Frozen
intervals preserve native reference and pressure endpoints while view support,
event count, event rate, and coverage are annotated separately. Training adds
the same rule at 0.75 Hz and deterministic seeded Bernoulli thinning in
[0.3,1.0], always retaining ordered native observations and requiring adequate
support.

## Training, evaluation, fusion, and statistics

- Training: `scripts/train_advio_residual.py`, `train_phase8_5_models.py`,
  `run_phase11_training.py`, `run_phase11_7_rate_training.py`, and
  `run_phase12c_factorial_training.py`; shared trainers are in
  `src/barofusion/training/`.
- Height/rate evaluation: `evaluate_advio_residual.py`,
  `evaluate_phase12c_factorial.py`, `run_phase11_7_cross_rate_inference.py`, and
  `run_phase11_7_accumulation_analysis.py`.
- PerfLoc target-blind prediction and label merge:
  `evaluate_perfloc_zero_shot.py` and `run_sampling_rate_sweep.py`.
- Fusion: `run_advio_height_fusion.py`, `run_phase12c_fusion.py`, and
  `run_phase12d_fusion.py`; the solver consumes VIO/barometer observations and
  variances but no reference trajectory. Reference is evaluated only after the
  solution is returned.
- Accuracy-upgrade fusion reuses that exact native-event support, tracking and
  pressure-validity mask, validation-static VIO/barometer covariance fitting,
  variance floor/ceiling and anomaly floor, robust Huber objective, and
  convergence tolerance. The temporary fixed `0.01/0.04 m^2` development
  approximation was removed before candidate selection and already-created
  development checkpoints were rescored without retraining.
- Statistics: sequence/run macro aggregation, paired bootstrap, Wilcoxon,
  Holm, and partial-R2 utilities under `src/barofusion/evaluation/` and the
  Phase 11/12 scripts.

Established checkpoints are PyTorch dictionaries containing epoch, model and
optimizer states, history, best validation score/epoch, RNG state, loss
weights, and provenance (git hash, split hash/path, training groups, normalizer
hash/path, features, seed, and runtime metadata). Predictions are CSV or
Parquet with explicit fold/seed/sequence/event or interval keys. Aggregate
metrics are CSV; statistical audits and configuration/provenance are JSON/YAML.
The new experiment retains those conventions but never writes into `outputs/`.

## Audited leakage boundary

- Inner validation labels may select architecture, epoch, loss weights, blend,
  shrinkage, and gate.
- A base prediction used to train SafeGate for an inner-training sequence must
  be generated by a model that excluded that complete sequence.
- SafeGate minimizes Huber fused-height loss plus
  `lambda_gate * mean(g)` on inner-training OOF rows. Inner validation selects
  only `lambda_gate`; it is not used to fit gate coefficients.
- A fold's outer-test role is not loadable by the dev command.
- ADVIO outer labels and fusion metrics are consumed only after the frozen
  configuration hash is verified.
- PerfLoc labels are inaccessible to all development modules and are merged
  only in the one-shot final command.

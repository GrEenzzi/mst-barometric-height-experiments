# ADVIO format observed in Phase 1

## Audit scope

Phase 1 inspected the existing ADVIO copy as a read-only input. All 23 sequence
directories, advio-01 through advio-23, were present. No raw file was modified,
renamed, sorted, de-duplicated, or copied into Git.

The installed distribution differs from the illustrative names in the execution
plan and upstream README:

| Logical stream | Observed relative path | Upstream alias |
|---|---|---|
| Accelerometer | iphone/accelerometer.csv | same |
| Gyroscope | iphone/gyro.csv | iphone/gyroscope.csv |
| Barometer | iphone/barometer.csv | same |
| ARKit | iphone/arkit.csv | same |
| Reference pose | ground-truth/pose.csv | ground-truth/poses.csv |
| Fixpoints | ground-truth/fixpoints.csv | same |

The parser accepts the observed and upstream aliases but never guesses by
column position when a file has an unexpected width.

## CSV properties and assigned columns

Every required CSV is headerless. Timestamps occupy the first column and are
numeric seconds on a shared sequence clock.

| Stream | Observed columns | Source unit or interpretation |
|---|---|---|
| Accelerometer | time, x, y, z | m/s²; raw Apple device axes |
| Gyroscope | time, x, y, z | rad/s; raw Apple device axes |
| Barometer | time, pressure, relative altitude | kPa, m |
| ARKit | time, x, y, z, qw, qx, qy, qz | metric translation, scalar-first quaternion |
| Reference pose | time, x, y, z, qw, qx, qy, qz | metric translation, scalar-first quaternion |
| Fixpoints | time and six values | first three mapped by official helper; last three retained as opaque |

The canonical parser retains source pressure in kPa and adds pressure_pa using
an explicit factor of 1000. It retains Apple vendor relative altitude as metres.

### Accelerometer documentation conflict

The ADVIO paper and README say CoreMotion accelerometer values are in units of
g. The distributed values have a median vector magnitude between 9.676 and
9.851 across sequences. In addition, the official ADVIO ROS helper publishes
the values directly as ROS linear acceleration and applies biases on the order
of 0.1, without multiplying by standard gravity.

The distributed files are therefore interpreted as m/s². Multiplying them by
9.80665 would be a silent and approximately tenfold unit error. The source
documentation conflict remains recorded rather than hidden.

### Pose quaternion evidence

The distributed ARKit and reference rows contain four orientation values after
translation. Their norms are approximately one. The official ADVIO
visualization helper constructs quaternions in w, x, y, z order from these four
columns. This observed format takes precedence over the paper text that calls
the ARKit rotation Euler angles.

## Coordinate frames

The project canonical three-dimensional frame is right-handed with positive Z
up. Raw axes and origins remain preserved.

### Reference pose

The raw reference vertical coordinate is positive Y, not raw Z. Evidence:

1. The paper states that the vertical direction is gravity-aligned.
2. The official visualization helper maps fixpoints into the distributed pose
   coordinates.
3. In the 12 upstream sequence-level vertical-motion sequences, raw reference Y
   agrees with Apple relative altitude with correlations from 0.979 to 1.000
   and a median of 0.995.
4. Raw reference Y ranges from 4.43 m to 24.14 m in those sequences, consistent
   with the recorded multi-floor motion; raw Z mainly represents a horizontal
   direction.

Axis-only conversion to canonical Z-up is:

    [x_c]   [1  0  0] [x_raw]
    [y_c] = [0  0 -1] [y_raw]
    [z_c]   [0  1  0] [z_raw]

For column vectors, the conversion rule is
`p_canonical = R_source_to_canonical @ p_raw`. The matrix is orthonormal and
has determinant +1, so it is a proper right-handed rotation. It normalizes axes
only and does not align horizontal origin or yaw to another source.

### ARKit

Apple documents ARKit world tracking as right-handed with positive Y upward.
The observed ARKit Y and reference Y correlations in the 12 vertical-motion
sequences range from 0.819 to 0.998, with a median of 0.994. The same Y-up to
Z-up axis matrix is used for canonicalization.

ARKit retains its independent initial origin and horizontal yaw. Phase 1 does
not estimate a trajectory alignment to reference.

### Quaternion retention and conversion status

Reference and ARKit quaternion columns are stored and parsed in source order
w, x, y, z, with the scalar component first. Phase 1/1.5 does not permute or
sign-flip these values and does not convert their coordinate basis.
Active/passive pose semantics remain unresolved and must be established from an
authoritative source before orientation conversion. Translation uses the
explicit column-vector rule above; no quaternion conversion is silently
inferred from trajectory appearance.

### Barometer vendor altitude

Apple documents relativeAltitude as the change in altitude in metres since the
first delivered event and pressure in kilopascals. Observed relative altitude
has the same positive-up sign as reference Y in vertical-motion sequences.

### IMU

Accelerometer and gyroscope axes remain in the unaltered Apple device frame.
No device-to-world rotation is guessed or applied during Phase 1.

Every generated per-sequence metadata JSON records the source axes, quaternion
order, axis matrix, axis exchange, sign flip, evidence, and unresolved
alignment scope.

## Audit totals

| Stream | Total samples | Median inferred rate |
|---|---:|---:|
| Accelerometer | 417,197 | 102.41 Hz |
| Gyroscope | 407,158 | 99.90 Hz |
| Barometer | 3,602 | 0.893 Hz |
| ARKit | 244,341 | 59.99 Hz |
| Reference pose | 407,845 | 99.90 Hz |
| Fixpoints | 879 | irregular |

The total reference duration is 4,079.23 seconds. The minimum common overlap
among accelerometer, gyroscope, barometer, ARKit, and reference pose is 48.15
seconds. Every sequence retains at least 92.5 percent common coverage relative
to its reference duration.

Across the required streams:

- duplicate timestamps: 0;
- out-of-order timestamp transitions: 0;
- non-finite cells: 36, all in the seventh raw fixpoint column of seven
  sequences;
- long gaps: 44 under the five-times-median rule, comprising 42 intentionally
  sparse fixpoint intervals and two ARKit gaps in advio-22;
- pressure range: 99.5247 to 100.5642 kPa;
- barometer median sampling rate: approximately 0.893 Hz.

The approximately 0.893 Hz observed barometer rate agrees with the detailed
ADVIO appendix and upstream README, not the approximately 10 Hz entry in the
paper's summary table.

## Anomalies and exclusions

### ADVIO-23 ARKit divergence

The ARKit trajectory in advio-23 diverges to tens of kilometres while reference
and barometer height remain bounded. Raw ARKit Y spans approximately 22.7 km
and contains a maximum adjacent Y step of 70.53 m. This is a real source
anomaly, not a parser or unit conversion issue.

ADVIO-23 is not globally excluded. Its formal modality policy is:

- pressure, IMU, and the currently valid reference height remain available;
- `arkit_tracking_valid=false`;
- it is excluded from regular VIO-fusion main evaluation;
- it is retained as a tracking-failure stress-test candidate;
- it remains eligible for height-model training unless a later audit confirms
  that the reference trajectory is also abnormal.

The policy appears in configs/data.yaml, every sequence audit row, and every
per-sequence metadata JSON. It prevents an ARKit failure from silently removing
otherwise valid modalities.

### Fixpoint missing values

ADVIO-08, 13, 14, 15, 17, 18, and 19 contain 36 missing cells in the final raw
fixpoint column. The paper explicitly allows 2D position fixes with unknown
altitude while moving between floors, but the public CSV documentation does not
define every fixpoint column. Phase 1 preserves these missing values and opaque
columns. It does not impute them.

## Existing manual annotations

The inspected final aggregate file contains 121 manually reviewed candidate
intervals covering all 23 sequences:

| Manual label | Count |
|---|---:|
| transition_or_walk | 98 |
| stairs | 9 |
| escalator | 8 |
| elevator | 6 |

There are 96 rows with status manual_full_pass and 25 carried from the earlier
core review. Segment IDs are unique, all intervals have positive duration, and
all intervals lie inside their sequence reference time range.

These are genuine manual activity labels, but they are not yet an exhaustive,
boundary-refined event ground truth:

- intervals originated from automatically generated candidates;
- the labeling guide states that mixed segments still require entry/exit
  boundary refinement for paper-style evaluation;
- the file has no manually assigned up/down direction field;
- the height_delta_m sign is a derived field, not a manual direction label;
- the QA table assigns risk score 4 or 5 to 101 of 121 rows;
- candidate generation can omit real vertical motion, so unlabeled time cannot
  automatically be treated as a negative class.

Phase 1 therefore uses the labels for annotation quality audit and plot overlays
only. Mode accuracy remains prohibited until the user approves a boundary-
refined annotation version as formal ground truth.

The Phase 1.5 status remains `candidate_qa_annotations`: these 121 intervals
are not formal ground truth, cannot train a mode classifier, and cannot support
reported classification accuracy.

At the observed approximately 0.893 Hz barometer rate, a horizon expressed in
barometer event counts is not numerically equal to elapsed seconds. Phase 5
must preserve and use the real per-event `delta_t`.

## Generated artifacts

The ignored output area contains:

- outputs/audits/advio_sequence_report.csv
- outputs/audits/advio_stream_report.csv
- outputs/audits/advio_annotation_report.csv
- outputs/audits/advio_audit_manifest.json
- outputs/audits/advio_metadata/advio-XX.json for all 23 sequences
- outputs/audits/advio_plots/advio-XX_audit.png for all 23 sequences

No processed training data was created in Phase 1.

## Primary evidence

- ADVIO official repository and data description:
  https://github.com/AaltoVision/ADVIO
- ADVIO ECCV paper and supplement:
  https://arxiv.org/pdf/1807.09828
- Official pose and fixpoint visualization helper:
  https://github.com/AaltoVision/ADVIO/blob/master/scripts/visualization/my_utils.py
- Official ROS conversion helper:
  https://github.com/AaltoVision/ADVIO/blob/master/scripts/rosbag/advio_to_rosbag.py
- Apple ARKit coordinate convention:
  https://developer.apple.com/documentation/arkit/understanding-world-tracking
- Apple Core Motion altitude fields:
  https://developer.apple.com/documentation/coremotion/cmaltitudedata

Sources were checked on 2026-07-28.

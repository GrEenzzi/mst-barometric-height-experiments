# Canonical Processed Data Schema

## Scope

Phase 3 stores one directory per physical device sequence:

```text
data/processed/{dataset}/{sequence_id}/
  metadata.json
  imu.parquet
  barometer.parquet
  dense_reference.parquet
  anchors.parquet
  anchor_intervals.parquet
  vio.parquet
  events.parquet
```

Only tables supported by the source are written. `metadata.json` is mandatory
and records every absent table and its reason. The schema version is
`barofusion_canonical_v1`. Parquet uses Zstandard compression and retains native
samples; no table is resampled or interpolated.

## Sequence and grouping identity

Every metadata file records `dataset_id`, `sequence_id`, `scenario_id`,
`building_id`, `collection_run_id`, and `device_id`. PerfLoc devices that share
a physical run share `collection_run_id` but keep independent `sequence_id`, raw
clocks, and local time origins. Interval splits must inherit the complete
collection run. Phase 3 does not create or freeze a cross-validation split.

Each sequence metadata also contains:

- the logical source-file manifest, size, SHA-256, and combined manifest hash;
- modality-presence flags and table inventory;
- raw and canonical time origins;
- original and canonical units;
- source/canonical coordinate frames, transform matrix and determinant;
- quaternion order and the explicit quaternion retention rule;
- pressure conversion rule and quality policy;
- known issues, processing commit, and processing-config hash.

Machine-specific raw paths are not embedded in tracked configuration or this
document.

## Time semantics

`timestamp_s` is always a device-local relative time:

```text
timestamp_s = canonical_raw_timestamp - local_sequence_origin
```

ADVIO's raw sequence clock is already seconds. Its local origin is the earliest
first timestamp among converted streams. PerfLoc chooses the SensorReading
application timestamp in Unix epoch milliseconds and subtracts the first local
SensorReading application timestamp before dividing by 1000. PerfLoc also keeps
the Android sensor-event boot timestamp in nanoseconds and its local seconds.
Dot timestamps remain application-clock milliseconds.

Negative PerfLoc anchor `timestamp_s` values up to 9 ms are legitimate: the
first official dot can precede the first SensorReading by one native IMU sample.
No clock is shifted to hide this boundary. No absolute ADVIO/PerfLoc alignment
or cross-device PerfLoc alignment is performed.

All sequence and table reports record finite timestamps, duplicates, rollback,
positive-dt median/P95/max, and coverage bounds. Duplicates can occur when two
asynchronous sensor modalities have the same canonical time; rollback is not
allowed.

## `imu.parquet`

The IMU table is an asynchronous event table, not a fabricated synchronized
grid. Each native accelerometer or gyroscope event appears exactly once. On an
accelerometer row the gyroscope values are null and `gyro_valid=false`; on a
gyroscope row the acceleration values are null and `acc_valid=false`. Zeros are
never used to represent a missing modality.

Required columns:

| Column | Meaning |
| --- | --- |
| `timestamp_s` | canonical device-local seconds |
| `timestamp_raw` | raw timestamp chosen for canonical time |
| `acc_x_mps2`, `acc_y_mps2`, `acc_z_mps2` | native acceleration event, m/s² |
| `gyro_x_rps`, `gyro_y_rps`, `gyro_z_rps` | native angular rate, rad/s |
| `acc_valid`, `gyro_valid` | event-level modality validity |
| `source_sensor_type` | explicit ADVIO or Android sensor identity |
| `quality_flags` | `ok` or source-quality reason |

PerfLoc additionally retains application timestamp milliseconds, sensor-event
timestamp nanoseconds, message/sequence number, last-dot index, sensor accuracy,
and numeric Android sensor type. ADVIO retains the original source row index.
Both datasets preserve raw device axes; no unverified navigation-frame rotation
is applied.

## `barometer.parquet`

Required columns include native and SI pressure:

- `timestamp_s`, `timestamp_raw`, and raw clock fields;
- `pressure_raw`, `pressure_raw_unit`, `pressure_pa`;
- `vendor_relative_altitude_m` (ADVIO only; null for PerfLoc);
- native `dt_s`;
- `pressure_valid`, `pressure_anomaly_flag`, `anomaly_reason`;
- `source_sensor_type`.

ADVIO conversion is `Pa = kPa * 1000`. PerfLoc conversion is `Pa = hPa * 100`.
ADVIO acceleration is already observed in m/s² and is copied without multiplying
by 9.80665.

The four AS4 Nexus values outside `[300, 1100]` hPa are retained verbatim and
flagged. They are not filtered, clipped, repaired, or replaced. OnePlus has no
barometer and therefore has no `barometer.parquet`; metadata explicitly records
`has_barometer=false`. Pressure is never resampled or interpolated to IMU time.

## `dense_reference.parquet`

ADVIO ground-truth pose is retained at native sample times. Required fields are
`timestamp_s`, canonical `x_m/y_m/z_m`, scalar-first `qw/qx/qy/qz`, source,
and position/orientation validity. Raw translation and quaternion columns are
also retained. Canonical `z_m` is raw reference `y_m` and is positive upward.
Fixpoints are not interpolated into missing pose or height values.

## `vio.parquet`

ADVIO ARKit rows are retained at native times with canonical translation,
source-order quaternion, `tracking_valid`, and source. Every ADVIO-23 ARKit row
is present but has `tracking_valid=false` because of the observed approximately
22.7 km divergence. Other modalities and dense reference remain separate and
are not invalidated by the ARKit failure.

## `anchors.parquet`

PerfLoc official Dots are joined one-to-one to the scenario table. Easting,
Northing, and Elevation map to canonical `x_m`, `y_m`, and upward `z_m`.
Anchors are sorted on each device's own application clock and retain raw dot
timestamp, local origin, direction/turn codes, notes, time-range status, and
validity. `floor_id` is null because the observed package has no floor column.

## `anchor_intervals.parquet`

This is an index-only table over one device's canonical IMU, pressure, and
anchor tables. It stores all chronological anchor-pair candidates, including
invalid rows with `validity_reason`, but never copies a sensor value or
subsequence.

Inclusive `imu_start_index/imu_end_index` and
`pressure_start_index/pressure_end_index` locate native rows. A missing or empty
modality uses `-1/-1` with sample count zero. Counts are verified against the
inclusive bounds. OnePlus intervals remain available with zero pressure count
and `has_complete_pressure_coverage=false`.

`interval_type` distinguishes valid non-overlapping adjacent intervals, other
valid adjacent intervals, valid non-adjacent all-pairs, and invalid candidates.
The explicit adjacent/non-overlapping/all-valid flags remain available. All
all-pairs rows reuse anchors and can overlap; `independent_test_sample=false` and
`interval_random_split_allowed=false` are frozen. Formal evaluation defaults to
the non-overlapping or adjacent predefined families, not all-pairs as IID data.

## `events.parquet`

ADVIO's 121 reviewed intervals remain candidate QA annotations. Each row stores
raw/canonical bounds, candidate label, annotation source, QA risk, human-review
status, `direction="unknown"`, and `usable_as_ground_truth=false`. These rows do
not constitute exhaustive negatives, mode-classifier training truth, or formal
up/down labels. PerfLoc has no event table in Phase 3.

## Integrity and manifests

Every source file consumed is hashed before and after conversion. Every
processed file is round-trip checked, sized, and SHA-256 hashed. Authoritative
machine-readable results are:

- `outputs/audits/processed_sequence_report.csv`;
- `outputs/audits/processed_file_manifest.csv`;
- `outputs/audits/processed_validation_report.csv`;
- `outputs/audits/processed_manifest.json`.

The conversion contains no model features, pseudo-labels, training output, or
final split.

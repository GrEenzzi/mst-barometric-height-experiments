# Phase 3 Report: Canonical ADVIO and PerfLoc Data

## Completion status

Phase 3 is complete. All 23 ADVIO sequences and all ten audited PerfLoc AS4/AS5
device sequences were converted to `barofusion_canonical_v1` on the CPU. The
processing implementation commit is:

```text
6a78b25a1776eb0c0a715e63b72962021f8fa5e2
```

Every final sequence metadata file records this commit with
`processing_git_dirty=false`. Phase 3 performed no model training, model-feature
construction, pseudo-label generation, test-anchor calibration, pressure
resampling, final split generation, or Phase 4 work. Seed count is **0** because
the conversion and validation are deterministic.

## Inputs, output, and access policy

ADVIO was read from its persistent server copy and PerfLoc from the ignored
Phase 2 server-local path. Canonical output was written under:

```text
/root/autodl-tmp/baro_height_fusion/data/processed/
```

Raw source files were opened read-only. No raw file was renamed, sorted in
place, overwritten, deleted, or copied into Git. Every source file actually
consumed was hashed before and after its sequence conversion; all hashes were
unchanged.

The complete ADVIO tree was additionally rechecked against the retained
original `/root/advio_repro/data/` after conversion:

| Integrity item | Source | Persistent copy | Result |
| --- | ---: | ---: | --- |
| Files | 13,142 | 13,142 | exact match |
| Directories | 116 | 116 | exact match |
| Bytes | 3,957,031,020 | 3,957,031,020 | exact match |
| Manifest SHA-256 | `73a5ea7b…55bc07` | `73a5ea7b…55bc07` | exact match |

PerfLoc's extracted raw tree remains filesystem read-only, and all four
consumed files per device passed the independent pre/post SHA-256 comparison.

## Canonical sequence inventory

The conversion created 33 device-sequence directories and 186 canonical files.
Missing source modalities are omitted rather than represented by fabricated
tables; every absence reason is explicit in `metadata.json`.

| Dataset | Device sequences | Canonical files | Processed bytes |
| --- | ---: | ---: | ---: |
| ADVIO | 23 | 138 | 127,532,948 |
| PerfLoc AS4/AS5 | 10 | 48 | 35,257,363 |
| **Total** | **33** | **186** | **162,790,311** |

Total processed size is 155.25 MiB. The unique source files consumed contain
339,469,034 bytes, giving a processed/source ratio of 0.480. Zstandard Parquet
compression and index-only anchor intervals avoid meaningless expansion.

## Table totals

| Table | Files | Rows | Notes |
| --- | ---: | ---: | --- |
| `imu.parquet` | 33 | 1,707,225 | 824,355 ADVIO + 882,870 PerfLoc native events |
| `barometer.parquet` | 31 | 116,980 | 3,602 ADVIO + 113,378 PerfLoc; two OnePlus tables absent |
| `dense_reference.parquet` | 23 | 407,845 | ADVIO only |
| `vio.parquet` | 23 | 244,341 | ADVIO ARKit only |
| `anchors.parquet` | 10 | 1,010 | PerfLoc only |
| `anchor_intervals.parquet` | 10 | 84,120 | index and metadata only |
| `events.parquet` | 23 | 121 | ADVIO candidate/QA annotations only |
| `metadata.json` | 33 | 33 | mandatory for every sequence |

No sensor subsequence is duplicated inside an anchor-interval row.

## Metadata contract

Every sequence metadata contains all requested identity, grouping, modality,
time, unit, coordinate, source-integrity, processing, and quality fields:

- dataset, sequence, scenario, building, collection run, device, and sensor-file
  identities;
- a logical source-file manifest with per-file size/SHA-256 and combined hash;
- accelerometer, gyroscope, barometer, dense-reference, sparse-anchor, and VIO
  presence flags;
- raw clock origins, chosen canonical clock, and local relative-time rule;
- original/canonical units and pressure conversion;
- original/canonical coordinate frames, matrix, determinant, and transform rule;
- quaternion order and the explicit no-guessed-basis-conversion status;
- known issues, table presence/absence reasons, processing commit, and processing
  configuration hash.

All 33 matrices are 3x3, orthonormal where applicable, and have determinant
`+1`. All quaternion metadata records scalar-first `wxyz` order.

## Timestamp conversion and audit

Canonical `timestamp_s` is local to one device sequence. ADVIO subtracts the
earliest first timestamp across converted source streams. PerfLoc subtracts the
same device's first SensorReading application timestamp in integer milliseconds
before converting to seconds. Application timestamps, Android sensor-event boot
timestamps, dot timestamps, raw timestamp type, and every local origin remain
available where applicable.

ADVIO and PerfLoc do not share an absolute clock. PerfLoc devices sharing a
physical collection remain independent and receive no cross-device alignment;
the observed approximately 41.6 s raw device-clock skew is retained as metadata.
The earliest PerfLoc canonical time is -0.009 s because one official first dot
precedes the first SensorReading by 9 ms. It is retained, not shifted.

All written time tables have zero non-finite canonical timestamps and zero
rollbacks. Duplicate canonical timestamps are reported, not hidden:

| Dataset/table | Rows | Duplicate timestamps | Explanation |
| --- | ---: | ---: | --- |
| ADVIO IMU | 824,355 | 2,600 | native accelerometer/gyro events can share time |
| PerfLoc IMU | 882,870 | 242,836 | millisecond application-clock quantization/interleaving |
| PerfLoc barometer | 113,378 | 155 | high-rate events can share application millisecond |
| PerfLoc anchor intervals | 84,120 | 83,120 | many index rows intentionally share a start anchor |

Native sensor timestamps and row order remain available to distinguish events.
Per-table positive-dt median/P95/max and coverage are in the processed
validation and sequence reports. ADVIO canonical coverage is 52.056--385.931 s
per sequence; PerfLoc coverage is 167.358--741.158 s per device.

## Unit conversions

Canonical units are m/s², rad/s, Pa, metres, and seconds.

### ADVIO

- Distributed accelerometer values were copied identically as m/s². The maximum
  elementwise conversion error is zero; no factor of 9.80665 was applied.
- Observed acceleration magnitude has median 9.7909 m/s² (global range
  5.8263--22.9396 m/s²), consistent with the Phase 1 decision.
- Pressure conversion is exactly `pressure_pa = pressure_raw_kpa * 1000`.
- Raw pressure range 99.5247--100.5642 kPa maps to
  99,524.7--100,564.2 Pa.
- Raw kPa and vendor relative altitude remain in the barometer table.

### PerfLoc

- Android types 1/4 are stored using the official accelerometer m/s² and
  gyroscope rad/s semantics after verifying each protobuf Metadata descriptor.
- Pressure conversion is exactly `pressure_pa = pressure_raw_hpa * 100`.
- Quality-valid pressure range is 992.77997--1005.98999 hPa.
- Raw anomaly values remain outside that range and are not repaired.

No barometer stream is resampled, filtered, clipped, interpolated to IMU time,
or used to create height pseudo-labels.

## Coordinate and quaternion conversion

The canonical position convention is right-handed, positive Z upward.

ADVIO reference and ARKit translations use the Phase 1.5 verified transform:

```text
R = [[1,  0,  0],
     [0,  0, -1],
     [0,  1,  0]]

x_c = x_raw; y_c = -z_raw; z_c = y_raw; det(R)=+1
```

Across all 407,845 dense-reference rows, canonical `z_m` equals raw reference
Y exactly (maximum error zero). Raw and canonical translations coexist in the
Parquet tables.

Reference and ARKit quaternion fields are preserved in verified source `wxyz`
order. They are not permuted, conjugated, sign-flipped, or basis-converted,
because Phase 1.5 found the active/passive pose direction unresolved. Metadata
states that the source quaternion is retained while the matrix above transforms
translation only. This avoids an unsupported orientation guess.

PerfLoc maps Easting/Northing/Elevation directly to canonical X/Y/Z with an
identity position matrix and positive elevation. Its anchor Z range is
0--14.5674 m. Android IMU axes remain in the raw device sensor frame because no
authoritative device pose exists for navigation-frame rotation.

## Special-case handling

### OnePlus missing pressure

Both OnePlus sequences have `has_barometer=false`. Their directories contain
IMU, anchors, index-only intervals, and metadata but no `barometer.parquet`.
No zero fill, interpolation, or other-device substitution occurred. OnePlus
intervals remain available for IMU-only/missing-modality extensions with
pressure indices `-1/-1`, count zero, and incomplete pressure coverage.

### Nexus four pressure anomalies

The four AS4 Nexus events remain present with raw hPa, converted Pa, original
timestamps, `pressure_valid=false`, anomaly flag, and reason:

| Raw hPa | Converted Pa | Flag |
| ---: | ---: | --- |
| 1876.429932 | 187642.993164 | `above_audit_range` |
| 169.149994 | 16914.999390 | `below_audit_range` |
| 1943.329956 | 194332.995605 | `above_audit_range` |
| 213.469986 | 21346.998596 | `below_audit_range` |

No value was clipped, replaced, smoothed, or removed.

### ADVIO-23 ARKit failure

All 12,336 ADVIO-23 ARKit rows are retained with raw and canonical translation
and source quaternion. All have `tracking_valid=false`; metadata records the
approximately 22.7 km raw Y divergence and excludes this modality from regular
VIO-fusion main evaluation. ADVIO-23 pressure, IMU, and dense reference remain
available. No final split is created.

### ADVIO candidate annotations

All 121 rows are stored, with label counts 98 transition/walk, 9 stairs,
8 escalator, and 6 elevator. Every row has:

- `annotation_source=manual_review_of_automatic_candidate`;
- candidate-boundary/completeness QA risk;
- the original human review status;
- `direction=unknown`;
- `usable_as_ground_truth=false`.

No derived reference-height sign was converted into an up/down label. These
rows remain prohibited for formal classification accuracy or classifier
ground-truth training.

## Sparse-anchor interval storage

PerfLoc stores every chronological candidate pair exactly once as index and
metadata, for 84,120 rows total:

| Scenario | Candidate pairs | Valid all-pairs | Valid adjacent | Non-overlapping |
| --- | ---: | ---: | ---: | ---: |
| AS4 | 83,265 | 80,105 | 905 | 455 |
| AS5 | 855 | 580 | 50 | 30 |

Inclusive IMU/pressure start and end indices reproduce the Phase 2.5 native
sample counts exactly and remain within their sequence tables. Interval family,
adjacent/non-overlapping/all-valid flags, completeness, quality, and validity
reason are retained. `independent_test_sample=false` and collection-run grouping
remain frozen; all-pairs are not treated as IID evaluation samples.

## Validation and round-trip tests

The final conversion produced 549 real-data validation rows, all passing. They
cover row-count equality with Phase 1/2 audits, unit conversion, time quality,
coordinate transform, quaternion retention, modality absence, pressure anomaly
flags, source integrity, interval-index bounds, annotation status, file SHA-256,
and metadata requirements.

Explicit Parquet round-trip smoke tests passed for:

- ADVIO `advio-01`;
- PerfLoc AS4 Google Pixel XL;
- PerfLoc AS5 Google Pixel XL.

The smoke validator read every generated table's required columns and matched
its Parquet row count to the file manifest. Converter and validator stderr logs
are empty.

The full repository test suite passed:

```text
52 passed in 8.72s
```

## Generated artifacts

Versioned implementation and documentation include:

- `src/barofusion/datasets/canonical.py`;
- `src/barofusion/preprocessing/timestamps.py`;
- `src/barofusion/preprocessing/units.py`;
- `src/barofusion/preprocessing/anchors.py`;
- `scripts/preprocess_advio.py`;
- `scripts/preprocess_perfloc.py`;
- `scripts/validate_processed.py`;
- `tests/test_phase3_canonical.py`;
- `docs/DATA_SCHEMA.md`;
- `docs/COORDINATE_FRAMES.md`;
- `docs/PROCESSED_DATA_MANIFEST.md`.

Ignored, machine-readable outputs include:

- `outputs/audits/processed_sequence_report.csv`;
- `outputs/audits/processed_file_manifest.csv`;
- `outputs/audits/processed_validation_report.csv`;
- `outputs/audits/processed_manifest.json`;
- source-integrity manifests and path-config snapshots;
- stdout/stderr logs under `outputs/reports/`.

## Phase 4 readiness and stop point

Phase 4's data prerequisites are satisfied: SI-unit native streams, positive-up
canonical reference/anchors, explicit time origins and quality flags, lossless
barometer timing, index-only sparse supervision, and per-run grouping are all
available and validated.

Known caveats remain visible rather than repaired: OnePlus missing pressure,
four Nexus raw outliers, ADVIO-23 ARKit failure, unresolved ADVIO quaternion
active/passive semantics, PerfLoc device-clock skew, sparse first-dot boundary,
and candidate-only ADVIO event labels. Phase 4 must perform the planned
feasibility audit before any final split is frozen.

Phase 4 has **not** started. Work stops after the Phase 3 report commit pending
explicit approval.

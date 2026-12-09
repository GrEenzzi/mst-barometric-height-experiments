# Phase 1 Completion Report

- Status: **complete**
- Generated: 2026-07-28 (Asia/Shanghai)
- Repository: /root/autodl-tmp/baro_height_fusion
- Verified implementation commit: 1e6586222ffa43c49b305d37e148f0effdb3c5db
- Scope boundary: ADVIO parsing and audit only; Phase 2 has not started

## Outcome

Phase 1 located and audited the complete existing ADVIO distribution, validated
the user's manually reviewed candidate-interval annotations, implemented a
strict read-only parser and audit command, generated all required tabular and
visual outputs, and passed unit plus real-sequence tests.

No raw data was changed, no training table was generated, no model was
implemented, no split was frozen, and no scientific classification result was
reported.

## Input discovery

The server contains:

- ADVIO root: /root/advio_repro/data
- manually reviewed aggregate annotations:
  /root/advio_repro/annotations/all_candidates_20260615/
  annotation_final_all_candidates.csv

The annotation file SHA-256 is:

f2e788d6327d005ea19c201bc65e4765e0bb122489bb8af18e787dae465f9cd9

The ADVIO root contains 23 sequence directories, advio-01 through advio-23.
The dataset occupies approximately 3.8 GiB. The annotation tree, including
review images and QA material, occupies approximately 257 MiB.

The source location is under the server overlay filesystem rather than
/root/autodl-tmp. It was usable for this audit but is not independently verified
as persistent across provider rebuild or release. The project and all generated
outputs remain on /root/autodl-tmp.

## Observed file structure

Every sequence contains the six required Phase 1 streams. The real filenames
differ from the execution-plan examples in two places:

- iphone/gyro.csv is present instead of iphone/gyroscope.csv;
- ground-truth/pose.csv is present instead of ground-truth/poses.csv.

The parser supports both observed and upstream aliases. Every required CSV is
headerless, and all 23 sequences have the expected column counts:

- accelerometer: 4 columns;
- gyroscope: 4 columns;
- barometer: 3 columns;
- ARKit: 8 columns;
- reference pose: 8 columns;
- fixpoints: 7 columns.

Additional useful files such as magnetometer, iPhone frame timestamps,
platform locations, Pixel ARCore, Tango poses, videos, and point clouds remain
in the raw distribution. Phase 1 records useful file presence but does not parse
or copy the large video and point-cloud payloads.

## Parser implementation

The implementation is in src/barofusion/datasets/advio.py and provides:

- sequence discovery and strict path resolution;
- explicit support for observed filename aliases;
- exact-width, headerless numeric CSV validation;
- accelerometer, gyroscope, barometer, pose, and fixpoint readers;
- explicit kPa-to-Pa conversion while retaining source pressure;
- timing, sampling, duplicate, ordering, NaN, non-finite, and long-gap audits;
- common sensor time-overlap calculation;
- quaternion-norm validation;
- manual annotation schema and interval validation;
- source-file metadata without modifying raw files.

The parser intentionally does not sort, de-duplicate, interpolate, impute, or
repair source rows during audit.

## Unit findings

### Accelerometer

The paper and README describe CoreMotion acceleration in units of g, but the
distributed files have median vector magnitude 9.676 to 9.851. The official
ADVIO ROS helper also publishes these values directly as linear acceleration
without multiplication by standard gravity.

The parser therefore assigns m/s² to the distributed values. Multiplying them
by 9.80665 would create an approximately tenfold error.

### Gyroscope

Angular rate is retained in rad/s in the unaltered Apple device frame.

### Barometer

Pressure is observed in kPa and lies between 99.5247 and 100.5642 kPa. The
parser retains pressure_kpa and adds canonical pressure_pa with an explicit
factor of 1000.

Apple vendor relative altitude is retained in metres with positive-up sign.
The observed barometer sampling rate is approximately 0.893 Hz, consistent with
the detailed ADVIO appendix and README rather than the approximately 10 Hz
summary-table entry.

### Pose

Translation is metric. The four orientation fields are scalar-first
quaternions in w, x, y, z order, supported by the official visualization helper
and observed unit norms. The paper's description of ARKit Euler angles does not
match the distributed eight-column files.

## Coordinate-frame findings

The canonical project frame is now explicitly right-handed with positive Z up.
Raw source axes are preserved.

Both ADVIO reference translation and ARKit translation use raw positive Y as
vertical. ARKit positive Y is documented by Apple. For the reference, this is
supported by official ADVIO helper code, gravity-alignment documentation,
fixpoint mapping, and comparison to Apple relative altitude.

In the 12 upstream sequence-level vertical-motion sequences:

- vendor altitude versus reference raw Y correlation: 0.979 to 1.000,
  median 0.995;
- ARKit raw Y versus reference raw Y correlation: 0.819 to 0.998,
  median 0.994.

The axis-only source-to-canonical transform is:

    x_c =  x_raw
    y_c = -z_raw
    z_c =  y_raw

Every per-sequence metadata file records the matrix, axis exchange, sign flip,
quaternion order, evidence, and unresolved alignment scope. ARKit and reference
retain independent horizontal origins and yaw; Phase 1 does not fit a
trajectory alignment.

IMU axes remain in the raw Apple device frame. No device-to-world transform is
guessed.

## Dataset audit results

| Item | Result |
|---|---:|
| Sequences available and audited | 23 / 23 |
| Total reference duration | 4,079.23 s |
| Accelerometer samples | 417,197 |
| Gyroscope samples | 407,158 |
| Barometer events | 3,602 |
| ARKit poses | 244,341 |
| Reference poses | 407,845 |
| Fixpoints | 879 |
| Duplicate timestamps | 0 |
| Out-of-order transitions | 0 |
| Non-finite cells | 36 |
| Diagnostic plots | 23 |
| Per-sequence metadata files | 23 |

Median inferred rates are 102.41 Hz for accelerometer, 99.90 Hz for gyroscope,
0.893 Hz for barometer, 59.99 Hz for ARKit, and 99.90 Hz for reference pose.

All five continuously sampled modalities overlap for at least 48.15 seconds in
every sequence. The minimum common-overlap fraction is 92.5 percent of
reference duration.

Fifteen sequences pass all current checks. Eight have explicit warnings.

### Fixpoint warnings

ADVIO-08, 13, 14, 15, 17, 18, and 19 contain 36 missing values, all in the final
raw fixpoint column. The values are preserved as missing. No imputation was
performed. The paper permits 2D fixes with unknown altitude, while public
documentation does not define every raw fixpoint column.

### ADVIO-23 ARKit failure

ADVIO-23 ARKit raw Y spans approximately 22.7 km and contains a maximum
adjacent vertical step of 70.53 m. Reference height, pressure, and IMU remain
bounded. Visual inspection confirms catastrophic ARKit tracking divergence.

ADVIO-23 ARKit must be excluded from normal ARKit-height fusion metrics or
handled by a predeclared tracking-failure policy. It remains usable for
pressure/IMU/reference analysis.

## Manual annotation audit

The aggregate manual file contains 121 valid intervals across all 23 sequences:

| Label | Count |
|---|---:|
| transition_or_walk | 98 |
| stairs | 9 |
| escalator | 8 |
| elevator | 6 |

- 96 intervals have status manual_full_pass;
- 25 were carried from the earlier core final review;
- segment IDs are unique;
- all durations are positive;
- all intervals fall within reference time bounds;
- 23 intervals have a target vertical activity label.

The labels confirm that manual review was performed, but they are not yet a
formal exhaustive event ground truth:

- they label automatically proposed candidate intervals;
- the labeling guide says mixed intervals require boundary refinement;
- no manually assigned up/down direction column exists;
- height_delta_m is derived rather than a manual direction label;
- the separate QA table assigns risk score 4 or 5 to 101 of 121 rows;
- unlabeled time cannot be assumed to be a negative class because candidate
  generation can miss events.

Accordingly, Phase 1 uses annotations only for quality audit and plot overlays.
No mode-classification accuracy is reported. A boundary-refined file requires
explicit user approval before being treated as formal ground truth.

## Generated outputs

Ignored audit artifacts:

- outputs/audits/advio_sequence_report.csv
- outputs/audits/advio_stream_report.csv
- outputs/audits/advio_annotation_report.csv
- outputs/audits/advio_audit_manifest.json
- outputs/audits/advio_paths_config_snapshot.yaml
- outputs/audits/advio_metadata/ with 23 JSON files
- outputs/audits/advio_plots/ with 23 PNG files

Saved execution records:

- outputs/reports/phase1_audit.stdout.log
- outputs/reports/phase1_audit.stderr.log
- outputs/reports/phase1_pytest.stdout.log
- outputs/reports/phase1_pytest.stderr.log
- outputs/reports/phase1_smoke.stdout.log
- outputs/reports/phase1_smoke.stderr.log

All three stderr logs are empty. The manifest records Python and core dependency
versions, the configuration snapshot, seed count, Git branch, exact source
commit, and clean-tree state.

## Verification

Final verification from implementation commit
1e6586222ffa43c49b305d37e148f0effdb3c5db:

    python -m pytest -q
    24 passed in 7.30s

    python scripts/audit_advio.py --paths-config configs/paths.yaml
    23 of 23 sequences audited; exit 0

    python scripts/audit_advio.py --paths-config configs/paths.yaml
      --sequence 7 --skip-plots --output-root /tmp/barofusion_phase1_final_smoke
    real-sequence smoke test; exit 0

The final manifest records Git dirty as false for the implementation run.

## Seed accounting

- Full deterministic audit: no random algorithm, seed count 0.
- Unit and real-sequence smoke validation: one development/test seed policy.
- Training, model screening, cross-validation, ablation, and final-table seeds:
  0 runs.

No single-seed result is presented as a scientific result.

## Source and storage safety

- Raw ADVIO and source annotations were opened read-only by project code.
- Output-root validation rejects writing inside the ADVIO root.
- No source CSV, image, video, point cloud, or annotation was modified.
- No dataset was copied into Git.
- Machine-specific configs/paths.yaml remains ignored.
- All derived reports, plots, metadata, snapshots, and logs remain ignored.
- No GPU was required or used.

## Required decisions before later evaluation

1. Decide whether to refine and approve the current candidate-interval labels as
   formal event ground truth, including exact boundaries and manual up/down
   direction.
2. Define the predeclared handling of the ADVIO-23 ARKit tracking failure before
   any fusion comparison.
3. Confirm persistence or remount ADVIO on verified persistent/read-only storage
   before relying on the current /root source location.
4. Keep grouped splits provisional until the Phase 4 distribution audit.

## Stop point

Phase 1 is complete. Work stops here. Phase 2 PerfLoc discovery, protobuf
parsing, preprocessing, model implementation, split generation, training, and
evaluation have not started.

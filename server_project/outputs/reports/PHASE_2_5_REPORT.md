# Phase 2.5 Report: PerfLoc Sparse Supervision and Timebase Semantics

## Completion status

Phase 2.5 is complete. It performed only deterministic audit, metadata/schema
freezing, diagnostic plotting, and tests. It did not resample sensor data, write
unified Parquet, train a model, calibrate a test sequence, repair pressure, or
start Phase 3. Seed count is **0** because this phase contains no stochastic
operation.

The raw PerfLoc root was accessed through the ignored server-local path config
and was not modified. All generated files are below the configured project
output root. The audited scope remains the ten AS4/AS5 run-device records from
four complete `collection_run_id` values.

## Executive findings

1. The earlier AS4=906 and AS5=50 counts are adjacent-anchor counts, not all
   anchor pairs. They were computed with the Phase 2 union-of-SensorReading
   coverage rule.
2. Phase 2.5 freezes a stricter valid-pair rule requiring complete native
   accelerometer **and** gyroscope endpoint coverage. Under this rule AS4 has
   905 valid adjacent intervals and AS5 remains at 50.
3. All chronological candidate pairs were retained: 83,265 for AS4 and 855 for
   AS5. The legal `all_valid_anchor_pairs` subsets contain 80,105 and 580 rows,
   respectively. They overlap and reuse anchors, so they are explicitly not
   independent test samples.
4. All ten devices pass the device-internal timebase audit. The approximately
   41.6 s raw dot difference is cross-device clock skew, not a failure of any
   device's own dot-to-sensor mapping. No cross-device alignment was applied.
5. OnePlus remains `has_barometer=false` with no filling, interpolation, or
   pressure borrowing. Four raw AS4 Nexus pressure anomalies remain unchanged
   and receive deterministic quality flags.

No mandatory stop condition was triggered.

## Frozen interval definitions

Each official `DotReading` is joined by dot index to one scenario-table anchor,
then stably ordered by application timestamp. For `n` anchors on one device:

- `adjacent_anchor_candidates`: all `n-1` chronological pairs `(i, i+1)`;
- `adjacent_anchor_intervals`: adjacent candidates satisfying the frozen valid
  pair rule;
- `non_overlapping_anchor_intervals`: deterministic chronological greedy subset
  of valid adjacent intervals, with no shared start/end anchor;
- `all_valid_anchor_pairs`: every chronological pair `(i,j), i<j`, satisfying
  the frozen valid-pair rule.

The Phase 2.5 valid-pair rule is:

- `delta_t_s > 0`;
- finite start and end elevations;
- `abs(delta_height_m) > 1e-9`;
- the native accelerometer application-timestamp range encloses both anchors;
- the native gyroscope application-timestamp range encloses both anchors.

Native sample counts use the closed interval between the two anchors. Pressure
coverage is reported separately and is not required for general valid-pair
membership, which preserves OnePlus intervals for IMU-only analysis.
`core_fusion_eligible=true` additionally requires a real barometer and complete
pressure endpoint coverage.

Every interval inherits `split_group_id=collection_run_id`.
`interval_random_split_allowed=false` and `independent_test_sample=false` are
frozen for all rows. Formal evaluation defaults to the predefined
`non_overlapping_anchor_intervals`; `adjacent_anchor_intervals` is the secondary
family. All-pairs rows are retained for audit/coverage analysis and must not be
used as IID test observations.

## Exact explanation of 906 and 50

### AS4 legacy count: 906

AS4 has 183 anchors per device, hence 182 adjacent candidates per device and
910 across five devices. Phase 2 required positive duration, finite elevation,
nonzero height change, and endpoints inside the overall union of all
SensorReading application timestamps. Four devices had the first pair outside
that union; Nexus did not. The exact total was therefore:

```text
181 + 181 + 181 + 182 + 181 = 906
```

Phase 2.5 checks the accelerometer and gyroscope streams separately. The first
AS4 pair on all five devices begins before complete IMU coverage. Nexus's first
anchor was covered by some SensorReading type but not both required IMU streams.
The strict frozen count is therefore `181 * 5 = 905`. This is a documented
semantic refinement, not deletion of an observed interval or a change to raw
data.

### AS5 legacy and frozen count: 50

AS5 has 19 anchors per device, hence 18 adjacent candidates per device and 90
across five devices. Forty adjacent candidates have zero elevation difference;
the other ten per device are valid nonzero intervals. Both Phase 2 and the
stricter Phase 2.5 rule therefore yield `10 * 5 = 50`.

### Why AS4 is large

The 906 legacy AS4 intervals do not result from all-pair enumeration. AS4 has 33
distinct elevation values and a dense official anchor trace with many genuine
approximately 2--3 s adjacent stair/path observations. The audit found no
duplicate dot index, duplicate dot timestamp, missing elevation, or repeated
consecutive 3D coordinate. The count is caused by real high-frequency anchors,
not duplicate dots or records.

## Counts by scenario and interval family

| Scenario | Anchors/device | Adjacent candidates | Phase 2 legacy adjacent | Phase 2.5 valid adjacent | Non-overlapping valid | All candidate pairs | All valid pairs | Core all-pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AS4 | 183 | 910 | 906 | 905 | 455 | 83,265 | 80,105 | 64,084 |
| AS5 | 19 | 90 | 50 | 50 | 30 | 855 | 580 | 464 |

Counts per collection run:

| Scenario | Collection run | Devices | Valid adjacent | Non-overlapping | All valid pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| AS4 | `perfloc-additional-as4-2017101603` | 1 | 181 | 91 | 16,021 |
| AS4 | `perfloc-additional-as4-2017111601` | 4 | 724 | 364 | 64,084 |
| AS5 | `perfloc-additional-as5-2017111703` | 1 | 10 | 6 | 116 |
| AS5 | `perfloc-additional-as5-2017111702` | 4 | 40 | 24 | 464 |

Counts per device are structurally identical within a scenario:

| Scenario | Device | Adjacent candidates | Valid adjacent | Non-overlapping | All candidate pairs | All valid pairs | Core all-pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AS4 | Google Pixel XL | 182 | 181 | 91 | 16,653 | 16,021 | 16,021 |
| AS4 | LGE VS986 | 182 | 181 | 91 | 16,653 | 16,021 | 16,021 |
| AS4 | OnePlus ONE A2001 | 182 | 181 | 91 | 16,653 | 16,021 | 0 |
| AS4 | Motorola Nexus 6 | 182 | 181 | 91 | 16,653 | 16,021 | 16,021 |
| AS4 | Samsung SM-G920V | 182 | 181 | 91 | 16,653 | 16,021 | 16,021 |
| AS5 | Google Pixel XL | 18 | 10 | 6 | 171 | 116 | 116 |
| AS5 | LGE VS986 | 18 | 10 | 6 | 171 | 116 | 116 |
| AS5 | OnePlus ONE A2001 | 18 | 10 | 6 | 171 | 116 | 0 |
| AS5 | Motorola Nexus 6 | 18 | 10 | 6 | 171 | 116 | 116 |
| AS5 | Samsung SM-G920V | 18 | 10 | 6 | 171 | 116 | 116 |

The full per-device, per-collection-run, per-scenario, and dataset aggregates
are in `outputs/audits/perfloc_anchor_interval_summary.csv`.

## Duration and height distributions

| Scenario/family | Count | duration min/median/P95/max (s) | height min/median/max (m) | abs-height median/P95 (m) |
| --- | ---: | --- | --- | --- |
| AS4 adjacent candidates | 910 | 1.625 / 3.078 / 10.489 / 16.822 | -0.7131 / 0 / 0.7131 | 0.6411 / 0.7018 |
| AS4 valid adjacent | 905 | 1.625 / 3.078 / 10.489 / 16.822 | -0.7131 / -0.0018 / 0.7131 | 0.6411 / 0.7018 |
| AS4 non-overlapping | 455 | 1.922 / 3.125 / 5.520 / 16.822 | -0.7018 / -0.4759 / 0.7131 | 0.6411 / 0.7018 |
| AS4 all valid pairs | 80,105 | 1.625 / 200.105 / 542.791 / 718.231 | -14.5674 / -1.7664 / 13.9139 | 4.0222 / 10.3452 |
| AS5 adjacent candidates | 90 | 3.627 / 6.498 / 19.581 / 20.188 | -7.0931 / 0 / 7.0931 | 0.0023 / 7.0931 |
| AS5 valid adjacent | 50 | 3.774 / 14.518 / 20.174 / 20.188 | -7.0931 / 0 / 7.0931 | 3.5396 / 7.0931 |
| AS5 non-overlapping | 30 | 5.248 / 14.518 / 20.179 / 20.188 | -7.0931 / 0.0023 / 7.0931 | 3.5466 / 7.0931 |
| AS5 all valid pairs | 580 | 3.774 / 48.015 / 129.618 / 144.227 | -7.0931 / -3.5396 / 7.0931 | 3.5535 / 7.0931 |

All valid-pair distributions are descriptive only. In particular, the 80,105
AS4 all-pairs rows are strongly height-correlated because they reuse 915 raw
anchors across devices and overlap in time.

## Frozen interval schema

`outputs/audits/perfloc_anchor_interval_report.csv` contains all 84,120
chronological candidate rows, including invalid rows with an explicit reason.
Every row includes the required fields:

```text
dataset_id, scenario_id, building_id, collection_run_id, device_id,
start_anchor_id, end_anchor_id, start_timestamp_raw, end_timestamp_raw,
start_timestamp_sensor_frame, end_timestamp_sensor_frame, delta_t_s,
start_elevation_m, end_elevation_m, delta_height_m, is_adjacent,
is_non_overlapping_eval_interval, has_complete_pressure_coverage,
has_complete_imu_coverage, pressure_sample_count, imu_sample_count,
validity_reason
```

The sensor-frame timestamps are seconds from the first SensorReading application
timestamp of the same device. They are local analysis coordinates, not a shared
cross-device clock. The updated per-anchor report carries these fields for the
following adjacent interval; the final anchor is marked
`no_adjacent_end_anchor`. Phase 2 compatibility aliases are retained, with the
stricter Phase 2.5 coverage meaning documented in the format guide.

The machine-readable contract is frozen in
`configs/perfloc_phase2_5_schema.yaml`; per-run decisions are also written to
`outputs/audits/perfloc_phase2_5_metadata/*.json`.

## Device-internal timebase evidence

Official schema and values establish three clocks:

- application timestamp: Unix epoch milliseconds;
- dot timestamp: the same application/Unix-clock milliseconds;
- sensor timestamp: Android elapsed realtime since boot, nanoseconds.

Application and sensor timestamps occur together inside each SensorReading, so
their local relation can be audited directly without signal correlation. The
required streams and dot sequence are monotonic with no rollback in all ten
records. The first dot is only 0--9 ms before the first overall SensorReading;
the audit's compatibility tolerance is 20 ms, two approximately 10 ms median
IMU sample intervals. This tolerance is only timebase evidence and is never used
to upgrade interval coverage. Required-stream application-minus-sensor residual
ranges are 33.802--169.550 ms, below the conservative 2 s audit bound.

All ten records are `internal_timebase_compatible=true`:

| Scenario/device | application origin (ms) | sensor origin (ns) | first dot (ms) | first-dot lead (ms) |
| --- | ---: | ---: | ---: | ---: |
| AS4 Pixel | 1508191076024 | 348303428558900 | 1508191076023 | 1 |
| AS4 LGE | 1510867657191 | 2151651423379 | 1510867657185 | 6 |
| AS4 OnePlus | 1510867615610 | 2164658977173 | 1510867615609 | 1 |
| AS4 Nexus | 1510867635013 | 2127696544262 | 1510867635013 | 0 |
| AS4 Samsung | 1510867655977 | 2137084954040 | 1510867655973 | 4 |
| AS5 LGE | 1510955079645 | 19435006672039 | 1510955079644 | 1 |
| AS5 OnePlus | 1510955038058 | 19423892662154 | 1510955038056 | 2 |
| AS5 Nexus | 1510955056697 | 19428482619735 | 1510955056695 | 2 |
| AS5 Samsung | 1510955079200 | 19409676459799 | 1510955079191 | 9 |
| AS5 Pixel | 1510955682016 | 1315127314277 | 1510955682015 | 1 |

The exact raw ranges, duplicate/rollback checks, dot coverage, per-device local
origins, residuals, and collection diagnostics are frozen in
`outputs/audits/perfloc_timebase_validation.csv`.

## The approximately 41.6 s multi-device difference

The four phones in each paired-device run share a physical collection and a
`collection_run_id`, but their raw application/dot epochs are not synchronized:

| Scenario | common dots | median max-device raw skew | conclusion |
| --- | ---: | ---: | --- |
| AS4 | 183 | 41,565 ms | raw device clocks not synchronized |
| AS5 | 19 | 41,586 ms | raw device clocks not synchronized |

Within each phone, however, dots overlap its own sensor/IMU range (apart from the
single-sample boundary lead just documented), the timestamp sequences are
monotonic, and paired application/sensor timestamps have a stable local
relationship. Thus internal mapping is supported independently for all phones.
No cross-device offset, correlation alignment, resampling, or timestamp rewrite
was performed. `collection_run_id` is used only for grouped splitting and future
paired-device analysis.

Four plots in `outputs/audits/perfloc_timebase_plots/` show every collection run
using device-local seconds. They display each device's overall sensor,
accelerometer, gyroscope, and pressure ranges, dot times, and anchor elevation.
They intentionally do not force different devices onto the same raw origin.

## OnePlus missing-barometer policy

Both OnePlus records are frozen as:

```text
has_barometer=false
core_imu_barometer_training_eligible=false
main_height_evaluation_eligible=false
imu_only_extension_eligible=true
missing_modality_extension_eligible=true
pressure_zero_fill_allowed=false
pressure_interpolation_allowed=false
other_device_pressure_substitution_allowed=false
```

Their valid IMU intervals remain in the audit tables but have
`core_fusion_eligible=false` and validity reason
`valid_imu_only_missing_barometer`.

## Nexus pressure anomalies

The deterministic quality rule is:

```text
ok iff pressure_raw_hpa is finite and 300 <= pressure_raw_hpa <= 1100
```

The four AS4 Nexus events outside this range are:

| application timestamp (ms) | sensor timestamp (ns) | raw hPa | flag |
| ---: | ---: | ---: | --- |
| 1510867680858 | 2173501861345 | 1876.429932 | `above_audit_range` |
| 1510867680859 | 2173531127702 | 169.149994 | `below_audit_range` |
| 1510868167502 | 2660165693184 | 1943.329956 | `above_audit_range` |
| 1510868167502 | 2660187269112 | 213.469986 | `below_audit_range` |

Raw values and timestamps are preserved. Phase 2.5 did not clip, replace,
interpolate, or remove them. Because overlapping all-pairs intervals can contain
the same event, 8,028 AS4 all-pairs rows carry
`contains_pressure_anomaly=true`; those rows are correlated and the count is not
an anomaly-event count. Phase 3 must store both `pressure_raw_hpa` and
`pressure_quality_flag`.

## Implementation and outputs

Implemented or updated versioned files:

- `src/barofusion/datasets/perfloc.py`;
- `src/barofusion/datasets/perfloc_intervals.py`;
- `scripts/validate_perfloc_phase2_5.py`;
- `configs/data.yaml`;
- `configs/perfloc_phase2_5_schema.yaml`;
- `docs/PERFLOC_FORMAT_OBSERVED.md`;
- `tests/test_perfloc_intervals.py`;
- `PHASE_2_REPORT.md` (a clearly labeled correction of the earlier 1 ms
  boundary wording).

Generated ignored audit artifacts:

- `outputs/audits/perfloc_anchor_report.csv` (1,010 anchor rows);
- `outputs/audits/perfloc_anchor_interval_report.csv` (84,120 candidate pairs);
- `outputs/audits/perfloc_anchor_interval_summary.csv`;
- `outputs/audits/perfloc_timebase_validation.csv`;
- `outputs/audits/perfloc_pressure_anomaly_report.csv`;
- `outputs/audits/perfloc_phase2_5_metadata/*.json` (10 device records);
- `outputs/audits/perfloc_timebase_plots/*.png` (4 collection runs);
- `outputs/audits/perfloc_phase2_5_manifest.json`;
- configuration snapshot plus stdout/stderr logs.

The report is mirrored at `outputs/reports/PHASE_2_5_REPORT.md` after final test
and Git-state capture.

## Verification

The real-data audit command is:

```bash
.venv/bin/python scripts/validate_perfloc_phase2_5.py \
  --paths-config configs/paths.yaml
```

It audited at least one real AS4 and one real AS5 record; in fact it audited all
five devices in each scenario. The process completed successfully with empty
stderr. The full repository suite then completed with:

```text
41 passed in 8.69s
```

The pytest stdout/stderr logs are stored under `outputs/reports/`.

## Phase boundary

Phase 3 has not started. Work stops after the Phase 2.5 commit pending explicit
approval.

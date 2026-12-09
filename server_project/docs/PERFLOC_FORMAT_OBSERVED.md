# PerfLoc format observed in Phase 2

## Scope and access policy

This document records direct observations of the NIST PerfLoc Additional
Training Data. The raw root is configured only in the ignored
`configs/paths.yaml`; no machine-specific absolute path is stored here. The raw
archives and extracted files are read-only. Audit CSV, JSON, plots, and logs are
written below the configured output root.

The official packages were obtained from the NIST PerfLoc distribution:

| Archive | Bytes | SHA-256 |
| --- | ---: | --- |
| `Protocol_Buffers.zip` | 7,168 | `f15164706ffeffa9fa7ab0eddcbc8ee1a93b6d1bde6cf20b463658884a0a4514` |
| `Four_Phones.zip` | 374,145,985 | `782afd223d53e6e27002f24ac4c6f6c4bf442333b27632d642b1b35010f7c240` |
| `Google_Pixel_XL.zip` | 72,494,677 | `07fa7b63c9b24d765b9a5e2e882c509bd622785e869fd5e21d7488a41309febd` |

ZIP CRC checks and server-side SHA-256 verification passed before extraction.
The read-only raw tree occupies approximately 1.5 GiB and contains 115 files
and 43 directories including the three archives. A recursive listing is saved
as `outputs/audits/perfloc_raw_tree.txt`.

## Observed directory structure

The important shape is:

```text
raw/
  archives/
    Four_Phones.zip
    Google_Pixel_XL.zip
    Protocol_Buffers.zip
  extracted/
    protocol_buffers/
      cellular_data.proto
      dot_data.proto
      gps_data.proto
      meta_data.proto
      sensor_data.proto
      wifi_data.proto
    Four_Phones/
      AS1/ ... AS6/
        <scenario table>.csv
        LG/ Nexus/ OnePlus/ Samsung/
          <actual prefix>_Sensors_New.pbs
          <actual prefix>_Dots_New.pbs
          <actual prefix>_Metadata.pbs
    Google_Pixel/
      AS1/ ... AS7/
        <scenario table>.csv
        <actual prefix>_Sensors_New.pbs
        <actual prefix>_Dots_New.pbs
        <actual prefix>_Metadata.pbs
```

The parser recursively discovers and classifies actual filenames. It does not
require the literal basenames `Sensors.pbs` or `Dots.pbs`. Inventory found 31
run-device records: five per scenario for AS1--AS6 and one for AS7.

Scenario metadata observed in the package are AS1 walking backwards, AS2
sidestepping, AS3 crawling, AS4 stairs, AS5 elevator, AS6 push cart, and AS7
phone-attitude estimation. Phase 2 deeply audited only AS4 and AS5.

## Official Protocol Buffer definitions

All six official `.proto` files were present. They have no `syntax` declaration,
so the compiler emits a warning and uses its proto2 default. The checked-in
copies and generation details are in
`src/barofusion/datasets/perfloc_proto/README.md`; their SHA-256 hashes match the
distributed files byte for byte.

Observed framing is not identical for every file type:

- Sensors: repeated `SensorReading` messages, each prefixed by a protobuf
  varint byte length, matching Java `writeDelimitedTo` output;
- Dots: repeated length-delimited `DotReading` messages;
- Metadata: one non-delimited `Metadata` message occupying the complete file;
- scenario description: CSV, not protobuf.

Generated modules were produced with `grpcio-tools 1.83.0`, bundled
`libprotoc 35.1`, and `protobuf 7.35.1`. Runtime protobuf is 7.35.1. The server's
system `protoc 3.12.4` was not used because its generated Python was incompatible
with the project runtime.

## Identifiers and grouping

Every audited row carries the following stable fields:

| Field | Observed source or construction |
| --- | --- |
| `dataset_id` | constant `nist-perfloc-additional-training-2017` |
| `building_id` | `Metadata.environment_description`, observed as `NIST-219` |
| `scenario_id` | actual AS directory name |
| `collection_run_id` | scenario plus `Metadata.measurement_id` |
| `device_id` | manufacturer, model, and brand from `Metadata.device` |
| `sensor_file_id` | actual Sensors filename stem |

The four phone directories with a shared scenario and measurement ID receive the
same collection-run ID. Google Pixel data use separate measurement IDs and are
independent runs. This creates two distinct evaluation units for later phases:

- paired-device: different phones in one four-phone collection run;
- independent-run: a complete collection with its own collection-run ID.

Phase 2 creates only metadata fields for these units and performs no experiment.

The focus inventory has four collection runs and ten run-device records:

| Scenario | Collection run | Devices | Unit |
| --- | --- | ---: | --- |
| AS4 | `perfloc-additional-as4-2017111601` | 4 | paired-device |
| AS4 | `perfloc-additional-as4-2017101603` | 1 | independent-run |
| AS5 | `perfloc-additional-as5-2017111702` | 4 | paired-device |
| AS5 | `perfloc-additional-as5-2017111703` | 1 | independent-run |

## Sensor messages and metadata

The official `SensorReading` schema contains sequence number, application
timestamp, last-dot number, Android sensor type, sensor-event timestamp,
accuracy, and repeated float values. Metadata supplies the device description,
experiment fields, initial average pressure, and Android sensor descriptors.

AS4 and AS5 both contain accelerometer, gyroscope, magnetometer, and pressure
data at the scenario level. Every device contains accelerometer, gyroscope, and
magnetometer. The OnePlus ONE A2001 has no pressure stream in either AS4 or AS5;
it is retained and explicitly marked `pressure_present=false`. The other four
devices in each scenario contain pressure.

Additional observed Android or vendor sensor types are fully enumerated in
`perfloc_stream_report.csv`; Phase 2 records them but does not interpret or
transform them. Examples include gravity, linear acceleration, rotation vectors,
step detector/counter, light, proximity, and vendor-specific motion sensors.

Across the ten focus records:

- duration is 521.022--741.158 s for AS4 and 167.357--197.380 s for AS5;
- accelerometer and gyroscope rates are approximately 99.17--101.59 Hz;
- magnetometer rates are approximately 49.58--100.59 Hz;
- pressure rates vary by device from approximately 5.586 to 76.900 Hz;
- empty-value rates for the required streams are recorded per stream and
  per run rather than inferred from a nominal sampling rate;
- no pressure or IMU resampling was performed.

Exact sample counts, rates, median/P95/max intervals, gaps, and value ranges for
every run and device are in `perfloc_sequence_report.csv` and
`perfloc_stream_report.csv`.

## Pressure unit and value semantics

The raw pressure unit is identified as hPa from three independent forms of
evidence:

1. Android documents `TYPE_PRESSURE` as sensor type 6 and defines
   `SensorEvent.values[0]` in hPa (millibar);
2. PerfLoc Metadata records type 6 with string type
   `android.sensor.pressure`, and its initial-average-pressure values are near
   the decoded stream values;
3. physically valid decoded values are predominantly approximately
   992.78--1005.99, which is consistent with hPa and not Pa.

Each observed pressure event serializes three float slots. Only `values[0]` is
the Android pressure value; the two additional zero-filled slots are preserved
as value-width metadata and are not counted as pressure samples. Conversion is
explicit and sample preserving:

```text
pressure_pa = pressure_raw_hpa * 100
```

The AS4 Nexus pressure stream contains four finite outliers outside the audit
quality range 300--1100 hPa; its full raw range is 169.15--1943.33 hPa while its
valid range is 998.29--1000.11 hPa. Both raw extrema and valid-range extrema are
reported. These observations are not silently clipped or repaired.

## Timestamp clocks and audit

Three timestamp fields are retained without forced alignment:

- SensorReading application timestamp: milliseconds, observed as 13-digit Unix
  epoch time and consistent with `Metadata.time_created`;
- Dot timestamp: milliseconds on the same application/Unix clock and directly
  overlapping the sensor application range;
- SensorEvent timestamp: nanoseconds since device boot, as stated in the
  official schema and consistent with its magnitude and increments.

For each stream, both application and sensor-event clocks are audited for
duration, rate, positive-dt median/P95/max, duplicate timestamps, rollbacks, and
long gaps. Application millisecond timestamps contain duplicates because several
high-rate/interleaved events quantize to the same millisecond. No application
timestamp rollback, sensor timestamp duplicate, sensor timestamp rollback,
sequence-number duplicate, or sequence-number rollback was observed in AS4/AS5.
The reports retain duplicate and gap counts; no samples are reordered or
dropped.

The application-minus-sensor clock offset is also reported per stream. Its
within-record range reaches about 1.07 s for some four-phone devices, so Phase 2
does not assert a perfect affine clock relationship and applies no correlation-
based correction.

The paired four-phone runs share measurement IDs and dot index sequences, but
their raw common-dot application timestamps differ by approximately 41.6 s. AS4
has a median max-device skew of 41,565 ms and AS5 41,586 ms. Consequently
`different_devices_synchronized=false` on the raw clock evidence even though the
records belong to the same physical collection group. No offset was estimated or
applied.

## Dots, coordinates, and sparse height intervals

The scenario CSV columns observed are Index, change-in-direction code,
turn-of-body code, Notes, Easting (m), Northing (m), and Elevation (m). There is
no floor column. Every decoded dot index maps one-to-one to one scenario row.
Elevation is complete and expressed in metres.

No duplicate/rollback dot timestamp, duplicate/rollback dot index, missing
elevation, or repeated consecutive 3D coordinate was observed. Nine of ten
records have their first dot 1--9 ms before the first SensorReading application
timestamp; all other dots overlap. Phase 2 used the union of all SensorReading
types for this boundary test. This boundary fact is recorded rather than
shifting either clock.

AS4 has 183 anchors per device, an elevation range of 14.5674 m, and returns to
its starting elevation. AS5 has 19 anchors per device, an elevation range of
7.0931 m, and also returns to its starting elevation. After requiring positive
duration, finite endpoint elevations, both endpoints inside sensor coverage, and
nonzero height change:

- AS4 has 181 valid sparse-height intervals for four records and 182 for the
  AS4 Nexus record whose anchors are all inside the sensor range;
- AS5 has 10 valid sparse-height intervals per record; the boundary-excluded
  first interval has zero height change and therefore does not change this count.

Each valid supervision row contains start/end timestamps, start/end elevations,
interval duration, and height delta. The interval data are audit metadata only;
no few-shot calibration or model evaluation occurs in Phase 2.

## Phase 2.5 frozen sparse-supervision semantics

Phase 2.5 separates four overlapping interval families. An anchor is one
official `DotReading` joined one-to-one by dot index to the corresponding
scenario-table row. Anchors are stably ordered by their application-clock
timestamp. For `n` anchors on one device:

- `adjacent_anchor_candidates` are the `n - 1` chronological pairs `(i, i+1)`;
- `adjacent_anchor_intervals` are valid members of that adjacent set;
- `non_overlapping_anchor_intervals` are selected deterministically from valid
  adjacent intervals by chronological greedy selection, with no shared anchor;
- `all_valid_anchor_pairs` are all valid chronological pairs `(i, j), i < j`.

A Phase 2.5 valid anchor pair has positive duration, finite endpoint elevations,
nonzero height difference, and complete endpoint coverage by both the native
accelerometer and native gyroscope application-clock streams. Pressure is not
required for membership because the OnePlus records are intentionally retained
for IMU-only work. `core_fusion_eligible` additionally requires an actual
barometer and complete native pressure coverage. Sample counts use the closed
interval `[start_timestamp_raw, end_timestamp_raw]`; no stream is resampled.

The Phase 2 counts of 906 (AS4) and 50 (AS5) were **not** all-pairs counts. They
were valid nonzero adjacent intervals under the Phase 2 union-of-SensorReading
coverage rule. AS4 has 183 anchors per device and therefore 182 adjacent
candidates per device (910 total). Four first intervals were outside the union
boundary, producing `181 * 4 + 182 = 906`. AS5 has 19 anchors per device and 18
adjacent candidates per device (90 total); 40 have zero height change, producing
50 valid nonzero adjacent intervals. Thus neither count is caused by duplicate
dots or combinatorial enumeration.

The stricter stream-specific Phase 2.5 rule makes the first AS4 interval on all
five devices incomplete: the Nexus first anchor was inside the union of sensor
types but was earlier than the accelerometer/gyroscope coverage. The frozen AS4
adjacent count is therefore 905, not 906. This is an explicit definition change,
not data deletion. The historical Phase 2 count remains documented above.

### Observed interval counts

| Scenario | Anchors/device | Adjacent candidates | Phase 2 legacy valid adjacent | Phase 2.5 valid adjacent | Non-overlapping valid | All candidate pairs | All valid pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AS4 | 183 | 910 | 906 | 905 | 455 | 83,265 | 80,105 |
| AS5 | 19 | 90 | 50 | 50 | 30 | 855 | 580 |

Each device contributes 16,653 candidate / 16,021 valid all-pairs intervals in
AS4 and 171 candidate / 116 valid all-pairs intervals in AS5. Each contributes
181 valid adjacent and 91 non-overlapping intervals in AS4, and 10 valid
adjacent and 6 non-overlapping intervals in AS5. The exact per-device,
collection-run, scenario, and dataset aggregates are frozen in
`perfloc_anchor_interval_summary.csv`.

All-pairs intervals reuse anchors and overlap heavily. They are height-correlated
views of a device run, not independent test samples. No interval-level random
split is allowed: every interval inherits `split_group_id=collection_run_id`, and
the complete collection run must remain in one split. Formal evaluation defaults
to `non_overlapping_anchor_intervals`, with `adjacent_anchor_intervals` as the
secondary predefined family. All-pairs rows are retained for audit and coverage
analysis only.

### Interval distributions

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

AS4 contains 33 distinct elevations and many genuine, closely spaced official
anchors along the stair/path trace. There are no repeated dot indices or
timestamps, no missing elevations, and no repeated consecutive 3D coordinates.
The high legacy count of 906 therefore comes from real high-frequency adjacent
anchors, not duplicate dots, duplicate records, or all-pair enumeration.

### Frozen interval columns

`perfloc_anchor_interval_report.csv` contains every candidate pair and the full
Phase 2.5 schema: dataset/scenario/building/run/device identifiers; start/end
anchor IDs; raw and local-frame start/end timestamps; duration; endpoint
elevations and height difference; adjacent and non-overlapping flags; complete
pressure/IMU coverage flags; native pressure and combined accelerometer plus
gyroscope sample counts; and a `validity_reason`. It also records barometer
presence, pressure anomaly counts, core-fusion eligibility, correlation group,
and the collection-run split group. The per-anchor
`perfloc_anchor_report.csv` carries the same fields for its following adjacent
interval; the terminal anchor is explicitly marked `no_adjacent_end_anchor`.

The machine-readable contract is `configs/perfloc_phase2_5_schema.yaml`.

## Phase 2.5 timebase validation

Application timestamp and dot timestamp are 13-digit Unix-epoch milliseconds.
Sensor timestamp is Android elapsed-realtime/boot nanoseconds. Each
`SensorReading` contains its application and sensor-event timestamp together,
so their device-local offset and residual can be inspected without correlating
sensor values. For every device, the local analysis origin is the first
SensorReading application timestamp; sensor origin and first-dot origin are
also retained verbatim in `perfloc_timebase_validation.csv` and per-device JSON.

Across all ten focus records, required accelerometer/gyroscope timestamps and
dots are monotonic with no rollback. The first dot is 0--9 ms before the first
overall SensorReading; this is at most one native IMU sample interval. A
data-derived 20 ms boundary tolerance (two approximately 10 ms median IMU
intervals) establishes compatibility for visualization only; it does not make
an incomplete interval valid. Application-minus-sensor local residual ranges
are 33.802--169.550 ms for the required streams. All ten devices pass the
internal timebase compatibility audit.

In paired-device runs, the median max-device raw dot skew is 41,565 ms for AS4
and 41,586 ms for AS5. This shows that raw epoch timestamps are not synchronized
between phones; it does not invalidate each phone's internal dot-to-sensor
mapping. No cross-device offset is estimated or applied. `collection_run_id` is
used only for grouping and paired-device analysis. The four collection-run
diagnostic plots display each device in its own local frame, including sensor,
accelerometer, gyroscope and pressure ranges, dot timestamps, and anchor
elevation.

## Phase 2.5 modality and pressure-quality policies

OnePlus is frozen as `has_barometer=false`. It is excluded from core
IMU+barometer training and the main height evaluation, retained for IMU-only and
missing-modality extensions, and never zero-filled, interpolated, or supplied
with another phone's pressure.

The four AS4 Nexus pressure outliers remain unchanged. The deterministic quality
rule is `ok` only when the raw hPa value is finite and within `[300, 1100]`;
otherwise it is flagged `below_audit_range`, `above_audit_range`, or
`nonfinite`. The observed raw anomalies are 1876.4299, 169.1500, 1943.3300, and
213.4700 hPa. No Phase 2.5 repair or replacement is performed. Phase 3 must
preserve both `pressure_raw_hpa` and `pressure_quality_flag`.

## Output contract and limitations

Phase 2 writes the following ignored artifacts under the configured output root:

- `audits/perfloc_sequence_report.csv`;
- `audits/perfloc_stream_report.csv`;
- `audits/perfloc_anchor_report.csv`;
- `audits/perfloc_inventory_report.csv`;
- `audits/perfloc_scenario_report.csv`;
- `audits/perfloc_metadata/*.json`;
- `audits/perfloc_plots/AS4_Google_Pixel_diagnostics.png`;
- `audits/perfloc_plots/AS5_Google_Pixel_diagnostics.png`;
- `audits/perfloc_audit_manifest.json`.

Each diagnostic plot includes pressure, anchor elevation, sampling intervals,
and accelerometer/gyroscope magnitude. The audit performs no neural-network
training, resampling, pseudo-labeling, test-sequence calibration, unified
Parquet conversion, or Phase 3 work. Audit seed count is zero because all Phase
2 operations are deterministic parsing and descriptive statistics.

## Official references

- NIST PerfLoc data: <https://www.nist.gov/ctl/pscr/perfloc-data>
- NIST PerfLoc user guide: <https://www.nist.gov/ctl/pscr/perfloc-user-guide>
- NIST dataset record: <https://data.nist.gov/od/id/mds2-3145>
- Android `SensorEvent`: <https://developer.android.com/reference/android/hardware/SensorEvent>
- Android `Sensor`: <https://developer.android.com/reference/android/hardware/Sensor>

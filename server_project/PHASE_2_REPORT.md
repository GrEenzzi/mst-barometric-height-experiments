# Phase 2 Report: PerfLoc protobuf parsing and audit

## Result

Phase 2 is complete and its acceptance checks pass. Phase 3 was not started.
The work used CPU only and performed deterministic parsing/auditing with zero
random seeds.

No stopping condition was triggered:

- all six official Protocol Buffer definitions were present;
- all Dots files map one-to-one to their scenario coordinate tables;
- all AS4/AS5 anchors have usable elevation in metres;
- dot and SensorReading application timestamps overlap;
- AS4 and AS5 contain pressure at the scenario level;
- every discovered collection has Sensors, Dots, Metadata, and one scenario
  table;
- device and collection-run identities are recoverable from Metadata.

The OnePlus ONE A2001 has no pressure stream in AS4 or AS5. This is recorded as
a device-level missing sensor, not treated as a corrupt scenario, because the
other four devices in each scenario contain pressure and the execution plan
requires missing sensors to be reported per device.

## Raw data acquisition and persistence

The three official NIST packages were downloaded, verified, extracted into the
machine-local PerfLoc root configured in ignored `configs/paths.yaml`, and made
read-only. No raw file was copied into Git. Derived audits, metadata, plots,
config snapshots, and logs are stored below the configured persistent output
root.

| Archive | Bytes | SHA-256 |
| --- | ---: | --- |
| `Protocol_Buffers.zip` | 7,168 | `f15164706ffeffa9fa7ab0eddcbc8ee1a93b6d1bde6cf20b463658884a0a4514` |
| `Four_Phones.zip` | 374,145,985 | `782afd223d53e6e27002f24ac4c6f6c4bf442333b27632d642b1b35010f7c240` |
| `Google_Pixel_XL.zip` | 72,494,677 | `07fa7b63c9b24d765b9a5e2e882c509bd622785e869fd5e21d7488a41309febd` |

ZIP CRC checks and source/destination SHA-256 checks passed. The complete raw
tree is approximately 1.5 GiB, with 115 files and 43 directories including the
archives. All raw directories are mode 555 and no raw path has a write bit.

The observed recursive structure is recorded in
`outputs/audits/perfloc_raw_tree.txt`. It contains:

- `protocol_buffers/` with six `.proto` files;
- `Four_Phones/AS1` through `AS6`, each containing one scenario CSV and four
  device directories;
- `Google_Pixel/AS1` through `AS7`, each containing a scenario CSV and protobuf
  files directly in the scenario directory;
- actual filenames ending in forms such as `_Sensors_New.pbs`,
  `_Dots_New.pbs`, and `_Metadata.pbs`.

The parser discovers these files recursively and does not assume fixed literal
filenames.

## Official protobuf generation

The official schemas are versioned under
`src/barofusion/datasets/perfloc_proto/schema/`. Their hashes match the
distributed `.proto` files exactly. The generated Python modules use:

- `grpcio-tools 1.83.0`;
- bundled `libprotoc 35.1`;
- code-generation and runtime `protobuf 7.35.1`.

The server system compiler is `libprotoc 3.12.4`; it was not used for the
checked-in modules because that generated code was incompatible with the
project's protobuf runtime. The exact command, source hashes, and warning about
the upstream schemas' omitted `syntax` declaration are in
`src/barofusion/datasets/perfloc_proto/README.md`.

Observed framing is:

- Sensors: repeated size-delimited `SensorReading` messages;
- Dots: repeated size-delimited `DotReading` messages;
- Metadata: one non-delimited `Metadata` message;
- scenario coordinates: CSV keyed by dot index.

No protobuf field was inferred from binary bytes.

## Implementation

Phase 2 added or updated:

- `src/barofusion/datasets/perfloc.py`;
- `src/barofusion/datasets/perfloc_proto/` official schemas, generated modules,
  and provenance README;
- `.gitattributes` rule preserving official schema bytes, including CRLF;
- `scripts/audit_perfloc.py`;
- `docs/PERFLOC_FORMAT_OBSERVED.md`;
- `docs/DATA_SOURCES.md`;
- `configs/data.yaml`;
- `tests/test_perfloc_parser.py`;
- `pyproject.toml` protobuf runtime constraint.

The parser uses stable identifiers derived from observed content:

- `dataset_id = nist-perfloc-additional-training-2017`;
- `building_id = Metadata.environment_description` (`NIST-219`);
- `scenario_id` from the actual AS directory;
- `collection_run_id` from scenario plus `Metadata.measurement_id`;
- `device_id` from manufacturer, model, and brand;
- `sensor_file_id` from the actual Sensors filename stem.

Inventory contains 31 run-device records: five each for AS1--AS6 and one for
AS7. The deep AS4/AS5 audit contains ten records in four collection runs: one
four-device paired run and one independent Google Pixel run per scenario.

## Per-device AS4/AS5 summary

Counts and rates below are based on application timestamps. `Valid intervals`
require two finite-elevation anchors with positive duration, nonzero height
change, and both endpoints inside the sensor time range. Full median/P95/max dt,
gap, duplicate, missing-value, and timestamp-clock statistics are in the CSV
reports.

| Scenario | Device | Duration s | Acc samples @ Hz | Gyro samples @ Hz | Mag samples @ Hz | Pressure samples @ Hz | Raw pressure hPa | Anchors | Valid intervals |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| AS4 | Google Pixel XL | 521.022 | 51,668 @ 99.167 | 51,668 @ 99.168 | 25,835 @ 49.583 | 5,217 @ 10.012 | 1000.628--1002.390 | 183 | 181 |
| AS4 | LGE VS986 | 733.487 | 74,510 @ 101.582 | 74,510 @ 101.582 | 67,839 @ 92.488 | 56,168 @ 76.577 | 996.681--998.707 | 183 | 181 |
| AS4 | OnePlus ONE A2001 | 735.363 | 73,019 @ 99.297 | 73,019 @ 99.297 | 73,020 @ 99.297 | absent | absent | 183 | 181 |
| AS4 | Motorola Nexus 6 | 741.158 | 73,595 @ 99.297 | 73,595 @ 99.297 | 55,814 @ 75.308 | 23,926 @ 32.281 | 169.150--1943.330 raw; 998.290--1000.110 valid | 183 | 182 |
| AS4 | Samsung SM-G920V | 738.713 | 74,305 @ 100.586 | 74,305 @ 100.586 | 74,305 @ 100.586 | 4,127 @ 5.586 | 992.780--994.770 | 183 | 181 |
| AS5 | LGE VS986 | 192.532 | 19,559 @ 101.586 | 19,559 @ 101.584 | 17,929 @ 93.117 | 14,805 @ 76.900 | 1003.344--1004.439 | 19 | 10 |
| AS5 | OnePlus ONE A2001 | 190.802 | 18,946 @ 99.295 | 18,946 @ 99.295 | 18,947 @ 99.297 | absent | absent | 19 | 10 |
| AS5 | Motorola Nexus 6 | 197.380 | 19,600 @ 99.296 | 19,600 @ 99.296 | 14,867 @ 75.323 | 6,372 @ 32.282 | 1005.050--1005.990 | 19 | 10 |
| AS5 | Samsung SM-G920V | 195.153 | 19,632 @ 100.594 | 19,632 @ 100.594 | 19,632 @ 100.594 | 1,090 @ 5.586 | 999.570--1000.580 | 19 | 10 |
| AS5 | Google Pixel XL | 167.357 | 16,601 @ 99.189 | 16,601 @ 99.190 | 8,300 @ 49.595 | 1,673 @ 9.997 | 1001.365--1002.280 | 19 | 10 |

Required streams contain zero empty-value messages and zero nonfinite scalar
values. Four finite AS4 Nexus pressure values lie outside 300--1100 hPa and are
reported as outliers without clipping. Android pressure type 6 serializes three
float slots in these files; only official `values[0]` is pressure, while the two
zero-filled extra slots are retained as width metadata.

## Unit evidence

Pressure is recorded as raw hPa because:

1. Android defines `TYPE_PRESSURE` as type 6 and `SensorEvent.values[0]` in hPa;
2. PerfLoc Metadata identifies type 6 as `android.sensor.pressure` and records
   initial-average-pressure values consistent with the streams;
3. valid decoded values are approximately 992.78--1005.99, consistent with hPa.

The canonical conversion is `pressure_pa = pressure_raw_hpa * 100`. Reports
retain the raw range and conversion rule. No conversion was written back into
raw files and no stream was resampled.

## Timestamp audit

Evidence supports these clocks:

- application and dot timestamps: Unix epoch milliseconds;
- sensor-event timestamps: nanoseconds since device boot.

Per-stream audit includes monotonicity, duplicates, long gaps, rates, and
median/P95/max dt on both clocks, plus the application-minus-sensor offset range.
No application rollback, sensor timestamp duplicate or rollback, sequence-number
duplicate, or sequence-number rollback was observed. Millisecond application
timestamps have expected duplicate values under high-rate and interleaved sensor
events. Required streams contain 166 application-clock long-gap events under the
documented five-median-dt audit rule; their sensor-event clocks contain none.
Nothing was reordered, interpolated, shifted, or correlated to repair clocks.

The paired four-phone records share a measurement ID and dot-index sequence, but
raw common-dot clock evidence is not synchronized:

| Scenario | Shared collection run | Common-dot skew min/median/max ms | Skew range ms | Common sensor overlap s | Raw clocks synchronized |
| --- | --- | --- | ---: | ---: | --- |
| AS4 | `perfloc-additional-as4-2017111601` | 41,525 / 41,565 / 41,713 | 188 | 693.782 | no |
| AS5 | `perfloc-additional-as5-2017111702` | 41,560 / 41,586 / 41,599 | 39 | 149.215 | no |

They remain grouped as paired-device members of the same physical collection,
but `different_devices_synchronized=false`. Phase 2 estimated and applied no
clock offset.

## Anchor audit

Every Dots file maps exactly to its scenario CSV. Easting, Northing, and
Elevation are in metres; no floor column exists. Elevation is complete. No
duplicate or rollback dot timestamps, duplicate or rollback dot indices,
missing elevations, or repeated consecutive 3D coordinates were found.

AS4 has 183 anchors per device and a 14.5674 m elevation range. AS5 has 19
anchors per device and a 7.0931 m range. Both scenarios return to their starting
elevation, so net full-run height is zero. Phase 2 classified nine records as
having their first dot just before the first SensorReading application
timestamp; the Phase 2.5 exact boundary audit refined the offsets to 1--9 ms
(the original 1 ms wording was too narrow). These are marked partial coverage;
the clock is not shifted.

Final valid sparse-height intervals are:

- AS4: 906 across five devices (181, 181, 181, 182, 181);
- AS5: 50 across five devices (10 each).

The Phase 2 anchor report stores start/end time, start/end elevation, delta
time, delta height, sensor-coverage status, and validity for each adjacent
interval. Phase 2.5 separately enumerates and labels every chronological anchor
pair and applies stricter per-IMU-stream coverage.

## Outputs

Generated ignored artifacts include:

- `outputs/audits/perfloc_sequence_report.csv`;
- `outputs/audits/perfloc_stream_report.csv`;
- `outputs/audits/perfloc_anchor_report.csv`;
- `outputs/audits/perfloc_inventory_report.csv`;
- `outputs/audits/perfloc_scenario_report.csv`;
- ten `outputs/audits/perfloc_metadata/*.json` files;
- `outputs/audits/perfloc_audit_manifest.json`;
- `outputs/audits/perfloc_paths_config_snapshot.yaml`;
- representative AS4/AS5 diagnostic plots containing pressure, anchor elevation,
  sampling intervals, and IMU magnitudes;
- persistent audit, pytest, and smoke-test logs under `outputs/reports/`;
- this report at both repository root and `outputs/reports/PHASE_2_REPORT.md`.

## Verification

- Python compile check: passed;
- parser tests using official-schema synthetic protobuf fixtures: 8 passed;
- complete project test suite: 35 passed in 7.60 s;
- real AS4 Google Pixel smoke: passed, 5,217 pressure samples, 183 anchors,
  181 valid intervals;
- real AS5 Google Pixel smoke: passed, 1,673 pressure samples, 19 anchors,
  10 valid intervals;
- full AS4/AS5 audit: passed with empty stderr;
- diagnostic plots were rendered and visually inspected;
- `git diff --check`: passed.

All tests and audits use zero random seeds because they are deterministic parsing
and descriptive-statistics operations.

## Explicitly not performed

Phase 2 did not train a neural network, resample pressure or IMU, generate height
pseudo-labels, calibrate a test sequence with anchors, produce unified Parquet,
or start Phase 3.

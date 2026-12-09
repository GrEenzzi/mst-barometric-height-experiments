# Data sources

## Status

ADVIO was observed and audited in Phase 1. PerfLoc Additional Training Data was
downloaded from the official NIST distribution and observed in Phase 2.

## ADVIO

Observed use:

- 23 complete sequence directories;
- headerless iPhone accelerometer, gyroscope, and native barometer CSV files;
- ARKit poses and 100 Hz reference poses;
- sparse fixpoints;
- an external manually reviewed candidate-interval annotation file.

Observed fields, units, axes, timing, anomalies, and source evidence are in
docs/ADVIO_FORMAT_OBSERVED.md. The reference is an inertial smoother using the
same iPhone IMU plus manual position fixes; it is not independent sensor ground
truth. ADVIO-23 has catastrophic ARKit divergence.

## NIST PerfLoc Additional Training Data

Observed packages are Four_Phones (AS1--AS6), Google_Pixel (AS1--AS7), and the
official protocol_buffers package. Phase 2 deeply audited AS4 stairs and AS5
elevator data. The observed filenames include suffixes such as
`_Sensors_New.pbs` and `_Dots_New.pbs`; readers discover them recursively rather
than assuming fixed basenames.

The six checked-in schemas under
`src/barofusion/datasets/perfloc_proto/schema/` are byte-identical copies of the
official distributed definitions. Sensors and Dots contain size-delimited
messages; Metadata is one raw protobuf message. Scenario CSV rows map dot index
to Easting, Northing, and Elevation in metres.

Application and dot timestamps are Unix epoch milliseconds. Android sensor-event
timestamps are elapsed-realtime nanoseconds since boot. No cross-clock or
cross-device alignment was applied. Android pressure type 6 uses `values[0]` in
hPa; conversion to the canonical unit is `Pa = hPa * 100`. Some protobuf events
serialize two extra zero-filled value slots, which are not pressure samples.

Collection grouping uses scenario plus `Metadata.measurement_id`. The four-phone
records share a physical collection ID, but their raw application clocks have an
approximately 41.6 s common-dot skew, so they are not marked timestamp-
synchronized. Detailed evidence and exceptions are in
`docs/PERFLOC_FORMAT_OBSERVED.md`.

## Storage contract

The roots in `configs/paths.yaml` are external inputs. Raw data is read-only.
Derived data and all outputs use separate configured roots and are excluded from
Git.

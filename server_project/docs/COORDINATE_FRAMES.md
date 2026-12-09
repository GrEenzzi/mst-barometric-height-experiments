# Coordinate Frames and Orientation Retention

## Canonical convention

Canonical world positions use a right-handed frame with positive Z upward.
Transforms act on column vectors:

```text
p_canonical = R_source_to_canonical @ p_raw
```

Every sequence metadata file records the matrix, determinant, axis exchange,
source frame, canonical frame, and scope. A matrix may describe position axes
without claiming that an unresolved device orientation has been converted.

## ADVIO ground truth and ARKit

Phase 1/1.5 established that both distributed reference translation and ARKit
world translation are right-handed with raw positive Y upward. Their verified
source-to-canonical matrix is:

```text
R = [[1,  0,  0],
     [0,  0, -1],
     [0,  1,  0]]
```

Therefore:

```text
x_c =  x_raw
y_c = -z_raw
z_c =  y_raw
```

`det(R)=+1` and `R R^T=I`; handedness is preserved. The transformation only
normalizes axes. It does not align ARKit's independent origin or yaw with the
ground-truth trajectory.

### Quaternion order and transformation direction

The distributed pose tail is verified as scalar-first `w,x,y,z`. Phase 1.5 also
froze a critical limitation: the public evidence does not resolve whether the
stored pose quaternion is the active body-to-world or passive inverse mapping.
Applying a basis-change formula without that direction would be a guess.

Phase 3 therefore:

- retains `qw,qx,qy,qz` in source `wxyz` order;
- duplicates them as explicit raw quaternion columns for reversibility;
- does not permute, conjugate, multiply, or sign-flip them;
- marks `quaternion_conversion_status=preserved_raw_not_basis_converted`;
- applies the matrix above to translation only.

This makes the direction explicit and preserves the evidence-backed portion of
the conversion. A future quaternion basis conversion requires authoritative
active/passive pose semantics and must version the schema.

ADVIO-23 receives the same lossless translation/quaternion storage, but every
ARKit row has `tracking_valid=false` because the source trajectory diverges by
approximately 22.7 km. Its dense reference, IMU, and barometer remain separate.

## ADVIO IMU and barometer altitude

Accelerometer and gyroscope remain in the unaltered Apple device frame. There is
no inferred device-to-world rotation. ADVIO vendor relative altitude is already
metres and positive upward; it is retained in the barometer table but is not a
replacement for canonical dense reference.

## PerfLoc anchors

The official scenario tables provide Easting, Northing, and Elevation in metres.
For anchor positions the direct mapping is:

```text
x_c = Easting
y_c = Northing
z_c = Elevation
```

The recorded anchor transform is the 3x3 identity with determinant +1. Elevation
is the canonical upward coordinate. No floor field was observed, so `floor_id`
is null rather than inferred.

## PerfLoc IMU and device clocks

PerfLoc supplies no authoritative device pose for rotating Android IMU samples
to East/North/Up. Acceleration and angular velocity therefore remain in each
phone's Android device sensor frame, with the raw axis definition recorded.
Their SI units are verified from the official Android sensor type, protobuf
metadata descriptor, and observed Phase 2 ranges—not inferred from filenames.

Different phones in a paired collection have approximately 41.6 s raw-clock
skew. Each phone uses its own application-clock origin. No spatial orientation
or temporal offset is estimated across devices; `collection_run_id` is used only
for grouped splitting and paired-device analysis.

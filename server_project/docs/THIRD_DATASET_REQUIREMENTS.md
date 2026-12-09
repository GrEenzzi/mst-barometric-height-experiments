# Third-Dataset Requirements

Phase 11.6 accepts a public candidate only when raw pressure measurements retain
one timestamp per native event and an official, pressure-independent metric
vertical reference can be associated with that event timeline without
target-informed alignment.

`Floor_ID`, floor names, activity labels, assumed floor heights, indoor handset
GNSS altitude, barometer-derived altitude, zero-filled KML altitude, and a
black-box trajectory that may use the evaluated pressure are not metric vertical
ground truth.

Full eligibility additionally requires at least three independent cross-floor
runs, at least twenty non-overlapping non-zero metric intervals, at least two
collection scenes or sessions, analyzable event-rate variation, and a license
that permits research publication. Limited eligibility requires two runs and ten
intervals. One smaller valid collection may be mechanism-only evidence.

Missing documentation about metric z, reference independence, or clock mapping
is recorded as `Metadata Insufficient`; it is never silently promoted.

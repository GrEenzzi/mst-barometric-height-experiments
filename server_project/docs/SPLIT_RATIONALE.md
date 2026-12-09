# Phase 5 split rationale

## Decision

The frozen ADVIO protocol is a deterministic manual five-fold grouped split.
The frozen PerfLoc main protocol is four-fold leave-one-collection-run-out.
Both use complete groups, with a second complete group/fold reserved for
validation. No event, horizon, device, or anchor interval is randomly assigned.

These YAMLs freeze the Phase 5 protocol, but candidate ADVIO behavior labels
remain QA annotations and do not become ground truth through this split audit.

## ADVIO audit and assignment

An ordinary sequence-level GroupKFold candidate was rejected because one test
fold contained no sequence with canonical reference height range at least 3 m.
Keeping that split merely to preserve a nominal algorithm would make vertical
evaluation visibly unbalanced.

The deterministic assignment below was selected after auditing complete
sequence height range, pressure range, valid native events, and candidate-event
counts. The 3 m range threshold is only a split-balance diagnostic. Candidate
stairs/elevator/escalator counts are also QA-only balance evidence, never labels
or accuracy targets.

| Outer test fold | Test sequences | Sequences with z range >= 3 m | Sum z range (m) | Sum pressure range (Pa) | Native pressure increments |
|---|---|---:|---:|---:|---:|
| 0 | advio-01, advio-05, advio-15, advio-22 | 2 | 26.074 | 331.29 | 756 |
| 1 | advio-04, advio-06, advio-14, advio-20 | 2 | 29.219 | 340.47 | 711 |
| 2 | advio-02, advio-07, advio-12, advio-13, advio-21 | 2 | 30.635 | 395.91 | 772 |
| 3 | advio-03, advio-08, advio-11, advio-16, advio-18 | 3 | 21.966 | 322.69 | 706 |
| 4 | advio-09, advio-10, advio-17, advio-19, advio-23 | 3 | 18.506 | 276.52 | 634 |

For outer fold `i`, that fold is test, fold `(i + 1) mod 5` is validation, and
the remaining three folds are training. Every overlapping event/horizon index
inherits the complete sequence role. `advio-23` remains eligible for dense
pressure/reference learning but is explicitly ineligible for later main VIO
fusion because of its known ARKit tracking failure.

The audit cannot make elevator candidates uniformly present: folds 0 and 4
have none. These candidates are not formal labels, so the decisive safeguards
are the verified reference-height/pressure variation and complete sequence
grouping. The final counts are in `outputs/audits/split_summary.csv`.

## PerfLoc leave-one-run-out

PerfLoc has only four independent collection runs. The main protocol therefore
leaves one complete run, including every synchronized device, for testing. A
different complete run is validation. The two remaining runs train the model.
The mapping deliberately gives each training role one AS4 and one AS5 run.

| Test run | Scenario | Validation run | Training runs |
|---|---|---|---|
| additional-as4-2017101603 | AS4 | additional-as5-2017111702 | additional-as4-2017111601; additional-as5-2017111703 |
| additional-as4-2017111601 | AS4 | additional-as5-2017111703 | additional-as4-2017101603; additional-as5-2017111702 |
| additional-as5-2017111702 | AS5 | additional-as4-2017101603 | additional-as4-2017111601; additional-as5-2017111703 |
| additional-as5-2017111703 | AS5 | additional-as4-2017111601 | additional-as4-2017101603; additional-as5-2017111702 |

The canonical/YAML identifiers carry the `perfloc-` prefix. The shorter labels
above are for readability only. OnePlus inherits the containing run role but is
not eligible for a core barometer loader or main height result.

The highly unequal adjacent-interval counts are not used to alter group roles.
Training uses the grouped sampler, while primary statistics use the predefined
non-overlapping intervals and aggregate by run/device.

## Paired device analysis

Only the two runs with multiple phones receive paired leave-one-device-out
folds. Each device becomes test once. The validation device is selected from
barometer-equipped devices, and all remaining devices are training. A OnePlus
test fold is retained as missing-modality metadata, with
`test_core_barometer_eligible=false`.

Because train/validation/test phones share the same collection run and motion
conditions, this protocol measures paired device differences. It is not new
route or independent-run generalization; the YAML therefore fixes
`independent_route_generalization=false`.

## Cross-dataset and joint mapping

For ADVIO-to-PerfLoc zero-shot transfer, each ADVIO outer fold contributes its
source training and validation sequences. All PerfLoc runs are target test data.
The corresponding ADVIO training normalizer is reused, and no PerfLoc target
statistics or height labels are fitted. A sequence's first pressure may define
a label-free local pressure reference.

For PerfLoc-to-ADVIO, each of four source rotations reserves one PerfLoc run for
validation and fits on the other three. It is evaluated against each of the five
ADVIO outer test folds, giving 20 deterministic mappings with no target-domain
normalizer fit.

The joint dense+sparse rule is the Cartesian product of the five ADVIO outer
folds and four PerfLoc run folds (20 mappings). Train, validation, and test are
the unions of the corresponding component roles; dataset-specific dense event
and sparse interval targets remain distinct while both are residuals from the
same fixed physics formula.

## Leakage invariants

Automated tests enforce:

- disjoint and exhaustive train/validation/test roles for every complete group;
- all devices in a PerfLoc run inherit its main split role;
- overlapping ADVIO horizons remain inside one owning sequence;
- anchor calibration/training runs do not overlap test runs or anchor pairs;
- normalizers are invariant to validation/test data changes;
- zero-shot targets never enter normalizer fitting;
- samplers cannot select outside their already-filtered split frame;
- candidate annotations are never targets;
- OnePlus never creates a pressure event or core pressure sample;
- all-pairs have zero weight and are neither independent nor core-loader rows;
- `advio-23` remains dense-height eligible and main-VIO ineligible.

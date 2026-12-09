# Phase 1.5 Completion Report

- Status: **complete**
- Generated: 2026-07-28 (Asia/Shanghai)
- Repository: /root/autodl-tmp/baro_height_fusion
- Verified implementation commit:
  8426cd20e88e7558d0ff437790fb1616c7a89b7e
- Scope boundary: data persistence and configuration/metadata policy updates
  only; Phase 2 has not started

## Outcome

The complete ADVIO tree was copied from the server overlay to persistent
storage and independently verified by file count, logical byte count, directory
set, and per-file SHA-256. The original tree remains in place.

The machine-local ignored path configuration now selects the persistent copy.
The public example retains placeholders. The Phase 1 ADVIO audit was rerun from
the persistent copy, and the formal metadata now records the approved ADVIO-23
modality policy, coordinate transform, determinant, quaternion order, and
conversion/retention rules.

No PerfLoc work, Phase 2 parsing, preprocessing, model training, split
generation, mode-classifier training, or scientific evaluation was performed.

## Persistent copy

Source:

    /root/advio_repro/data/

Persistent destination:

    /root/autodl-tmp/datasets/ADVIO/

The destination did not exist before this operation. It was created on
`/root/autodl-tmp`, which is the server's persistent XFS volume. The copy used
`rsync -a` with no deletion option. Its transfer summary was:

| Item | Result |
|---|---:|
| Regular files transferred | 13,142 |
| Directories in final tree, including root | 116 |
| Symbolic links | 0 |
| Logical bytes transferred | 3,957,031,020 |
| Human-readable disk usage | approximately 3.8 GiB |
| Deleted source or destination entries | 0 |

The source directory still exists at its original path and reports the same
approximately 3.8 GiB disk usage. It was not deleted, renamed, or altered.

After the copy, the persistent volume reports 45 GiB available of 50 GiB.

## Integrity verification

The tracked command `scripts/verify_dataset_copy.py` reads the source and
destination independently. It computes SHA-256 for every regular file, compares
relative paths, file types and logical sizes, compares directory sets including
empty directories, and refuses unsupported entry types. It does not follow
symbolic links or modify either tree.

Verification result:

| Check | Source | Persistent destination | Match |
|---|---:|---:|---|
| Regular file count | 13,142 | 13,142 | yes |
| Directory count, including root | 116 | 116 | yes |
| Symbolic link count | 0 | 0 | yes |
| Total regular-file bytes | 3,957,031,020 | 3,957,031,020 | yes |
| Per-path SHA-256 entries | 13,142 | 13,142 | yes |

The JSON verifier result is `exact_match=true` with an empty mismatch list.
Each TSV has one header plus 13,142 entries. The source and destination
manifests are byte-for-byte identical. Their shared manifest SHA-256 is:

    73a5ea7b476b5cf476474919d88bde56d2dccaf78e1a104730b79aa55755bc07

Ignored verification artifacts:

- outputs/audits/phase1_5/advio_source_sha256.tsv
- outputs/audits/phase1_5/advio_destination_sha256.tsv
- outputs/audits/phase1_5/advio_copy_verification.json
- outputs/reports/phase1_5_copy_verification.stdout.log
- outputs/reports/phase1_5_copy_verification.stderr.log

## Path configuration

The ignored machine-local file `configs/paths.yaml` now contains:

    advio_root: /root/autodl-tmp/datasets/ADVIO

`git check-ignore` confirms that this machine-specific file remains excluded
by `.gitignore`.

The tracked public `configs/paths.example.yaml` remains path-neutral:

    advio_root: /path/to/read_only_datasets/ADVIO

No real server ADVIO path was added to the public example configuration. Raw
roots remain read-only inputs and all audit outputs remain outside the dataset
tree.

## ADVIO-23 policy

ADVIO-23 is not globally excluded. The approved policy is now frozen in
`configs/data.yaml`, included in the sequence audit CSV, and emitted in every
per-sequence metadata JSON:

- `global_sequence_exclusion=false`;
- pressure and IMU remain valid;
- the currently audited reference height remains valid;
- `arkit_tracking_valid=false` for ADVIO-23;
- `regular_vio_fusion_main_eval_eligible=false`;
- `tracking_failure_stress_test_candidate=true`;
- `height_model_training_eligible=true`.

The recorded height-training rule is to exclude ADVIO-23 only if a later audit
confirms that its reference trajectory is abnormal. The ARKit failure alone
does not remove valid pressure, IMU, or reference information.

A full 23-sequence audit was rerun from the persistent root. Assertions against
`outputs/audits/advio_metadata/advio-23.json` and the sequence audit CSV
confirmed all flags above. Ordinary sequences retain
`arkit_tracking_valid=true`.

## Formal coordinate metadata

The project canonical frame remains right-handed with positive Z upward.
ADVIO reference translation and ARKit translation retain their documented raw
right-handed, positive-Y-up axes. For column vectors, the formal conversion is:

    p_canonical = R_source_to_canonical @ p_raw

    R_source_to_canonical =
        [1  0  0]
        [0  0 -1]
        [0  1  0]

This gives `x_c=x_raw`, `y_c=-z_raw`, and `z_c=y_raw`. The matrix is
orthonormal, has determinant +1, and preserves handedness. It changes axes only
and does not align independent origin or yaw.

Reference and ARKit quaternion fields retain their source scalar-first order:

    w, x, y, z

Phase 1/1.5 preserves the raw quaternion fields and does not permute, sign-flip,
or convert them. Active/passive pose semantics must be established from an
authoritative source before a future orientation conversion is implemented;
this does not affect the verified translation-axis conversion or height
projection.

The matrix, raw and canonical axis definitions, determinant, matrix convention,
axis exchange, sign flip, quaternion order, quaternion retention rule, evidence,
and unresolved scope are recorded in:

- docs/COORDINATE_FRAMES.md;
- docs/ADVIO_FORMAT_OBSERVED.md;
- outputs/audits/advio_metadata/advio-01.json through advio-23.json.

Automated assertions passed for both reference and ARKit metadata fields.

## Annotation status

The existing 121 intervals remain `candidate_qa_annotations`. Formal metadata
and tracked configuration now explicitly record:

- `formal_ground_truth=false`;
- mode-classifier training is not allowed;
- mode-classification accuracy reporting is not allowed.

The intervals may continue to support QA and later boundary refinement. They
were not used for classifier training or treated as exhaustive negatives, and
no classification accuracy was produced in Phase 1.5.

## Barometer time semantics

The observed ADVIO barometer sampling rate is approximately **0.893 Hz**.
Therefore, an event-count horizon is not numerically equivalent to the same
number of elapsed seconds. Irregular per-event timing must not be replaced by a
fixed event duration.

The tracked config, documentation, and per-sequence metadata now state that
Phase 5 must preserve and use the real per-event `delta_t`.

## Generated metadata and records

The full persistent-root audit regenerated:

- outputs/audits/advio_sequence_report.csv;
- outputs/audits/advio_stream_report.csv;
- outputs/audits/advio_annotation_report.csv;
- outputs/audits/advio_audit_manifest.json;
- outputs/audits/advio_paths_config_snapshot.yaml;
- outputs/audits/advio_metadata/ with 23 JSON files;
- outputs/audits/advio_plots/ with 23 PNG files.

The audit manifest records:

- persistent ADVIO root: /root/autodl-tmp/datasets/ADVIO;
- sequences audited: 23 of 23;
- candidate/QA annotation rows: 121;
- source commit:
  8426cd20e88e7558d0ff437790fb1616c7a89b7e;
- Git dirty state: false.

## Verification and seed accounting

Implementation tests:

    python -m pytest -q
    27 passed

The three new manifest tests cover identical content, changed file content, and
empty-directory mismatches. Python source compilation and `git diff --check`
also pass.

- Copy, hashing, and full audit: deterministic; seed count 0.
- Unit tests and smoke assertions: one development/test seed policy.
- Training, model screening, cross-validation, ablation, and final-table seeds:
  0 runs.

No single-seed development result is presented as a scientific result.

## Stop point

Phase 1.5 is complete. Phase 2 has not started. Work stops here pending explicit
user acceptance of this report and permission to begin Phase 2.

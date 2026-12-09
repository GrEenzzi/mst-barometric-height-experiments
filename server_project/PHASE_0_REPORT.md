# Phase 0 Completion Report

- Status: **complete**
- Generated: 2026-07-28 (Asia/Shanghai)
- Remote host: `autodl-container-48b545b031-f152ae90`
- Repository: `/root/autodl-tmp/baro_height_fusion`
- Branch: `main`
- Verified implementation commit: `a8f9df32b519a5df0d5571690f25920a142999ed`
- Scope boundary: Phase 0 only; Phase 1 has not started

## Outcome

The independent repository, Python 3.11 environment, versioned execution plan,
portable configuration, documentation contracts, utility layer, placeholder
module layout, and Phase 0 tests are complete. No dataset was downloaded or
read, no model or parser was implemented, no split was frozen, and no training
or scientific experiment was run.

## Preflight disposition

The read-only server inspection is recorded separately at
`/root/autodl-tmp/SERVER_PREFLIGHT_REPORT.md`. After that report, the user
confirmed that:

- the current no-GPU allocation is intentional and sufficient for Phase 0;
- the normal compute allocation uses an RTX 3090;
- `/root/autodl-tmp` may be used for the project.

Phase 0 therefore proceeded on CPU. The reported cgroup limits of approximately
0.5 CPU and 2 GiB RAM are unsuitable for later heavy training but did not block
repository setup and unit tests. The RTX 3090 was not visible and was not
independently verified in this allocation.

## Execution-plan integrity

The original plan remained unchanged at:

`/Users/yrw/Downloads/codex_execution_plan_advio_perfloc.md`

Its versioned copy is:

`docs/EXECUTION_PLAN.md`

Both files had this SHA-256 digest at verification time:

`9471e16eea8910e819aa4d72db19dc8e662bc957c77f1b0fd7c6bca7774e836f`

## Deliverables

### Root and build files

- `.gitignore`: excludes local environments, machine paths, raw and derived
  data, checkpoints, metrics, figures, logs, and secrets.
- `Makefile`: environment, install, test, import smoke, and read-only path
  check targets.
- `README.md`: scope, data rules, environment use, layout, and reproducibility
  contract.
- `pyproject.toml`: Python 3.11 package metadata, dependencies, editable build,
  console entry point, and pytest settings.

### Configuration

- `configs/paths.example.yaml`
- `configs/data.yaml`
- `configs/model.yaml`
- `configs/train.yaml`
- `configs/fusion.yaml`
- `configs/experiments/README.md`

The path template contains placeholders only. Raw roots have a read-only policy,
while interim, processed, annotation, and output roots are separate write
targets. The training configuration marks grouped splits as provisional until
the Phase 4 audit and records the 1/3/5-seed policy.

### Protocol documentation

- `docs/EXECUTION_PLAN.md`
- `docs/DATA_SOURCES.md`
- `docs/DATA_SCHEMA.md`
- `docs/COORDINATE_FRAMES.md`
- `docs/EXPERIMENT_PROTOCOL.md`
- `docs/LIMITATIONS.md`
- `splits/README.md`

These documents record upward-positive canonical height, source-specific
coordinate verification and metadata requirements, complete anchor-interval
few-shot semantics, grouped leakage prevention, the provisional split policy,
training-only physical calibration, and restrictions on unreviewed ADVIO event
labels.

### Implemented utilities

- `src/barofusion/utils/config.py`: safe YAML loading, recursive configuration
  merging, and atomic resolved-config snapshots.
- `src/barofusion/utils/reproducibility.py`: Python, NumPy, and PyTorch seeding
  with deterministic metadata.
- `src/barofusion/utils/logging.py`: console and optional UTF-8 file logging.
- `src/barofusion/utils/io.py`: validation and read-only inspection of raw and
  derived configured paths.
- `scripts/check_paths.py`: command-line wrapper for path inspection.

Path inspection does not create configured directories. Placeholder paths are
always reported as not ready, even when the current user could write to an
ancestor.

### Reserved future-phase structure

The following package areas exist as documentation-only placeholders:

- `src/barofusion/datasets/`
- `src/barofusion/preprocessing/`
- `src/barofusion/physics/`
- `src/barofusion/models/`
- `src/barofusion/losses/`
- `src/barofusion/fusion/`
- `src/barofusion/evaluation/`

Future command names are reserved under `scripts/` for audits, preprocessing,
split construction, baselines, training, evaluation, fusion, robustness, and
paper tables. They contain no fake implementation and perform no work in
Phase 0.

### Tests

- `tests/test_imports.py`
- `tests/test_config.py`

The tests cover package/module imports, YAML contracts, deep merging, snapshots,
path validation, non-mutating path inspection, deterministic Python/NumPy
streams, and invalid seed rejection.

### Data and output placeholders

Tracked `.gitkeep` files preserve:

- `data/raw/advio/`, `data/raw/perfloc/`
- `data/interim/`, `data/processed/`, `data/annotations/`
- `outputs/audits/`, `outputs/checkpoints/`, `outputs/metrics/`
- `outputs/figures/`, `outputs/reports/`

Their contents remain ignored by Git.

## Environment

A project-local conda environment was created at `.venv`; the server's base
Python was not modified.

| Component | Installed version |
|---|---:|
| Python | 3.11.15 |
| NumPy | 2.4.6 |
| pandas | 3.0.5 |
| PyArrow | 25.0.0 |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.0 |
| PyTorch | 2.13.0+cpu |
| Matplotlib | 3.11.1 |
| PyYAML | 6.0.3 |
| protobuf | 7.35.1 |
| pytest | 9.1.1 |

CPU-only PyTorch was selected because Phase 0 needs no GPU. `pip check`
reported no broken requirements.

## Commands and verification results

Environment creation and installation:

```bash
/root/miniconda3/bin/conda create \
  -p /root/autodl-tmp/baro_height_fusion/.venv python=3.11 pip -y
.venv/bin/pip install "torch>=2.1" \
  --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e .
```

Acceptance and smoke checks:

```bash
.venv/bin/python -m pytest -q
# 14 passed in 6.67s

.venv/bin/python -c "import barofusion; print(barofusion.__version__)"
# 0.1.0

.venv/bin/pip check
# No broken requirements found.

make smoke
# 0.1.0

make check-paths
# exit 0 with --allow-missing; 6/6 paths identified as placeholders
```

The same path command without `--allow-missing` returned exit code 1, as
designed, because all six example roots are unresolved placeholders. A logging
smoke test successfully wrote an INFO record to a temporary file outside the
repository.

Source syntax was also checked with:

```bash
/root/miniconda3/bin/python -m compileall -q src scripts tests
```

## Seed accounting

- Unit and smoke validation seed count: **1**
- Explicit reproducibility test seed: **17**
- Physics baselines, development experiments, model screening, cross-validation,
  ablations, and final-table runs executed: **0**

There are no single-seed scientific results and no paper table was produced.

## Safety and repository state

- The project is an independent Git repository on branch `main`.
- The local mirror and its `sources/` directory were not modified.
- The original execution-plan file was not modified.
- No real server path is stored in tracked path configuration.
- No raw or processed dataset is tracked.
- The `.venv` directory and editable-install metadata are ignored.
- No global package or system software installation was performed.
- No long-running job was started.

The source commit contains 85 tracked files. This report is committed
separately so that it can cite the exact source tree that passed validation.

## Known limitations

- ADVIO and PerfLoc paths are placeholders, by design.
- Dataset schemas, sampling details, units, time bases, coordinate transforms,
  and source-specific vertical axes remain unverified.
- The no-GPU allocation cannot verify the provider-stated RTX 3090.
- Effective CPU/RAM limits remain too small for later heavy processing.
- `/root/autodl-tmp` has 50 GiB total capacity; storage adequacy must be
  revisited after data audit.
- No scheduler or tmux is present; GNU Screen is the available recoverability
  mechanism for future long tasks unless the allocation environment changes.

## Required inputs before Phase 1

Phase 1 remains blocked by design until the user confirms continuation and
provides:

1. the actual read-only ADVIO root;
2. actual writable interim, processed, annotation, and output roots;
3. confirmation that the selected allocation has sufficient CPU/RAM and storage
   for the ADVIO audit;
4. any official ADVIO coordinate, timing, or field-definition material not
   included with the dataset.

The actual PerfLoc root is not needed until Phase 2, but should be supplied
before Phase 2 begins. A GPU allocation is not required for parsing/audit work;
it must be enabled and verified before training.

## Stop point

Phase 0 is complete. Work stops here pending explicit user approval. No Phase 1
data inspection, parser implementation, preprocessing, split generation, or
experiment has begun.

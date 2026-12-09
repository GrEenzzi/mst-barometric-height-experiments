# Barometric Height Fusion

Research code for asynchronous, physics-guided, uncertainty-aware relative
height estimation from smartphone barometer and IMU measurements, with later
fusion into ADVIO VIO/ARKit height.

The implementation is intentionally staged. Phase 0 establishes only the
repository, configuration contracts, reproducibility helpers, path inspection,
and tests. Dataset parsers, preprocessing, learning models, and experiments are
not implemented yet.

## Research scope

- ADVIO will provide native-rate pressure events, IMU intervals, dense reference
  trajectory supervision, and VIO/ARKit height for fusion evaluation.
- NIST PerfLoc Additional Training Data will provide AS4 stair and AS5 elevator
  runs, paired Android devices, and sparse three-dimensional anchor supervision.
- Pressure will remain on its native event timeline. It will not be interpolated
  into high-rate pseudo-observations.
- The learned measurement model will predict a residual correction to a physical
  barometric height increment and an input-dependent variance.

The versioned research plan is in `docs/EXECUTION_PLAN.md`.

## Non-negotiable data rules

1. Raw datasets are read-only and are never overwritten.
2. Derived data belongs in `data/interim`, `data/processed`, or configured
   external storage.
3. Splits operate on complete sequences, runs, buildings, or devices; overlapping
   windows are never randomly split.
4. Test statistics never influence normalization, calibration, or model choice.
5. Units, time bases, coordinate frames, and protobuf/CSV fields are verified
   from real data before parser implementation.
6. The canonical vertical axis is upward-positive, with every source-specific
   transformation recorded in metadata.
7. Phase boundaries are explicit: tests, a smoke test, and a phase report are
   required before requesting approval for the next phase.

## Data policy

Raw data, processed Parquet files, checkpoints, logs, plots, and experiment
outputs are excluded from Git. Do not place credentials or real machine paths in
tracked configuration. Copy `configs/paths.example.yaml` to the ignored
`configs/paths.yaml` only after dataset locations are supplied.

No dataset is downloaded by Phase 0.

## Server environment

The reference environment is Python 3.11 in a project-local conda environment.
From the repository root:

```bash
/root/miniconda3/bin/conda create -p .venv python=3.11 pip -y
/root/miniconda3/bin/conda run -p .venv python -m pip install -e .
/root/miniconda3/bin/conda run -p .venv python -m pytest -q
/root/miniconda3/bin/conda run -p .venv python -c "import barofusion"
```

The absolute conda path above reflects the audited server. Portable commands are
also available through the Makefile after `conda` is on `PATH`:

```bash
make env
make install
make test
make smoke
```

Phase 0 runs without a GPU. Training phases must be run only after a GPU is
allocated and verified with `nvidia-smi`.

## Configuration

Tracked YAML files contain portable defaults and placeholders. The path template
uses deliberately invalid example paths:

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Edit only the ignored copy. Inspect it without creating directories:

```bash
.venv/bin/python scripts/check_paths.py --config configs/paths.yaml
```

To inspect the placeholder template without treating missing paths as a command
failure:

```bash
.venv/bin/python scripts/check_paths.py \
  --config configs/paths.example.yaml --allow-missing
```

## Repository layout

```text
configs/       tracked configuration defaults and experiment specifications
data/          ignored raw and derived data locations
docs/          research protocol and schema contracts
splits/        frozen grouped split definitions (not created before Phase 4/5)
src/barofusion Python package
scripts/       auditable command-line entry points
tests/         unit and leakage tests
outputs/       ignored audits, checkpoints, metrics, figures, and run reports
```

## Reproducibility contract

Every future run must record:

- the complete resolved configuration;
- Git commit and dirty-tree state;
- random seed and seed count;
- Python and dependency versions;
- dataset/split identifiers;
- stdout and stderr;
- checkpoints needed for recovery.

Seed policy:

- deterministic physical baselines, unit tests, smoke tests, and development:
  one seed;
- preliminary screening and non-core ablations: three seeds;
- final main models, core baselines, key ablations, and paper tables: five seeds
  per outer fold.

## Current status

Phases 0--9A are complete. Phase 9A failed its preregistered sparse-anchor
adaptation gate, so Phase 9B and Phase 9C are cancelled: no target-domain
neural adapter or ADVIO+PerfLoc joint training will be performed. The current
authorized work is Phase 10A, an ADVIO-only one-dimensional height-factor
fusion validation. See `docs/PROJECT_STATUS.md` for the binding stage record.

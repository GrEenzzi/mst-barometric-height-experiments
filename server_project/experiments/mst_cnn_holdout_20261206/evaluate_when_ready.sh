#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
repo="$(cd ../.. && pwd)"
expdir="$PWD"
python="$repo/.venv/bin/python"
ppn="$repo/experiments/mst_resub_20261125/results/unseen"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
while [ "$(find work/runs -mindepth 2 -maxdepth 2 -name complete.json | wc -l)" -lt 15 ]; do
    if ! kill -0 "$(cat queue.pid)" 2>/dev/null; then
        echo "Training queue exited before all folds were complete."
        exit 1
    fi
    sleep 8
done
"$python" holdout_eval.py --repo "$repo" --work "$expdir/work" --ppn-holdout "$ppn" --device cuda
"$python" verify.py --results "$expdir/work/results" --ppn "$ppn" --raw-archive "$repo/experiments/accuracy_upgrade" --receipt "$expdir/work/results/independent_verification.json"

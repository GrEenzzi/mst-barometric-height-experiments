#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=../../.venv/bin/python
while ! grep -q '^Finished all 15 training runs' logs/queue.log; do
  if grep -q 'Traceback' logs/queue.log || ! kill -0 "$(cat queue.pid)" 2>/dev/null; then echo 'Training queue failed or ended before completion' >&2; exit 1; fi
  sleep 10
done
test "$(find work/runs -name complete.json | wc -l)" -eq 15
"$py" -u native_eval.py --repo ../.. --work work --device cuda
"$py" -u native_verify.py --repo ../.. --work work --receipt work/results/independent_verification.json > logs/verify.log
echo 'Independent verification complete'

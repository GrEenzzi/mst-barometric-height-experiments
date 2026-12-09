#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
while ! grep -q 'Finished all 15 training runs' logs/queue.log; do
  if grep -q Traceback logs/queue.log || ! kill -0 "$(cat queue.pid)" 2>/dev/null; then echo 'Training did not finish'; exit 1; fi
  sleep 5
done
py=../../.venv/bin/python
test "$(find work/checkpoints -name gru_complete.json | wc -l)" -eq 15
"$py" verify_training.py --repo ../.. --work work --receipt work/training_verification.json >logs/training_verify.log
"$py" -u temporal_eval.py --repo ../.. --work work --device cuda
"$py" verify_scores.py work/results ../mst_cnn_holdout_20261206/work/results/scored_windows.parquet work/results/independent_scores.json >logs/score_verify.log
"$py" replay_temporal.py --repo ../.. --work work --receipt work/results/independent_gpu_replay.json >logs/replay_verify.log
echo 'Completed evaluation and independent checks'

#!/usr/bin/env bash
set -euo pipefail

project_root="${TIAN2026_UPSTREAM_ROOT:-/root/autodl-tmp/baro_height_fusion}"
experiment_root="$project_root/experiments/tian2026_cnn_bilstm_cross_dataset"
python_bin="$project_root/.venv/bin/python"
export PYTHONPATH="$experiment_root/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p "$experiment_root/training_logs/console"

run_one() {
  local fold="$1"
  local seed="$2"
  local checkpoint="$experiment_root/checkpoints/fold${fold}_seed${seed}.pt"
  local log="$experiment_root/training_logs/console/fold${fold}_seed${seed}.log"
  if [[ -f "$checkpoint" ]]; then
    return 0
  fi
  "$python_bin" "$experiment_root/src/train_baseline.py" \
    --fold "$fold" --seed "$seed" --max-epochs 200 --device cuda >"$log" 2>&1
}
export -f run_one
export project_root experiment_root python_bin

for fold in 0 1 2 3 4; do
  for seed in 260730 20260731 314159; do
    echo "$fold $seed"
  done
done | xargs -n 2 -P 3 bash -c 'run_one "$0" "$1"'

"$python_bin" - <<'PY'
from pathlib import Path
root = Path("/root/autodl-tmp/baro_height_fusion/experiments/tian2026_cnn_bilstm_cross_dataset")
checkpoints = sorted(root.glob("checkpoints/fold*_seed*.pt"))
if len(checkpoints) != 15:
    raise SystemExit(f"expected 15 checkpoints, found {len(checkpoints)}")
(root / "training_logs/all_training_complete.txt").write_text("15 checkpoints complete\n")
PY

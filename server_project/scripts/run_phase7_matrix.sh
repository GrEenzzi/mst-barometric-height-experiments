#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

mode="${1:-strategy}"
seed="${PHASE7_SEED:-260730}"
log_root="outputs/logs/phase7/${mode}"
mkdir -p "$log_root"

run_one() {
  local stage="$1" backbone="$2" variance="$3" strategy="$4" fold="$5" epochs="$6" skip_test="$7"
  local run_dir="outputs/checkpoints/phase7/${stage}/${backbone}/${variance}/${strategy}/${fold}/seed_${seed}"
  local log_file="${log_root}/${stage}__${backbone}__${variance}__${strategy}__${fold}__seed_${seed}.log"
  if [[ -f "${run_dir}/run_summary.json" ]]; then
    printf 'SKIP completed %s\n' "$run_dir" | tee -a "$log_file"
    return
  fi
  local command=(.venv/bin/python scripts/train_advio_uncertainty.py
    --experiment-config configs/experiments/phase7_uncertainty.yaml
    --stage "$stage" --backbone "$backbone" --variance-type "$variance"
    --strategy "$strategy" --fold-id "$fold" --seed "$seed" --epochs "$epochs")
  if [[ "$skip_test" == "true" ]]; then
    command+=(--skip-test)
  fi
  printf 'START %s\n' "${command[*]}" | tee "$log_file"
  "${command[@]}" >>"$log_file" 2>&1
  printf 'DONE %s\n' "$run_dir" | tee -a "$log_file"
}

case "$mode" in
  strategy)
    for backbone in barometer_mlp independent_event full; do
      pids=()
      for strategy in joint_scratch frozen_mean staged_finetune; do
        run_one strategy_screen "$backbone" heteroscedastic "$strategy" advio_outer_0 20 true &
        pids+=("$!")
      done
      for pid in "${pids[@]}"; do wait "$pid"; done
    done
    ;;
  screening)
    strategy="${PHASE7_STRATEGY:-frozen_mean}"
    for fold in advio_outer_0 advio_outer_1 advio_outer_2 advio_outer_3 advio_outer_4; do
      for backbone in barometer_mlp independent_event full; do
        epochs=30
        if [[ "$backbone" == "full" ]]; then epochs=15; fi
        run_one screening "$backbone" heteroscedastic "$strategy" "$fold" "$epochs" false &
      done
      run_one screening full_zero_imu heteroscedastic "$strategy" "$fold" 15 false &
      wait
      for backbone in barometer_mlp independent_event full; do
        run_one screening "$backbone" fixed "$strategy" "$fold" 15 false &
      done
      wait
    done
    ;;
  repeat)
    strategy="${PHASE7_STRATEGY:-frozen_mean}"
    backbone="${PHASE7_BACKBONE:?set PHASE7_BACKBONE for gated repeat}"
    for repeat_seed in 260731 260732; do
      PHASE7_SEED="$repeat_seed" "$0" screening_one "$backbone" "$strategy"
    done
    ;;
  screening_one)
    backbone="${2:?backbone}" strategy="${3:?strategy}"
    for fold in advio_outer_0 advio_outer_1 advio_outer_2 advio_outer_3 advio_outer_4; do
      for variance in fixed heteroscedastic; do
        run_one screening "$backbone" "$variance" "$strategy" "$fold" 30 false
      done
    done
    ;;
  *)
    printf 'unknown mode: %s\n' "$mode" >&2
    exit 2
    ;;
esac

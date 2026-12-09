#!/usr/bin/env python3
"""Run the preregistered five-fold/one-seed validation-only screening."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, utc_now, write_json

MODELS = (
    "wr_mlp_small",
    "wr_tcn_small",
    "wr_gru_small",
    "ppn_affine",
    "ppn_teff",
    "w_e2e",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=260730)
    parser.add_argument("--loss-set", default="L1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-jobs", type=int)
    return parser.parse_args()


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("OMP_NUM_THREADS", None)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return environment


def _run(command: list[str], stdout: Path, stderr: Path) -> int:
    stdout.parent.mkdir(parents=True, exist_ok=True)
    with stdout.open("w") as out, stderr.open("w") as err:
        result = subprocess.run(
            command,
            cwd=EXPERIMENT_ROOT.parents[1],
            env=_environment(),
            stdout=out,
            stderr=err,
            check=False,
        )
    return int(result.returncode)


def main() -> int:
    args = parse_args()
    config = load_config()
    if args.seed not in config["seeds"] or args.loss_set not in config["loss_sets"]:
        raise ValueError("screening seed/loss set is not preregistered")
    python = str(EXPERIMENT_ROOT.parents[1] / ".venv/bin/python")
    log_root = EXPERIMENT_ROOT / "logs/screening"
    result_root = EXPERIMENT_ROOT / "results/dev/evaluations"
    manifest_path = EXPERIMENT_ROOT / "results/dev/screening_manifest.csv"
    previous = pd.read_csv(manifest_path) if args.resume and manifest_path.exists() else pd.DataFrame()
    previous_status = (
        previous.set_index("job_id")["status"].to_dict() if len(previous) else {}
    )
    rows = []
    completed_new = 0
    for model in MODELS:
        for fold in range(5):
            job = f"{model}__fold{fold}__seed{args.seed}__{args.loss_set}"
            metric_path = result_root / f"screening__{model}__fold{fold}__seed{args.seed}__{args.loss_set}.json"
            row = {
                "job_id": job,
                "model": model,
                "family": config["models"][model]["family"],
                "fold": fold,
                "seed": args.seed,
                "loss_set": args.loss_set,
                "epochs": args.epochs,
                "patience": args.patience,
                "status": "pending",
                "started_utc": "",
                "finished_utc": "",
                "train_exit_code": "",
                "evaluation_exit_code": "",
                "outer_test_loaded": False,
                "perfloc_loaded": False,
            }
            if args.resume and previous_status.get(job) == "completed" and metric_path.exists():
                row["status"] = "completed"
                rows.append(row)
                continue
            if args.max_jobs is not None and completed_new >= args.max_jobs:
                rows.append(row)
                continue
            row["started_utc"] = utc_now()
            train_command = [
                python,
                str(SCRIPT_ROOT / "train_window.py"),
                "--stage",
                "screening",
                "--model",
                model,
                "--fold",
                str(fold),
                "--seed",
                str(args.seed),
                "--loss-set",
                args.loss_set,
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.patience),
            ]
            train_code = _run(
                train_command,
                log_root / f"{job}.train.out",
                log_root / f"{job}.train.err",
            )
            row["train_exit_code"] = train_code
            if train_code:
                row["status"] = "failed_training"
                row["finished_utc"] = utc_now()
                rows.append(row)
                pd.DataFrame(rows).to_csv(manifest_path, index=False)
                raise RuntimeError(f"screening training failed: {job}")
            evaluate_command = [
                python,
                str(SCRIPT_ROOT / "evaluate_dev.py"),
                "--stage",
                "screening",
                "--model",
                model,
                "--fold",
                str(fold),
                "--seed",
                str(args.seed),
                "--loss-set",
                args.loss_set,
            ]
            evaluation_code = _run(
                evaluate_command,
                log_root / f"{job}.evaluate.out",
                log_root / f"{job}.evaluate.err",
            )
            row["evaluation_exit_code"] = evaluation_code
            row["finished_utc"] = utc_now()
            row["status"] = "completed" if evaluation_code == 0 else "failed_evaluation"
            rows.append(row)
            pd.DataFrame(rows).to_csv(manifest_path, index=False)
            if evaluation_code:
                raise RuntimeError(f"screening evaluation failed: {job}")
            completed_new += 1
    manifest = pd.DataFrame(rows)
    manifest.to_csv(manifest_path, index=False)
    if not manifest["status"].eq("completed").all():
        return 0
    metrics = []
    for row in manifest.itertuples(index=False):
        path = result_root / f"screening__{row.model}__fold{row.fold}__seed{row.seed}__{row.loss_set}.json"
        metrics.append(json.loads(path.read_text()))
    detail = pd.DataFrame(metrics)
    detail.to_csv(EXPERIMENT_ROOT / "results/dev/screening_validation_detail.csv", index=False)
    ranking = (
        detail.groupby(["model", "family"], as_index=False)
        .agg(
            mean_composite_score=("validation_composite_score", "mean"),
            worst_composite_score=("validation_composite_score", "max"),
            mean_rmse_16s_m=("rmse_16s_m", "mean"),
            mean_physics_rmse_16s_m=("physics_rmse_16s_m", "mean"),
            mean_terminal_m=("terminal_absolute_error_m", "mean"),
            mean_mismatch_m=("mean_absolute_mismatch_penalty_m", "mean"),
            mean_fusion_ate_m=("validation_fusion_ate_m", "mean"),
            eligible_fold_count=("eligible_hard_constraints", "sum"),
            fold_count=("fold", "count"),
        )
        .sort_values(["eligible_fold_count", "mean_composite_score"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranking["screening_rank"] = range(1, len(ranking) + 1)
    ranking["top3_family"] = ranking["screening_rank"].le(3)
    ranking.to_csv(EXPERIMENT_ROOT / "tables/screening_validation_ranking.csv", index=False)
    write_json(
        EXPERIMENT_ROOT / "results/dev/screening_summary.json",
        {
            "complete": True,
            "job_count": len(manifest),
            "seed": args.seed,
            "outer_test_loaded": False,
            "perfloc_loaded": False,
            "top3_models": ranking.head(3)["model"].tolist(),
            "selection_rule": "eligible-fold count descending, then mean composite score ascending",
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

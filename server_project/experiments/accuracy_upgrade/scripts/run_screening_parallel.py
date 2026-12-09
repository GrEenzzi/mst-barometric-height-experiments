#!/usr/bin/env python3
"""Resume screening with independent jobs sharing one under-utilized GPU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, write_json
from run_focused import run_jobs
from run_screening import MODELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=260730)
    parser.add_argument("--loss-set", default="L1")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    jobs = [
        {
            "model": model,
            "family": config["models"][model]["family"],
            "fold": fold,
            "seed": args.seed,
            "loss_set": args.loss_set,
        }
        for model in MODELS
        for fold in range(5)
    ]
    complete = run_jobs(
        jobs,
        stage="screening",
        epochs=args.epochs,
        patience=args.patience,
        resume=args.resume,
        max_jobs=None,
        workers=args.workers,
    )
    if not complete:
        return 0
    result_root = EXPERIMENT_ROOT / "results/dev/evaluations"
    metrics = []
    for job in jobs:
        path = result_root / (
            f"screening__{job['model']}__fold{job['fold']}__seed{job['seed']}"
            f"__{job['loss_set']}.json"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        metrics.append(json.loads(path.read_text()))
    detail = pd.DataFrame(metrics)
    detail.to_csv(
        EXPERIMENT_ROOT / "results/dev/screening_validation_detail.csv",
        index=False,
    )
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
        .sort_values(
            ["eligible_fold_count", "mean_composite_score"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )
    ranking["screening_rank"] = range(1, len(ranking) + 1)
    ranking["top3_family"] = ranking["screening_rank"].le(3)
    ranking.to_csv(
        EXPERIMENT_ROOT / "tables/screening_validation_ranking.csv", index=False
    )
    write_json(
        EXPERIMENT_ROOT / "results/dev/screening_summary.json",
        {
            "complete": True,
            "job_count": len(jobs),
            "seed": args.seed,
            "outer_test_loaded": False,
            "perfloc_loaded": False,
            "top3_models": ranking.head(3)["model"].tolist(),
            "selection_rule": (
                "eligible-fold count descending, then mean composite score ascending"
            ),
            "parallel_workers": args.workers,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

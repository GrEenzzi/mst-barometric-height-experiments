#!/usr/bin/env python3
"""Successive-halving focused search and three-seed completion."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, utc_now, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", choices=("r1", "r2", "full", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--r1-epochs", type=int, default=12)
    parser.add_argument("--r2-epochs", type=int, default=30)
    parser.add_argument("--full-epochs", type=int, default=90)
    return parser.parse_args()


def environment() -> dict[str, str]:
    result = os.environ.copy()
    result.pop("OMP_NUM_THREADS", None)
    result["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return result


def command_run(command: list[str], stdout: Path, stderr: Path) -> int:
    stdout.parent.mkdir(parents=True, exist_ok=True)
    with stdout.open("w") as out, stderr.open("w") as err:
        return int(
            subprocess.run(
                command,
                cwd=EXPERIMENT_ROOT.parents[1],
                env=environment(),
                stdout=out,
                stderr=err,
                check=False,
            ).returncode
        )


def run_jobs(
    jobs: list[dict[str, Any]],
    *,
    stage: str,
    epochs: int,
    patience: int,
    resume: bool,
    max_jobs: int | None,
    workers: int,
) -> bool:
    manifest_path = EXPERIMENT_ROOT / f"results/dev/{stage}_manifest.csv"
    previous = pd.read_csv(manifest_path) if resume and manifest_path.exists() else pd.DataFrame()
    completed = set(
        previous.loc[previous["status"].eq("completed"), "job_id"].astype(str)
    ) if len(previous) else set()
    python = str(EXPERIMENT_ROOT.parents[1] / ".venv/bin/python")
    result_root = EXPERIMENT_ROOT / "results/dev/evaluations"
    rows_by_job: dict[str, dict[str, Any]] = {}
    pending: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    all_complete = True
    for spec in jobs:
        job = f"{spec['model']}__fold{spec['fold']}__seed{spec['seed']}__{spec['loss_set']}"
        metric = result_root / f"{stage}__{spec['model']}__fold{spec['fold']}__seed{spec['seed']}__{spec['loss_set']}.json"
        row = {
            "job_id": job,
            **spec,
            "stage": stage,
            "epochs": epochs,
            "patience": patience,
            "status": "pending",
            "started_utc": "",
            "finished_utc": "",
            "train_exit_code": "",
            "evaluation_exit_code": "",
            "outer_test_loaded": False,
            "perfloc_loaded": False,
        }
        if resume and job in completed and metric.exists():
            row["status"] = "completed"
            rows_by_job[job] = row
            continue
        if max_jobs is not None and len(pending) >= max_jobs:
            all_complete = False
            rows_by_job[job] = row
            continue
        rows_by_job[job] = row
        pending.append((job, spec, row))

    def execute(item: tuple[str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        job, spec, row = item
        row = dict(row)
        row["started_utc"] = utc_now()
        base = [
            "--stage", stage,
            "--model", spec["model"],
            "--fold", str(spec["fold"]),
            "--seed", str(spec["seed"]),
            "--loss-set", spec["loss_set"],
        ]
        code = command_run(
            [python, str(SCRIPT_ROOT / "train_window.py"), *base, "--epochs", str(epochs), "--patience", str(patience)],
            EXPERIMENT_ROOT / f"logs/{stage}/{job}.train.out",
            EXPERIMENT_ROOT / f"logs/{stage}/{job}.train.err",
        )
        row["train_exit_code"] = code
        if code:
            row["status"] = "failed_training"
            row["finished_utc"] = utc_now()
            return row
        code = command_run(
            [python, str(SCRIPT_ROOT / "evaluate_dev.py"), *base],
            EXPERIMENT_ROOT / f"logs/{stage}/{job}.evaluate.out",
            EXPERIMENT_ROOT / f"logs/{stage}/{job}.evaluate.err",
        )
        row["evaluation_exit_code"] = code
        row["status"] = "completed" if code == 0 else "failed_evaluation"
        row["finished_utc"] = utc_now()
        return row

    if workers < 1:
        raise ValueError("workers must be positive")
    with ThreadPoolExecutor(max_workers=int(workers)) as executor:
        futures = {executor.submit(execute, item): item[0] for item in pending}
        for future in as_completed(futures):
            job = futures[future]
            rows_by_job[job] = future.result()
            ordered = [rows_by_job[
                f"{spec['model']}__fold{spec['fold']}__seed{spec['seed']}__{spec['loss_set']}"
            ] for spec in jobs]
            pd.DataFrame(ordered).to_csv(manifest_path, index=False)
    rows = [
        rows_by_job[
            f"{spec['model']}__fold{spec['fold']}__seed{spec['seed']}__{spec['loss_set']}"
        ]
        for spec in jobs
    ]
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    failures = [row for row in rows if str(row["status"]).startswith("failed")]
    if failures:
        raise RuntimeError(
            f"focused stage {stage} failed: "
            + ", ".join(str(row["job_id"]) for row in failures)
        )
    return all_complete and all(row["status"] == "completed" for row in rows)


def metrics_for(stage: str, jobs: list[dict[str, Any]]) -> pd.DataFrame:
    root = EXPERIMENT_ROOT / "results/dev/evaluations"
    rows = []
    for job in jobs:
        path = root / f"{stage}__{job['model']}__fold{job['fold']}__seed{job['seed']}__{job['loss_set']}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(json.loads(path.read_text()))
    return pd.DataFrame(rows)


def top_models() -> list[str]:
    summary = EXPERIMENT_ROOT / "results/dev/screening_summary.json"
    if not summary.is_file():
        raise FileNotFoundError("screening must complete before focused search")
    payload = json.loads(summary.read_text())
    if not payload.get("complete") or len(payload["top3_models"]) != 3:
        raise RuntimeError("screening top-three selection is incomplete")
    return list(map(str, payload["top3_models"]))


def main() -> int:
    args = parse_args()
    config = load_config()
    models = top_models()
    seed0 = int(config["seeds"][0])
    loss_sets = [name for name in config["loss_sets"] if str(name).startswith("L")]
    r1_jobs = [
        {"model": model, "fold": 0, "seed": seed0, "loss_set": loss}
        for model in models
        for loss in loss_sets
    ]
    if args.round in {"r1", "all"}:
        complete = run_jobs(
            r1_jobs,
            stage="focused_r1",
            epochs=args.r1_epochs,
            patience=5,
            resume=args.resume,
            max_jobs=args.max_jobs,
            workers=args.workers,
        )
        if not complete:
            return 0
    r1 = metrics_for("focused_r1", r1_jobs)
    r1["constraint_rank"] = (~r1["eligible_hard_constraints"]).astype(int)
    selected_r1 = (
        r1.sort_values(["model", "constraint_rank", "validation_composite_score"])
        .groupby("model")
        .head(3)[["model", "loss_set"]]
    )
    selected_r1.to_csv(EXPERIMENT_ROOT / "tables/focused_round1_top3_loss_sets.csv", index=False)
    r2_jobs = [
        {"model": row.model, "fold": fold, "seed": seed0, "loss_set": row.loss_set}
        for row in selected_r1.itertuples(index=False)
        for fold in range(5)
    ]
    if args.round in {"r2", "all"}:
        complete = run_jobs(
            r2_jobs,
            stage="focused_r2",
            epochs=args.r2_epochs,
            patience=8,
            resume=args.resume,
            max_jobs=args.max_jobs,
            workers=args.workers,
        )
        if not complete:
            return 0
    r2 = metrics_for("focused_r2", r2_jobs)
    r2_summary = (
        r2.groupby(["model", "loss_set"], as_index=False)
        .agg(
            mean_composite_score=("validation_composite_score", "mean"),
            eligible_fold_count=("eligible_hard_constraints", "sum"),
        )
        .sort_values(["model", "eligible_fold_count", "mean_composite_score"], ascending=[True, False, True])
    )
    selected_loss = r2_summary.groupby("model").head(1)[["model", "loss_set"]]
    r2_summary.to_csv(EXPERIMENT_ROOT / "tables/focused_round2_loss_ranking.csv", index=False)
    selected_loss.to_csv(EXPERIMENT_ROOT / "tables/focused_selected_loss_sets.csv", index=False)
    full_jobs = [
        {"model": row.model, "fold": fold, "seed": int(seed), "loss_set": row.loss_set}
        for row in selected_loss.itertuples(index=False)
        for fold in range(5)
        for seed in config["seeds"]
    ]
    if args.round in {"full", "all"}:
        complete = run_jobs(
            full_jobs,
            stage="focused_full",
            epochs=args.full_epochs,
            patience=15,
            resume=args.resume,
            max_jobs=args.max_jobs,
            workers=args.workers,
        )
        if not complete:
            return 0
    full = metrics_for("focused_full", full_jobs)
    full.to_csv(EXPERIMENT_ROOT / "results/dev/focused_full_validation_detail.csv", index=False)
    ranking = (
        full.groupby(["model", "family", "loss_set"], as_index=False)
        .agg(
            mean_composite_score=("validation_composite_score", "mean"),
            worst_seed_fold_score=("validation_composite_score", "max"),
            mean_rmse_16s_m=("rmse_16s_m", "mean"),
            mean_terminal_m=("terminal_absolute_error_m", "mean"),
            mean_mismatch_m=("mean_absolute_mismatch_penalty_m", "mean"),
            mean_fusion_ate_m=("validation_fusion_ate_m", "mean"),
            eligible_run_count=("eligible_hard_constraints", "sum"),
            run_count=("fold", "count"),
        )
        .sort_values(["eligible_run_count", "mean_composite_score"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranking["focused_rank"] = range(1, len(ranking) + 1)
    ranking.to_csv(EXPERIMENT_ROOT / "tables/focused_validation_ranking.csv", index=False)
    write_json(
        EXPERIMENT_ROOT / "results/dev/focused_summary.json",
        {
            "complete": True,
            "top3_screening_models": models,
            "selected_loss_sets": dict(selected_loss.itertuples(index=False, name=None)),
            "primary_learned_candidate": str(ranking.iloc[0]["model"]),
            "secondary_learned_candidate": str(ranking.iloc[1]["model"]),
            "outer_test_loaded": False,
            "perfloc_loaded": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

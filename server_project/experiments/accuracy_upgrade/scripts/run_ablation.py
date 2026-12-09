#!/usr/bin/env python3
"""Run and aggregate the preregistered mechanism/capacity ablations."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, utc_now


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _environment() -> dict[str, str]:
    result = os.environ.copy()
    result.pop("OMP_NUM_THREADS", None)
    result["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return result


def _run(command: list[str], out: Path, err: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as stdout, err.open("w") as stderr:
        return int(
            subprocess.run(
                command,
                cwd=EXPERIMENT_ROOT.parents[1],
                env=_environment(),
                stdout=stdout,
                stderr=stderr,
                check=False,
            ).returncode
        )


def main() -> int:
    args = parse_args()
    config = load_config()
    focused = json.loads((EXPERIMENT_ROOT / "results/dev/focused_summary.json").read_text())
    safe = json.loads((EXPERIMENT_ROOT / "results/dev/safe_fusion_summary.json").read_text())
    model = str(safe["selected_model"])
    free_head_candidates = [
        str(focused.get("primary_learned_candidate", "")),
        str(focused.get("secondary_learned_candidate", "")),
        *map(str, focused.get("top3_screening_models", [])),
        "wr_tcn_small",
    ]
    linear_head_model = next(
        candidate
        for candidate in free_head_candidates
        if candidate in config["models"]
        and config["models"][candidate]["family"]
        in {"wr_mlp", "wr_tcn", "wr_gru"}
    )
    selected_weights = {
        key: float(value)
        for key, value in config["loss_sets"][str(safe["selected_loss_set"])].items()
    }

    def weights_without(name: str | None = None) -> dict[str, float]:
        result = dict(selected_weights)
        if name is not None:
            result[name] = 0.0
        return result
    seed = int(config["seeds"][0])
    variants = [
        {"name": "no_rate_augmentation", "model": model, "loss": "A_native_only", "weights": weights_without(), "flags": ["--native-only"]},
        {"name": "no_consistency_loss", "model": model, "loss": "A_no_consistency", "weights": weights_without("consistency"), "flags": []},
        {"name": "no_long_horizon_loss", "model": model, "loss": "A_no_long", "weights": weights_without("long"), "flags": []},
        {"name": "no_terminal_loss", "model": model, "loss": "A_no_terminal", "weights": weights_without("terminal"), "flags": []},
        {"name": "no_physics_deviation", "model": model, "loss": "A_no_physics", "weights": weights_without("physics"), "flags": []},
        {"name": "remove_imu", "model": model, "loss": "A_no_imu", "weights": weights_without(), "flags": ["--no-imu"]},
        {"name": "linear_head", "model": linear_head_model, "loss": "A_linear_head", "weights": weights_without(), "flags": ["--force-linear-head"]},
        {"name": "medium_capacity", "model": "wr_tcn_medium", "loss": "A_medium_capacity", "weights": weights_without(), "flags": []},
    ]
    python = str(EXPERIMENT_ROOT.parents[1] / ".venv/bin/python")
    manifest_path = EXPERIMENT_ROOT / "results/dev/ablation_manifest.csv"
    previous = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    completed = (
        set(previous.loc[previous.status.eq("completed"), "job_id"].astype(str))
        if args.resume and len(previous)
        else set()
    )
    manifest_by_job = {}
    tasks = []
    for variant in variants:
        for fold in range(5):
            job = f"{variant['name']}__fold{fold}"
            metric = EXPERIMENT_ROOT / (
                f"results/dev/evaluations/ablation__{variant['model']}__fold{fold}"
                f"__seed{seed}__{variant['loss']}.json"
            )
            row = {
                "job_id": job,
                "ablation": variant["name"],
                "model": variant["model"],
                "fold": fold,
                "seed": seed,
                "loss_set": variant["loss"],
                "status": "pending",
                "started_utc": "",
                "finished_utc": "",
                "outer_test_loaded": False,
                "perfloc_loaded": False,
            }
            if job in completed and metric.is_file():
                row["status"] = "completed"
                manifest_by_job[job] = row
                continue
            manifest_by_job[job] = row
            tasks.append((variant, fold, job, row))

    def execute(task):
        variant, fold, job, row = task
        row = dict(row)
        row["started_utc"] = utc_now()
        common = [
            "--stage", "ablation",
            "--model", variant["model"],
            "--fold", str(fold),
                "--seed", str(seed),
                "--loss-set", variant["loss"],
            ]
        code = _run(
            [
                python,
                str(SCRIPT_ROOT / "train_window.py"),
                *common,
                "--epochs", "20",
                "--patience", "5",
                "--low-memory",
                "--loss-weights-json", json.dumps(variant["weights"], sort_keys=True),
                *variant["flags"],
            ],
            EXPERIMENT_ROOT / f"logs/ablation/{job}.train.out",
            EXPERIMENT_ROOT / f"logs/ablation/{job}.train.err",
        )
        if code:
            row["status"] = "failed_training"
            row["finished_utc"] = utc_now()
            return row
        code = _run(
            [python, str(SCRIPT_ROOT / "evaluate_dev.py"), *common],
            EXPERIMENT_ROOT / f"logs/ablation/{job}.evaluate.out",
            EXPERIMENT_ROOT / f"logs/ablation/{job}.evaluate.err",
        )
        row["finished_utc"] = utc_now()
        row["status"] = "completed" if code == 0 else "failed_evaluation"
        return row

    if args.workers < 1:
        raise ValueError("workers must be positive")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(execute, task): task[2] for task in tasks}
        for future in as_completed(futures):
            manifest_by_job[futures[future]] = future.result()
            pd.DataFrame(manifest_by_job.values()).to_csv(manifest_path, index=False)
    manifest_rows = list(manifest_by_job.values())
    failures = [row for row in manifest_rows if str(row["status"]).startswith("failed")]
    if failures:
        raise RuntimeError(
            "ablation jobs failed: "
            + ", ".join(str(row["job_id"]) for row in failures)
        )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(manifest_path, index=False)
    rows = []
    for variant in variants:
        metrics = []
        for fold in range(5):
            path = EXPERIMENT_ROOT / (
                f"results/dev/evaluations/ablation__{variant['model']}__fold{fold}"
                f"__seed{seed}__{variant['loss']}.json"
            )
            metrics.append(json.loads(path.read_text()))
        frame = pd.DataFrame(metrics)
        rows.append(
            {
                "ablation": variant["name"],
                "source": "new_five_fold_one_seed_validation_run",
                "model": variant["model"],
                "mean_composite_score": float(frame.validation_composite_score.mean()),
                "mean_rmse_16s_m": float(frame.rmse_16s_m.mean()),
                "mean_terminal_m": float(frame.terminal_absolute_error_m.mean()),
                "mean_mismatch_m": float(frame.mean_absolute_mismatch_penalty_m.mean()),
                "mean_fusion_ate_m": float(frame.validation_fusion_ate_m.mean()),
                "eligible_fold_count": int(frame.eligible_hard_constraints.sum()),
                "fold_count": 5,
            }
        )
    # Requested semantic duplicates are explicit rather than silently omitted.
    no_consistency = next(
        row for row in rows if row["ablation"] == "no_consistency_loss"
    )
    if float(selected_weights["consistency"]) != 0.0:
        raise RuntimeError(
            "the selected loss unexpectedly has nonzero consistency weight"
        )
    no_consistency["source"] = (
        "locked_L0_consistency_already_zero_matched_budget_reference"
    )
    matched_budget = dict(no_consistency)
    matched_budget["ablation"] = "full_selected_configuration_matched_budget"
    matched_budget["source"] = (
        "same_execution_as_no_consistency_locked_weight_already_zero"
    )
    rows.append(matched_budget)
    pressure_only = dict(next(row for row in rows if row["ablation"] == "remove_imu"))
    pressure_only["ablation"] = "pressure_only"
    pressure_only["source"] = "same_execution_as_remove_imu_two_available_modalities"
    rows.append(pressure_only)
    native_only = dict(next(row for row in rows if row["ablation"] == "no_rate_augmentation"))
    native_only["ablation"] = "native_only_training"
    native_only["source"] = "same_execution_as_no_rate_augmentation"
    rows.append(native_only)

    focused_detail = pd.read_csv(EXPERIMENT_ROOT / "results/dev/focused_full_validation_detail.csv")
    selected_loss = safe["selected_loss_set"]
    baseline = focused_detail.loc[
        focused_detail.model.eq(model) & focused_detail.loss_set.eq(selected_loss)
    ]
    rows.append(
        {
            "ablation": "full_selected_configuration",
            "source": "focused_full_five_fold_three_seed",
            "model": model,
            "mean_composite_score": float(baseline.validation_composite_score.mean()),
            "mean_rmse_16s_m": float(baseline.rmse_16s_m.mean()),
            "mean_terminal_m": float(baseline.terminal_absolute_error_m.mean()),
            "mean_mismatch_m": float(baseline.mean_absolute_mismatch_penalty_m.mean()),
            "mean_fusion_ate_m": float(baseline.validation_fusion_ate_m.mean()),
            "eligible_fold_count": int(baseline.eligible_hard_constraints.sum()),
            "fold_count": int(len(baseline)),
        }
    )
    safe_ranking = pd.read_csv(EXPERIMENT_ROOT / "tables/safe_fusion_validation_ranking.csv")
    for method in ("learned", "global_blend", "safe_gate", "shrinkage"):
        selected = safe_ranking.loc[
            safe_ranking.model.eq(model) & safe_ranking.method.eq(method)
        ]
        if len(selected):
            item = selected.iloc[0]
            rows.append(
                {
                    "ablation": f"safe_fusion_{method}",
                    "source": "validation_calibrated_safe_fusion",
                    "model": model,
                    "mean_composite_score": float(item.mean_composite_score),
                    "mean_rmse_16s_m": float(item.mean_rmse_16s_m),
                    "mean_terminal_m": float(item.mean_terminal_m),
                    "mean_mismatch_m": float(item.mean_mismatch_m),
                    "mean_fusion_ate_m": float(item.mean_fusion_ate_m),
                    "eligible_fold_count": int(item.eligible_fold_count),
                    "fold_count": 5,
                }
            )
    postprocessor_path = EXPERIMENT_ROOT / "tables/postprocessor_full_comparison.csv"
    if not postprocessor_path.is_file():
        raise FileNotFoundError(
            "physics-anchor postprocessor comparison is required for the final ablation"
        )
    postprocessors = pd.read_csv(postprocessor_path)
    postprocessors = postprocessors.loc[postprocessors.model.eq(model)]
    for item in postprocessors.itertuples(index=False):
        rows.append(
            {
                "ablation": f"postprocessor_{item.method}",
                "source": str(item.source),
                "model": model,
                "mean_composite_score": float(item.mean_composite_score),
                "mean_rmse_16s_m": float(item.mean_rmse_16s_m),
                "mean_terminal_m": float(item.mean_terminal_m),
                "mean_mismatch_m": float(item.mean_mismatch_m),
                "mean_fusion_ate_m": float(item.mean_fusion_ate_m),
                "eligible_fold_count": int(item.eligible_fold_count),
                "fold_count": 5,
            }
        )
    screening = pd.read_csv(
        EXPERIMENT_ROOT / "results/dev/screening_validation_detail.csv"
    )
    screening_references = {
        "window_end_to_end_screening_reference": ["w_e2e"],
        "physics_parameter_learning_screening_reference": [
            "ppn_affine",
            "ppn_teff",
        ],
        "free_window_residual_screening_reference": [
            "wr_mlp_small",
            "wr_tcn_small",
            "wr_gru_small",
        ],
        "small_capacity_screening_reference": ["wr_tcn_small"],
    }
    for name, candidates in screening_references.items():
        available = screening.loc[screening["model"].isin(candidates)].copy()
        if available.empty:
            raise RuntimeError(f"missing screening ablation reference: {name}")
        ranking = (
            available.groupby("model", as_index=False)
            .agg(
                mean_composite_score=("validation_composite_score", "mean"),
                mean_rmse_16s_m=("rmse_16s_m", "mean"),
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
        )
        item = ranking.iloc[0]
        rows.append(
            {
                "ablation": name,
                "source": "reduced_budget_five_fold_screening_reference",
                "model": str(item.model),
                "mean_composite_score": float(item.mean_composite_score),
                "mean_rmse_16s_m": float(item.mean_rmse_16s_m),
                "mean_terminal_m": float(item.mean_terminal_m),
                "mean_mismatch_m": float(item.mean_mismatch_m),
                "mean_fusion_ate_m": float(item.mean_fusion_ate_m),
                "eligible_fold_count": int(item.eligible_fold_count),
                "fold_count": int(item.fold_count),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(EXPERIMENT_ROOT / "accuracy_upgrade_ablation.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

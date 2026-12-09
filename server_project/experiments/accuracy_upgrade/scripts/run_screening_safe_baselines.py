#!/usr/bin/env python3
"""Phase-2 one-seed GlobalBlend and Shrinkage validation baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, load_folds, write_json
from run_safe_fusion import apply_coefficient, macro_rmse, score_candidate
from run_screening import MODELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=260730)
    parser.add_argument("--loss-set", default="L1")
    return parser.parse_args()


def detail(model: str, fold: int, seed: int, loss: str, suffix: str) -> pd.DataFrame:
    path = EXPERIMENT_ROOT / (
        f"results/dev/evaluations/details/screening__{model}__fold{fold}"
        f"__seed{seed}__{loss}__{suffix}"
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def main() -> int:
    args = parse_args()
    config = load_config()
    folds = load_folds(config)
    coefficients = list(map(float, config["safe_fusion"]["coefficients"]))
    rows = []
    for model in MODELS:
        for fold_index, fold in enumerate(folds):
            duration = detail(
                model,
                fold_index,
                args.seed,
                args.loss_set,
                "duration_predictions.parquet",
            )
            h1 = detail(
                model,
                fold_index,
                args.seed,
                args.loss_set,
                "h1_predictions.parquet",
            )
            candidates = []
            for coefficient in coefficients:
                metrics = score_candidate(
                    apply_coefficient(duration, coefficient),
                    apply_coefficient(h1, coefficient),
                    fold=fold,
                    config=config,
                )
                candidates.append((coefficient, metrics))
            eligible = [item for item in candidates if item[1]["eligible"]]
            global_blend = min(
                eligible or candidates,
                key=lambda item: item[1]["composite_score"],
            )
            shrinkage = min(
                candidates,
                key=lambda item: macro_rmse(
                    apply_coefficient(
                        duration.loc[
                            duration["sampling_view"].eq("native")
                            & duration["requested_duration_s"].eq(16.0)
                        ],
                        item[0],
                    ),
                    "prediction_m",
                ),
            )
            for method, selected in (
                ("global_blend", global_blend),
                ("shrinkage", shrinkage),
            ):
                rows.append(
                    {
                        "model": model,
                        "family": config["models"][model]["family"],
                        "fold": fold["fold_id"],
                        "seed": args.seed,
                        "method": method,
                        "coefficient": selected[0],
                        **selected[1],
                        "outer_test_loaded": False,
                        "perfloc_loaded": False,
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(
        EXPERIMENT_ROOT / "results/dev/screening_safe_baselines.csv", index=False
    )
    safe_ranking = result.groupby(["model", "family", "method"], as_index=False).agg(
        mean_composite_score=("composite_score", "mean"),
        eligible_fold_count=("eligible", "sum"),
        mean_coefficient=("coefficient", "mean"),
        mean_rmse_16s_m=("rmse_16s_m", "mean"),
        mean_terminal_m=("terminal_m", "mean"),
        mean_mismatch_m=("mismatch_m", "mean"),
        mean_fusion_ate_m=("fusion_ate_m", "mean"),
    )
    safe_ranking.to_csv(
        EXPERIMENT_ROOT / "tables/screening_safe_baseline_ranking.csv",
        index=False,
    )
    raw = pd.read_csv(EXPERIMENT_ROOT / "tables/screening_validation_ranking.csv")
    raw = raw[
        [
            "model",
            "family",
            "mean_composite_score",
            "eligible_fold_count",
            "mean_rmse_16s_m",
            "mean_terminal_m",
            "mean_mismatch_m",
            "mean_fusion_ate_m",
        ]
    ].copy()
    raw["method"] = "learned"
    combined = pd.concat([raw, safe_ranking], ignore_index=True, sort=False)
    best_family = (
        combined.sort_values(
            ["model", "eligible_fold_count", "mean_composite_score"],
            ascending=[True, False, True],
        )
        .groupby("model", as_index=False)
        .head(1)
    )
    raw_score = raw.set_index("model")["mean_composite_score"].to_dict()
    best_family["raw_learned_mean_composite_score"] = best_family["model"].map(
        raw_score
    )
    best_family = best_family.sort_values(
        [
            "eligible_fold_count",
            "mean_composite_score",
            "raw_learned_mean_composite_score",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    best_family["screening_family_rank"] = range(1, len(best_family) + 1)
    best_family.to_csv(
        EXPERIMENT_ROOT / "tables/screening_family_ranking_with_safe.csv",
        index=False,
    )
    write_json(
        EXPERIMENT_ROOT / "results/dev/screening_summary.json",
        {
            "complete": True,
            "job_count": 30,
            "seed": args.seed,
            "outer_test_loaded": False,
            "perfloc_loaded": False,
            "top3_models": best_family.head(3)["model"].tolist(),
            "selection_rule": (
                "best of learned/GlobalBlend/Shrinkage within family; "
                "eligible-fold count descending then composite ascending"
            ),
            "phase2_safe_baselines_complete": True,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

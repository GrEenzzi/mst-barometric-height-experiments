#!/usr/bin/env python3
"""Write the immutable confirmatory configuration exactly once.

This version extends the original lock to validation-selected physics-anchor
post-processing.  Selection remains validation-only: the anchor winner is
compared with the existing safe-fusion winner by the frozen rule
(eligible-fold count descending, then mean validation composite score).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import (
    EXPERIMENT_ROOT,
    atomic_lock_file,
    git_commit,
    load_config,
    load_folds,
    sha256_file,
    utc_now,
)

ANCHOR_METHODS = {
    "bounded_cumulative_anchor",
    "leaky_cumulative_anchor",
    "full_physics_anchor",
}


def _winner_key(eligible_fold_count: int, mean_score: float) -> tuple[int, float]:
    return (-int(eligible_fold_count), float(mean_score))


def main() -> int:
    base = load_config()
    summary_path = EXPERIMENT_ROOT / "results/dev/safe_fusion_summary.json"
    calibration_path = EXPERIMENT_ROOT / "results/dev/safe_fusion_calibration.csv"
    focused_path = EXPERIMENT_ROOT / "results/dev/focused_summary.json"
    safe_ranking_path = EXPERIMENT_ROOT / "tables/safe_fusion_validation_ranking.csv"
    required = [summary_path, calibration_path, focused_path, safe_ranking_path]
    if not all(path.is_file() for path in required):
        raise FileNotFoundError("focused search and safe fusion must complete before freeze")

    safe_summary = json.loads(summary_path.read_text())
    focused = json.loads(focused_path.read_text())
    safe_calibration = pd.read_csv(calibration_path)
    safe_ranking = pd.read_csv(safe_ranking_path)
    folds = load_folds(base)

    safe_model = str(safe_summary["selected_model"])
    safe_method = str(safe_summary["selected_method"])
    safe_loss = str(safe_summary["selected_loss_set"])
    safe_rank_row = safe_ranking.loc[
        safe_ranking["model"].eq(safe_model) & safe_ranking["method"].eq(safe_method)
    ]
    if len(safe_rank_row) != 1:
        raise RuntimeError("safe-fusion validation winner is ambiguous")
    safe_rank_row = safe_rank_row.iloc[0]

    selection_source = "safe_fusion"
    model, method, loss = safe_model, safe_method, safe_loss
    validation_score = float(safe_rank_row["mean_composite_score"])
    eligible_fold_count = int(safe_rank_row["eligible_fold_count"])
    selected = safe_calibration.loc[
        safe_calibration["model"].eq(model) & safe_calibration["method"].eq(method)
    ].copy()
    anchor_audit = None

    anchor_summary_path = EXPERIMENT_ROOT / "results/dev/physics_anchor/full_summary.json"
    anchor_foldwise_path = EXPERIMENT_ROOT / "results/dev/physics_anchor/full_foldwise_selected.csv"
    anchor_ranking_path = EXPERIMENT_ROOT / "tables/physics_anchor_full_validation_ranking.csv"
    anchor_config_path = EXPERIMENT_ROOT / "configs/physics_anchor.yaml"
    if anchor_summary_path.is_file() and anchor_foldwise_path.is_file() and anchor_ranking_path.is_file():
        anchor_summary = json.loads(anchor_summary_path.read_text())
        if not bool(anchor_summary.get("complete", False)):
            raise RuntimeError("physics-anchor full search is incomplete")
        if bool(anchor_summary.get("outer_test_loaded", False)) or bool(anchor_summary.get("perfloc_loaded", False)):
            raise RuntimeError("physics-anchor development artifacts are contaminated")
        anchor_model = str(anchor_summary["model"])
        anchor_loss = str(anchor_summary["loss_set"])
        anchor_method = str(anchor_summary["foldwise_best_method"])
        anchor_ranking = pd.read_csv(anchor_ranking_path)
        anchor_rank_row = anchor_ranking.loc[
            anchor_ranking["model"].eq(anchor_model)
            & anchor_ranking["loss_set"].eq(anchor_loss)
            & anchor_ranking["method"].eq(anchor_method)
        ]
        if len(anchor_rank_row) != 1:
            raise RuntimeError("physics-anchor validation winner is ambiguous")
        anchor_rank_row = anchor_rank_row.iloc[0]
        anchor_audit = {
            "model": anchor_model,
            "loss_set": anchor_loss,
            "method": anchor_method,
            "eligible_fold_count": int(anchor_rank_row["eligible_fold_count"]),
            "mean_composite_score": float(anchor_rank_row["mean_composite_score"]),
        }
        if _winner_key(
            int(anchor_rank_row["eligible_fold_count"]),
            float(anchor_rank_row["mean_composite_score"]),
        ) < _winner_key(eligible_fold_count, validation_score):
            selection_source = "physics_anchor_full"
            model, method, loss = anchor_model, anchor_method, anchor_loss
            validation_score = float(anchor_rank_row["mean_composite_score"])
            eligible_fold_count = int(anchor_rank_row["eligible_fold_count"])
            anchor_foldwise = pd.read_csv(anchor_foldwise_path)
            selected = anchor_foldwise.loc[
                anchor_foldwise["model"].eq(model)
                & anchor_foldwise["loss_set"].eq(loss)
                & anchor_foldwise["method"].eq(method)
            ].copy()

    if len(selected) != 5 or selected["fold"].nunique() != 5:
        raise RuntimeError("selected validation calibration does not cover five folds")
    if "eligible" in selected.columns and not bool(selected["eligible"].all()):
        raise RuntimeError("selected physics-anchor calibration contains an ineligible fold")

    anchor_cfg = None
    if method in ANCHOR_METHODS:
        if not anchor_config_path.is_file():
            raise FileNotFoundError(anchor_config_path)
        anchor_cfg = yaml.safe_load(anchor_config_path.read_text())

    fold_calibration = {}
    for row in selected.itertuples(index=False):
        fold_id = str(row.fold)
        item = {
            "coefficient": (
                float(row.beta)
                if method in ANCHOR_METHODS
                else (None if pd.isna(row.coefficient) else float(row.coefficient))
            ),
            "gate_penalty": (
                None
                if not hasattr(row, "gate_penalty") or pd.isna(row.gate_penalty)
                else float(row.gate_penalty)
            ),
            "validation_composite_score": float(row.composite_score),
            "fusion_covariance": {
                "protocol": "phase10a_phase12d_validation_static",
                "calibration_sequences": next(
                    list(item["validation_groups"])
                    for item in folds
                    if str(item["fold_id"]) == fold_id
                ),
                "evaluation_sequences_excluded": True,
                "test_reference_used_for_fit": False,
                "vio_variance_m2": float(row.fusion_vio_variance_m2),
                "physics_static_variance_m2": float(row.fusion_physics_static_variance_m2),
                "candidate_static_variance_m2": float(row.fusion_candidate_static_variance_m2),
                "vio_fit_event_count": int(row.fusion_vio_fit_event_count),
                "physics_fit_event_count": int(row.fusion_physics_fit_event_count),
                "candidate_fit_event_count": int(row.fusion_candidate_fit_event_count),
            },
        }
        if method in ANCHOR_METHODS:
            item["physics_anchor"] = {
                "beta": float(row.beta),
                "tau_seconds": float(row.tau_seconds),
                "max_deviation_m": float(row.max_deviation_m),
                "bound_mode": str(row.bound_mode),
                "reset_on_index_gap": bool(anchor_cfg.get("reset_on_index_gap", True)),
                "config_id": str(row.config_id),
                "selection_scope": "inner_validation_foldwise",
            }
        if method == "safe_gate":
            gate_path = EXPERIMENT_ROOT / f"checkpoints/safe_gate/{model}/{row.fold}/gate.pkl"
            gate_config_path = gate_path.with_name("gate_config.json")
            if not gate_path.is_file() or not gate_config_path.is_file():
                raise FileNotFoundError(f"missing SafeGate artifacts for {row.fold}")
            item["gate_sha256"] = sha256_file(gate_path)
            item["gate_config_sha256"] = sha256_file(gate_config_path)
        fold_calibration[fold_id] = item

    script_names = [
        "common.py",
        "build_cache.py",
        "window_data.py",
        "models.py",
        "metrics.py",
        "evaluate_dev.py",
        "fusion_protocol.py",
        "safe_fusion.py",
        "run_final_locked.py",
    ]
    if method in ANCHOR_METHODS:
        script_names.append("physics_anchor.py")
    script_hashes = {name: sha256_file(SCRIPT_ROOT / name) for name in script_names}

    checkpoint_hashes = {}
    for fold in folds:
        fold_id = str(fold["fold_id"])
        checkpoint_hashes[fold_id] = {}
        for seed in map(int, base["seeds"]):
            checkpoint_path = EXPERIMENT_ROOT / (
                f"checkpoints/focused_full/{model}/{fold_id}/seed_{seed}/{loss}/best_checkpoint.pt"
            )
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            checkpoint_hashes[fold_id][str(seed)] = sha256_file(checkpoint_path)

    payload = {
        "schema_version": 2,
        "phase": "accuracy_upgrade_final_locked",
        "locked_utc": utc_now(),
        "git_commit": git_commit(),
        "base_config_sha256": sha256_file(EXPERIMENT_ROOT / "configs/base.yaml"),
        "split_path": base["frozen_split"],
        "split_sha256": base["frozen_split_sha256"],
        "model": model,
        "model_spec": base["models"][model],
        "method": method,
        "loss_set": loss,
        "loss_weights": base["loss_sets"][loss],
        "seeds": list(map(int, base["seeds"])),
        "checkpoint_stage": "focused_full",
        "checkpoint_sha256": checkpoint_hashes,
        "training_epochs": 90,
        "early_stopping_patience": 15,
        "fold_calibration": fold_calibration,
        "selection_source": selection_source,
        "selection_criterion": "eligible fold count descending, then mean frozen validation composite score",
        "selection_score_weights": base["selection"]["weights"],
        "validation_mean_composite_score": validation_score,
        "validation_eligible_fold_count": eligible_fold_count,
        "primary_learned_before_safe_fusion": focused["primary_learned_candidate"],
        "safe_fusion_validation_winner": {
            "model": safe_model,
            "loss_set": safe_loss,
            "method": safe_method,
            "eligible_fold_count": int(safe_rank_row["eligible_fold_count"]),
            "mean_composite_score": float(safe_rank_row["mean_composite_score"]),
        },
        "physics_anchor_validation_winner": anchor_audit,
        "outer_evaluation_count": 1,
        "perfloc_protocol": "zero_shot_no_target_calibration_388_intervals_4_runs",
        "script_sha256": script_hashes,
        "force_overwrite_allowed": False,
    }
    if method in ANCHOR_METHODS:
        payload["physics_anchor_config_sha256"] = sha256_file(anchor_config_path)
        payload["physics_anchor_search_artifacts"] = {
            "summary_sha256": sha256_file(anchor_summary_path),
            "foldwise_selected_sha256": sha256_file(anchor_foldwise_path),
            "ranking_sha256": sha256_file(anchor_ranking_path),
        }

    config_path = EXPERIMENT_ROOT / "frozen_final_config.yaml"
    hash_path = EXPERIMENT_ROOT / "frozen_final_config.sha256"
    content = yaml.safe_dump(payload, sort_keys=False)
    atomic_lock_file(config_path, content)
    digest = sha256_file(config_path)
    atomic_lock_file(hash_path, f"{digest}  frozen_final_config.yaml\n")
    print(f"Locked {model}/{loss}/{method} from {selection_source}")
    print(f"validation score={validation_score:.6f}, eligible_folds={eligible_fold_count}/5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

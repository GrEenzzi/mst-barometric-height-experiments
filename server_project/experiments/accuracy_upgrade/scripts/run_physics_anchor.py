#!/usr/bin/env python3
"""Validation-only search for physics-anchored cumulative residual post-processing.

The script consumes the already-completed focused-full predictions.  It does not
train a network, read outer-test labels, or read PerfLoc labels.

Local 16-s/rate-transfer metrics use scalar blending with beta because those
windows overlap and therefore cannot carry a sequential state.  The cumulative
anchor is applied only where composition is legitimate:

* terminal: the exact contiguous, non-overlapping 16-s chain already used by
  ``fixed_window_terminal_errors``;
* fusion: native H=1 event increments, with state reset at sequence boundaries
  and source-event gaps.

This separation directly tests the hypothesis that PPN-Affine has useful local
corrections but needs a physics anchor to prevent long-term accumulation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, load_folds, machine_paths, write_json
from evaluate_dev import fixed_window_terminal_errors, macro_rmse, validation_fusion
from physics_anchor import (
    PhysicsAnchorConfig,
    anchor_method_name,
    anchored_fixed_window_terminal_errors,
    apply_cumulative_anchor,
)
from run_safe_fusion import apply_coefficient, ensemble_detail


ANCHOR_CONFIG_PATH = EXPERIMENT_ROOT / "configs/physics_anchor.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["bounded", "full"],
        default="bounded",
        help="bounded: tau=inf only; full: beta x tau x Dmax grid",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="override physics_anchor.yaml model (normally ppn_affine)",
    )
    parser.add_argument(
        "--loss-set",
        default=None,
        help="override physics_anchor.yaml loss set (normally L0)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse already written per-fold/config rows when their key matches",
    )
    return parser.parse_args()


def _parse_float(value: Any) -> float:
    if isinstance(value, str) and value.strip().lower() in {"inf", "+inf", ".inf"}:
        return math.inf
    return float(value)


def load_anchor_config() -> dict[str, Any]:
    if not ANCHOR_CONFIG_PATH.is_file():
        raise FileNotFoundError(ANCHOR_CONFIG_PATH)
    payload = yaml.safe_load(ANCHOR_CONFIG_PATH.read_text())
    if int(payload.get("schema_version", -1)) != 1:
        raise RuntimeError("unsupported physics-anchor config schema")
    return payload


def config_grid(anchor_config: dict[str, Any], phase: str) -> list[PhysicsAnchorConfig]:
    section = anchor_config["bounded_search" if phase == "bounded" else "full_search"]
    betas = [_parse_float(x) for x in section["beta"]]
    taus = [_parse_float(x) for x in section["tau_seconds"]]
    limits = [_parse_float(x) for x in section["max_deviation_m"]]
    mode = str(anchor_config.get("bound_mode", "hard"))
    rows = []
    seen = set()
    for beta in betas:
        for tau in taus:
            for limit in limits:
                item = PhysicsAnchorConfig(
                    beta=beta,
                    tau_seconds=tau,
                    max_deviation_m=limit,
                    bound_mode=mode,
                )
                item.validate()
                key = (item.beta, item.tau_seconds, item.max_deviation_m, item.bound_mode)
                if key not in seen:
                    seen.add(key)
                    rows.append(item)
    return rows


def _float_token(value: float) -> str:
    return "inf" if math.isinf(float(value)) else f"{float(value):g}"


def config_id(config: PhysicsAnchorConfig) -> str:
    return (
        f"beta={_float_token(config.beta)}__tau={_float_token(config.tau_seconds)}"
        f"__dmax={_float_token(config.max_deviation_m)}__bound={config.bound_mode}"
    )


def _local_metrics(duration: pd.DataFrame, beta: float) -> dict[str, float]:
    blended = apply_coefficient(duration, beta)
    native = blended.loc[blended["sampling_view"].eq("native")]
    half = blended.loc[blended["sampling_view"].eq("causal_0p5hz")]
    quarter = blended.loc[blended["sampling_view"].eq("causal_0p25hz")]
    primary = native.loc[native["requested_duration_s"].eq(16.0)]
    primary_half = half.loc[half["requested_duration_s"].eq(16.0)]
    primary_quarter = quarter.loc[quarter["requested_duration_s"].eq(16.0)]
    if primary.empty or primary_half.empty or primary_quarter.empty:
        raise RuntimeError("duration views are incomplete")
    rmse16 = macro_rmse(primary, "prediction_m")
    rmse16_half = macro_rmse(primary_half, "prediction_m")
    physics_rmse16 = macro_rmse(primary, "physics_prediction_m")
    rate_stress = macro_rmse(primary_quarter, "prediction_m")
    physics_rate_stress = macro_rmse(primary_quarter, "physics_prediction_m")
    paired = native[["window_id", "prediction_m"]].merge(
        half[["window_id", "prediction_m"]],
        on="window_id",
        suffixes=("_native", "_half"),
        validate="one_to_one",
    )
    consistency = float(
        np.mean(np.abs(paired["prediction_m_native"] - paired["prediction_m_half"]))
    )
    return {
        "rmse_16s_m": rmse16,
        "rmse_16s_half_m": rmse16_half,
        "physics_rmse_16s_m": physics_rmse16,
        "mismatch_m": abs(rmse16_half - rmse16),
        "prediction_consistency_m": consistency,
        "native_to_half_penalty_m": rmse16_half - rmse16,
        "half_to_native_penalty_m": rmse16 - rmse16_half,
        "rate_stress_rmse_m": rate_stress,
        "physics_rate_stress_rmse_m": physics_rate_stress,
    }


def score_anchor_candidate(
    duration: pd.DataFrame,
    h1: pd.DataFrame,
    *,
    anchor: PhysicsAnchorConfig,
    fold: dict[str, Any],
    base_config: dict[str, Any],
    reset_on_index_gap: bool,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    local = _local_metrics(duration, anchor.beta)

    native_duration = duration.loc[duration["sampling_view"].eq("native")].copy()
    terminal, terminal_detail = anchored_fixed_window_terminal_errors(
        native_duration,
        h1,
        config=anchor,
        prediction_col="prediction_m",
    )
    physics_terminal, _ = fixed_window_terminal_errors(
        native_duration.assign(prediction_m=native_duration["physics_prediction_m"]),
        h1,
        column="prediction_m",
    )

    # H=1 detail files are native-only in the existing evaluator, but group by
    # sampling view when present so the helper remains safe if that changes.
    anchored_h1, h1_diagnostics = apply_cumulative_anchor(
        h1,
        anchor,
        reset_on_index_gap=reset_on_index_gap,
    )
    fusion = validation_fusion(
        anchored_h1,
        sequences=list(fold["validation_groups"]),
        processed_root=Path(machine_paths()["processed_root"]),
        config=base_config,
    )
    fusion_macro = fusion.groupby("method")["vertical_ate_m"].mean()
    candidate_fusion = float(fusion_macro["candidate"])
    physics_fusion = float(fusion_macro["physics"])

    weights = base_config["selection"]["weights"]
    score = (
        float(weights["rmse_16s"])
        * local["rmse_16s_m"]
        / max(local["physics_rmse_16s_m"], 1e-12)
        + float(weights["terminal"])
        * terminal
        / max(physics_terminal, 1e-12)
        + float(weights["mismatch"])
        * local["mismatch_m"]
        / float(base_config["selection"]["mismatch_scale_m"])
        + float(weights["rate_stress"])
        * local["rate_stress_rmse_m"]
        / max(local["physics_rate_stress_rmse_m"], 1e-12)
        + float(weights["fusion"])
        * candidate_fusion
        / max(physics_fusion, 1e-12)
    )
    hard = {
        "native_to_half_mismatch": local["native_to_half_penalty_m"]
        <= float(base_config["selection"]["maximum_directional_mismatch_penalty_m"]),
        "half_to_native_mismatch": local["half_to_native_penalty_m"]
        <= float(base_config["selection"]["maximum_directional_mismatch_penalty_m"]),
        "terminal": terminal
        <= float(base_config["selection"]["maximum_terminal_ratio"])
        * physics_terminal,
        "fusion": candidate_fusion
        <= float(base_config["selection"]["maximum_fusion_ratio"])
        * physics_fusion,
    }

    diagnostics = {
        "anchor_h1_mean_abs_state_m": float(
            h1_diagnostics["anchor_mean_abs_state_m"].mean()
        ),
        "anchor_h1_max_abs_state_m": float(
            h1_diagnostics["anchor_max_abs_state_m"].max()
        ),
        "anchor_h1_mean_final_abs_state_m": float(
            h1_diagnostics["anchor_final_abs_state_m"].mean()
        ),
        "anchor_h1_bound_active_rate": float(
            np.average(
                h1_diagnostics["anchor_bound_active_rate"],
                weights=h1_diagnostics["anchor_row_count"],
            )
        ),
        "anchor_h1_reset_count": int(h1_diagnostics["anchor_reset_count"].sum()),
        "anchor_terminal_mean_final_abs_state_m": float(
            terminal_detail["anchor_final_abs_state_m"].mean()
        ),
        "anchor_terminal_max_abs_state_m": float(
            terminal_detail["anchor_max_abs_state_m"].max()
        ),
        "anchor_terminal_bound_active_rate": float(
            terminal_detail["anchor_bound_active_count"].sum()
            / max(terminal_detail["learned_complete_16s_window_count"].sum(), 1)
        ),
    }
    result = {
        "composite_score": float(score),
        **local,
        "terminal_m": float(terminal),
        "physics_terminal_m": float(physics_terminal),
        "fusion_ate_m": candidate_fusion,
        "physics_fusion_ate_m": physics_fusion,
        "fusion_vio_variance_m2": float(fusion["vio_variance_m2"].iloc[0]),
        "fusion_candidate_static_variance_m2": float(
            fusion.loc[fusion["method"].eq("candidate"), "barometer_variance_m2"].iloc[0]
        ),
        "fusion_physics_static_variance_m2": float(
            fusion.loc[fusion["method"].eq("physics"), "barometer_variance_m2"].iloc[0]
        ),
        "fusion_vio_fit_event_count": int(fusion["vio_fit_event_count"].iloc[0]),
        "fusion_physics_fit_event_count": int(fusion["physics_fit_event_count"].iloc[0]),
        "fusion_candidate_fit_event_count": int(fusion["candidate_fit_event_count"].iloc[0]),
        "eligible": bool(all(hard.values())),
        "hard_constraints": hard,
        **diagnostics,
    }
    return result, terminal_detail, h1_diagnostics


def _selection_key(row: pd.Series) -> tuple[float, float, float]:
    # Smaller composite is primary.  For near-ties, prefer a looser bound
    # (less intervention) and then smaller beta (more conservative residual).
    dmax = float(row["max_deviation_m"])
    dmax_key = -1e30 if math.isinf(dmax) else -dmax
    return (float(row["composite_score"]), dmax_key, float(row["beta"]))


def _best_row(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        raise RuntimeError("cannot select from an empty anchor grid")
    eligible = frame.loc[frame["eligible"]]
    pool = eligible if not eligible.empty else frame
    order = sorted(pool.index, key=lambda idx: _selection_key(pool.loc[idx]))
    return pool.loc[order[0]]


def _method_subset(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    return frame.loc[frame["method"].eq(method)].copy()


def _serialize_number(value: float) -> float | str:
    return "inf" if math.isinf(float(value)) else float(value)


def main() -> int:
    args = parse_args()
    base = load_config()
    anchor_cfg = load_anchor_config()
    folds = load_folds(base)
    seeds = list(map(int, base["seeds"]))
    model = str(args.model or anchor_cfg["model"])
    loss = str(args.loss_set or anchor_cfg["loss_set"])
    reset_on_gap = bool(anchor_cfg.get("reset_on_index_gap", True))
    grid = config_grid(anchor_cfg, args.phase)

    output_root = EXPERIMENT_ROOT / "results/dev/physics_anchor"
    output_root.mkdir(parents=True, exist_ok=True)
    grid_path = output_root / f"{args.phase}_grid.csv"

    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and grid_path.is_file():
        previous = pd.read_csv(grid_path)
        for row in previous.to_dict(orient="records"):
            completed[(str(row["fold"]), str(row["config_id"]))] = row

    rows: list[dict[str, Any]] = list(completed.values())
    detail_root = output_root / "details"
    detail_root.mkdir(parents=True, exist_ok=True)

    for fold_index, fold in enumerate(folds):
        fold_id = str(fold["fold_id"])
        duration = ensemble_detail(
            model, fold_index, seeds, loss, "duration_predictions.parquet"
        )
        h1 = ensemble_detail(model, fold_index, seeds, loss, "h1_predictions.parquet")
        for anchor in grid:
            cid = config_id(anchor)
            if (fold_id, cid) in completed:
                continue
            metrics, terminal_detail, h1_diag = score_anchor_candidate(
                duration,
                h1,
                anchor=anchor,
                fold=fold,
                base_config=base,
                reset_on_index_gap=reset_on_gap,
            )
            record = {
                "model": model,
                "loss_set": loss,
                "fold": fold_id,
                "phase": args.phase,
                "method": anchor_method_name(anchor),
                "config_id": cid,
                "beta": float(anchor.beta),
                "tau_seconds": float(anchor.tau_seconds),
                "max_deviation_m": float(anchor.max_deviation_m),
                "bound_mode": anchor.bound_mode,
                **metrics,
            }
            rows.append(record)
            # Persist after every expensive candidate so --resume is useful.
            pd.DataFrame(rows).to_csv(grid_path, index=False)

            safe_name = cid.replace("=", "-").replace("__", "_")
            terminal_detail.assign(
                fold=fold_id, config_id=cid
            ).to_csv(
                detail_root / f"{args.phase}__{fold_id}__{safe_name}__terminal.csv",
                index=False,
            )
            h1_diag.assign(fold=fold_id, config_id=cid).to_csv(
                detail_root / f"{args.phase}__{fold_id}__{safe_name}__h1_state.csv",
                index=False,
            )
            print(
                f"[{fold_id}] {cid} score={metrics['composite_score']:.6f} "
                f"rmse16={metrics['rmse_16s_m']:.6f} "
                f"terminal={metrics['terminal_m']:.6f} "
                f"fusion={metrics['fusion_ate_m']:.6f} "
                f"eligible={metrics['eligible']}",
                flush=True,
            )

    grid_frame = pd.DataFrame(rows)
    expected = len(folds) * len(grid)
    if len(grid_frame) != expected:
        raise RuntimeError(
            f"anchor grid incomplete: {len(grid_frame)} rows, expected {expected}"
        )
    grid_frame.to_csv(grid_path, index=False)

    # Foldwise selection, matching the existing safe-fusion calibration policy.
    selected_rows = []
    for method, method_frame in grid_frame.groupby("method", sort=True):
        for fold_id, fold_frame in method_frame.groupby("fold", sort=True):
            best = _best_row(fold_frame)
            selected_rows.append(best.to_dict())
    foldwise = pd.DataFrame(selected_rows)
    foldwise_path = output_root / f"{args.phase}_foldwise_selected.csv"
    foldwise.to_csv(foldwise_path, index=False)

    ranking = (
        foldwise.groupby(["model", "loss_set", "method"], as_index=False)
        .agg(
            mean_composite_score=("composite_score", "mean"),
            worst_fold_score=("composite_score", "max"),
            eligible_fold_count=("eligible", "sum"),
            mean_rmse_16s_m=("rmse_16s_m", "mean"),
            mean_terminal_m=("terminal_m", "mean"),
            mean_mismatch_m=("mismatch_m", "mean"),
            mean_fusion_ate_m=("fusion_ate_m", "mean"),
            mean_anchor_h1_bound_active_rate=("anchor_h1_bound_active_rate", "mean"),
            mean_anchor_terminal_bound_active_rate=("anchor_terminal_bound_active_rate", "mean"),
        )
        .sort_values(
            ["eligible_fold_count", "mean_composite_score"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )
    ranking["physics_anchor_rank"] = range(1, len(ranking) + 1)
    ranking_path = EXPERIMENT_ROOT / f"tables/physics_anchor_{args.phase}_validation_ranking.csv"
    ranking.to_csv(ranking_path, index=False)

    # Shared-parameter audit: one tuple must work across all five folds.
    shared_rows = []
    for cid, candidate in grid_frame.groupby("config_id", sort=True):
        shared_rows.append(
            {
                "config_id": cid,
                "method": str(candidate["method"].iloc[0]),
                "beta": float(candidate["beta"].iloc[0]),
                "tau_seconds": float(candidate["tau_seconds"].iloc[0]),
                "max_deviation_m": float(candidate["max_deviation_m"].iloc[0]),
                "eligible_fold_count": int(candidate["eligible"].sum()),
                "mean_composite_score": float(candidate["composite_score"].mean()),
                "worst_fold_score": float(candidate["composite_score"].max()),
                "mean_rmse_16s_m": float(candidate["rmse_16s_m"].mean()),
                "mean_terminal_m": float(candidate["terminal_m"].mean()),
                "mean_mismatch_m": float(candidate["mismatch_m"].mean()),
                "mean_fusion_ate_m": float(candidate["fusion_ate_m"].mean()),
            }
        )
    shared = pd.DataFrame(shared_rows).sort_values(
        ["eligible_fold_count", "mean_composite_score"],
        ascending=[False, True],
    ).reset_index(drop=True)
    shared["shared_rank"] = range(1, len(shared) + 1)
    shared_path = EXPERIMENT_ROOT / f"tables/physics_anchor_{args.phase}_shared_ranking.csv"
    shared.to_csv(shared_path, index=False)

    # Combine with existing safe-fusion ranking for an at-a-glance comparison.
    safe_path = EXPERIMENT_ROOT / "tables/safe_fusion_validation_ranking.csv"
    combined_path = EXPERIMENT_ROOT / f"tables/postprocessor_{args.phase}_comparison.csv"
    if safe_path.is_file():
        safe = pd.read_csv(safe_path)
        safe = safe.assign(source="existing_safe_fusion")
        anchor_rank = ranking.assign(source=f"physics_anchor_{args.phase}")
        common = [
            "model",
            "method",
            "mean_composite_score",
            "worst_fold_score",
            "eligible_fold_count",
            "mean_rmse_16s_m",
            "mean_terminal_m",
            "mean_mismatch_m",
            "mean_fusion_ate_m",
            "source",
        ]
        combined = pd.concat(
            [safe.reindex(columns=common), anchor_rank.reindex(columns=common)],
            ignore_index=True,
        ).sort_values(
            ["eligible_fold_count", "mean_composite_score"],
            ascending=[False, True],
        )
        combined.to_csv(combined_path, index=False)

    best_foldwise = ranking.iloc[0]
    best_shared = shared.iloc[0]
    write_json(
        output_root / f"{args.phase}_summary.json",
        {
            "complete": True,
            "phase": args.phase,
            "model": model,
            "loss_set": loss,
            "foldwise_best_method": str(best_foldwise["method"]),
            "foldwise_mean_validation_composite_score": float(
                best_foldwise["mean_composite_score"]
            ),
            "foldwise_eligible_fold_count": int(best_foldwise["eligible_fold_count"]),
            "shared_best_config_id": str(best_shared["config_id"]),
            "shared_best_method": str(best_shared["method"]),
            "shared_best_beta": _serialize_number(float(best_shared["beta"])),
            "shared_best_tau_seconds": _serialize_number(
                float(best_shared["tau_seconds"])
            ),
            "shared_best_max_deviation_m": _serialize_number(
                float(best_shared["max_deviation_m"])
            ),
            "shared_mean_validation_composite_score": float(
                best_shared["mean_composite_score"]
            ),
            "shared_eligible_fold_count": int(best_shared["eligible_fold_count"]),
            "outer_test_loaded": False,
            "perfloc_loaded": False,
            "safe_fusion_summary_modified": False,
        },
    )

    print("\n=== foldwise anchor ranking ===")
    print(ranking.to_string(index=False))
    print("\n=== shared-parameter top 10 ===")
    print(shared.head(10).to_string(index=False))
    print(f"\nWrote: {grid_path}")
    print(f"Wrote: {foldwise_path}")
    print(f"Wrote: {ranking_path}")
    print(f"Wrote: {shared_path}")
    if safe_path.is_file():
        print(f"Wrote: {combined_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

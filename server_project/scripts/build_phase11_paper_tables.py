#!/usr/bin/env python3
"""Build all Phase 11 paper CSV/LaTeX tables from frozen source metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_final_validation.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(frame: pd.DataFrame, root: Path, stem: str) -> tuple[Path, Path]:
    csv_path = root / f"{stem}.csv"
    tex_path = root / f"{stem}.tex"
    frame.to_csv(csv_path, index=False)
    tex_path.write_text(
        frame.to_latex(index=False, float_format=lambda value: f"{value:.4f}")
    )
    return csv_path, tex_path


def _metric_value(
    metrics: pd.DataFrame, *, family: str, horizon: str, value: str
) -> pd.DataFrame:
    selected = metrics.loc[
        metrics["record_type"].eq("metric")
        & metrics["aggregation"].eq("sequence")
        & metrics["metric_family"].eq(family)
        & metrics["horizon"].astype(str).isin([horizon, f"{horizon}.0"])
    ].copy()
    return selected[["model", "seed", "sequence_id", value]]


def table1(metrics: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    for label, family, horizon, value in (
        ("h1_rmse_m", "event_count_horizon", "1", "rmse_m"),
        ("h8_rmse_m", "event_count_horizon", "8", "rmse_m"),
        ("tau16_rmse_m", "time_duration_horizon", "16", "rmse_m"),
    ):
        frame = _metric_value(metrics, family=family, horizon=horizon, value=value)
        frame = frame.rename(columns={value: label})
        pieces.append(frame)
    terminal = metrics.loc[
        metrics["record_type"].eq("metric")
        & metrics["aggregation"].eq("sequence")
        & metrics["metric_family"].eq("event"),
        ["model", "seed", "sequence_id", "terminal_net_height_error_m"],
    ].copy()
    terminal["terminal_abs_m"] = terminal["terminal_net_height_error_m"].abs()
    merged = terminal.drop(columns="terminal_net_height_error_m")
    for piece in pieces:
        merged = merged.merge(piece, on=["model", "seed", "sequence_id"], validate="one_to_one")
    seed_macro = merged.groupby(["model", "seed"], as_index=False)[
        ["h1_rmse_m", "h8_rmse_m", "tau16_rmse_m", "terminal_abs_m"]
    ].mean()
    rows = []
    for model, group in seed_macro.groupby("model"):
        row = {"method": model, "seed_count": 0 if model == "fixed_physics" else group["seed"].nunique()}
        for column in ("h1_rmse_m", "h8_rmse_m", "tau16_rmse_m", "terminal_abs_m"):
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_std"] = float(group[column].std(ddof=0))
        rows.append(row)
    order = ["fixed_physics", "barometer_mlp", "independent_event", "full", "bounded_residual_rate"]
    result = pd.DataFrame(rows)
    result["_order"] = result["method"].map({name: index for index, name in enumerate(order)})
    return result.sort_values("_order").drop(columns="_order")


def table2(metrics: pd.DataFrame) -> pd.DataFrame:
    selected = metrics.loc[
        metrics["group_kind"].eq("scenario")
        & metrics["source_fold_ensemble"].fillna(False)
        & metrics["three_seed_ensemble"].fillna(False)
        & metrics["model"].isin(
            [
                "fixed_physics",
                "barometer_mlp_direct",
                "bounded_residual_rate",
                "bounded_residual_rate_ood_gate",
                "bounded_residual_rate_disagreement_gate",
            ]
        )
        & (
            metrics["target_rate_hz"].astype(str).eq("native")
            | (
                metrics["target_rate_hz"].astype(str).eq("1")
                & metrics["sampling_strategy"].eq("causal_last_observation")
            )
        )
    ].copy()
    selected["rate"] = selected["target_rate_hz"].astype(str)
    return selected[
        [
            "model",
            "scenario_id",
            "rate",
            "n",
            "mae_m",
            "rmse_m",
            "signed_bias_m",
            "catastrophic_error_rate",
            "negative_transfer_rate",
            "fallback_rate",
        ]
    ].sort_values(["scenario_id", "rate", "model"])


def table3(fusion: pd.DataFrame) -> pd.DataFrame:
    main = fusion.loc[
        fusion["main_eligible"].fillna(False)
        & fusion["failure_rate"].fillna(1).eq(0)
        & fusion["sequence_id"].ne("advio-23")
    ].copy()
    per_seed = main.groupby(["seed", "method"], as_index=False)[
        ["vertical_ate_m", "endpoint_height_error_m"]
    ].mean()
    sequence_mean = main.groupby(["sequence_id", "method"], as_index=False)["vertical_ate_m"].mean()
    vio = sequence_mean.loc[sequence_mean["method"].eq("vio_only"), ["sequence_id", "vertical_ate_m"]].rename(columns={"vertical_ate_m": "vio"})
    comparison = sequence_mean.merge(vio, on="sequence_id", validate="many_to_one")
    improved = comparison.groupby("method").apply(
        lambda group: int(np.sum(group["vertical_ate_m"] < group["vio"])),
        include_groups=False,
    )
    rows = []
    for method, group in per_seed.groupby("method"):
        rows.append(
            {
                "method": method,
                "seed_count": 0 if method in {"vio_only", "physics_static"} else group["seed"].nunique(),
                "vertical_ate_mean_m": float(group["vertical_ate_m"].mean()),
                "vertical_ate_std_m": float(group["vertical_ate_m"].std(ddof=0)),
                "endpoint_error_mean_m": float(group["endpoint_height_error_m"].mean()),
                "endpoint_error_std_m": float(group["endpoint_height_error_m"].std(ddof=0)),
                "improved_sequence_count_vs_vio": int(improved.loc[method]),
                "sequence_count": 22,
            }
        )
    order = ["vio_only", "physics_static", "mlp_static", "full_static", "bounded_rate_static", "full_dynamic_calibrated", "full_dynamic_shuffled", "full_dynamic_constant"]
    result = pd.DataFrame(rows)
    result["_order"] = result["method"].map({name: index for index, name in enumerate(order)})
    return result.sort_values("_order").drop(columns="_order")


def table4(statistics: pd.DataFrame) -> pd.DataFrame:
    return statistics[
        [
            "comparison",
            "mean_difference",
            "median_difference",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
            "wilcoxon_pvalue",
            "holm_adjusted_pvalue",
            "rank_biserial",
            "improved_count",
            "equal_count",
            "worse_count",
        ]
    ]


def main() -> int:
    args = parse_args()
    _ = yaml.safe_load(args.config.read_text())
    output_root = Path(_paths()["output_root"])
    metric_root = output_root / "metrics"
    table_root = output_root / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    sources = {
        "advio": metric_root / "phase11_advio_multiseed.csv",
        "perfloc": metric_root / "phase11_perfloc_zero_shot_multiseed.csv",
        "fusion": metric_root / "phase11_fusion_multiseed.csv",
        "statistics": metric_root / "phase11_paired_statistics.csv",
    }
    tables = {
        "phase11_table1_advio_height": table1(pd.read_csv(sources["advio"])),
        "phase11_table2_perfloc_zero_shot": table2(pd.read_csv(sources["perfloc"])),
        "phase11_table3_fusion": table3(pd.read_csv(sources["fusion"])),
        "phase11_table4_statistics": table4(pd.read_csv(sources["statistics"])),
    }
    artifacts = []
    for stem, frame in tables.items():
        csv_path, tex_path = _write(frame, table_root, stem)
        artifacts.append(
            {
                "table": stem,
                "rows": len(frame),
                "csv_sha256": _sha256(csv_path),
                "tex_sha256": _sha256(tex_path),
            }
        )
    manifest = {
        "source_metrics": {name: {"path": str(path), "sha256": _sha256(path)} for name, path in sources.items()},
        "tables": artifacts,
        "generated_only_from_source_metrics": True,
    }
    (output_root / "manifests/phase11_paper_table_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

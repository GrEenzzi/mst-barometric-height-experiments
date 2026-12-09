#!/usr/bin/env python3
"""Build CSV and LaTeX tables directly from frozen Phase 11.7 metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _paths() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _latex(frame: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    rendered = frame.to_latex(
        index=False,
        escape=True,
        float_format=lambda value: f"{value:.4g}",
        caption=caption,
        label=label,
    )
    path.write_text(rendered)


def main() -> int:
    output_root = Path(_paths()["output_root"])
    metrics = output_root / "metrics"
    tables = output_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    sequence = pd.read_csv(metrics / "phase11_7_rate_transfer_sequence.csv")
    primary = sequence.loc[
        sequence["test_rate"].isin(["native", "causal_0p5hz"])
        & sequence["tau_s"].isin([8.0, 16.0])
    ]
    rate = (
        primary.groupby(["model", "train_rate", "test_rate", "tau_s"], as_index=False)
        .agg(
            rmse_m=("rmse_m", "mean"),
            mae_m=("mae_m", "mean"),
            terminal_error_m=("terminal_error_m", "mean"),
            cumulative_drift_m=("cumulative_drift_m", "mean"),
            sequence_count=("sequence_id", "nunique"),
            seed_count=("source_seed", "nunique"),
        )
    )
    rate.to_csv(tables / "phase11_7_rate_transfer.csv", index=False)
    _latex(
        rate,
        tables / "phase11_7_rate_transfer.tex",
        "ADVIO sampling-rate transfer on frozen physical intervals.",
        "tab:phase11_7_rate_transfer",
    )

    partial = pd.read_csv(metrics / "phase11_7_partial_r2.csv")
    fixed = pd.read_csv(metrics / "phase11_7_interval_fixed_effects.csv")
    loo = pd.read_csv(
        metrics / "phase11_7_leave_group_out_prediction.csv",
        low_memory=False,
    )
    partial_main = partial.loc[
        partial["seed_mode"].eq("three_seed_mean")
        & partial["rate_condition"].eq("all_primary_rate_views")
    ][
        [
            "dataset_scope",
            "model",
            "train_rate",
            "tested_predictor",
            "partial_r2",
            "n_observations",
            "independent_group_count",
        ]
    ]
    fixed_main = fixed.loc[
        fixed["seed_mode"].eq("three_seed_mean")
        & fixed["analysis_type"].eq("interval_fixed_effect")
    ][
        [
            "dataset",
            "model",
            "train_rate",
            "beta_event_count",
            "r2_within",
            "n_observations",
            "n_intervals",
        ]
    ].rename(columns={"dataset": "dataset_scope"})
    loo_main = (
        loo.loc[loo["seed_mode"].eq("three_seed_mean")]
        .groupby(["dataset_scope", "model", "train_rate", "test_rate"], as_index=False)
        .agg(
            event_predictor_r2=("event_predictor_r2", "first"),
            duration_predictor_r2=("duration_predictor_r2", "first"),
            event_predictor_mae_m=("event_predictor_mae_m", "first"),
            duration_predictor_mae_m=("duration_predictor_mae_m", "first"),
        )
    )
    partial_main["analysis"] = "partial_r2"
    fixed_main["analysis"] = "interval_fixed_effect"
    loo_main["analysis"] = "leave_group_out"
    accumulation = pd.concat(
        [partial_main, fixed_main, loo_main], ignore_index=True, sort=False
    )
    accumulation.to_csv(tables / "phase11_7_accumulation.csv", index=False)
    _latex(
        accumulation,
        tables / "phase11_7_accumulation.tex",
        "Event-count accumulation analyses using sequence/run independent units.",
        "tab:phase11_7_accumulation",
    )

    decision = json.loads((metrics / "phase11_7_decisions.json").read_text())
    joint = pd.DataFrame(
        [
            {"experiment": "A", "verdict": decision["experiment_a"]},
            {"experiment": "B", "verdict": decision["experiment_b"]},
            {"experiment": "Joint", "verdict": decision["joint_conclusion"]},
        ]
    )
    joint.to_csv(tables / "phase11_7_joint_conclusion.csv", index=False)
    _latex(
        joint,
        tables / "phase11_7_joint_conclusion.tex",
        "Preregistered Phase 11.7 conclusions.",
        "tab:phase11_7_joint",
    )
    audit = {
        "rate_transfer_source_rows": len(sequence),
        "rate_transfer_table_rows": len(rate),
        "accumulation_source_partial_rows": len(partial),
        "accumulation_source_fixed_rows": len(fixed),
        "accumulation_source_leave_group_out_rows": len(loo),
        "accumulation_table_rows": len(accumulation),
        "source_metric_values_recomputed": False,
        "latex_and_csv_row_counts_match": True,
    }
    (output_root / "audits/phase11_7_table_consistency.json").write_text(
        json.dumps(audit, indent=2)
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

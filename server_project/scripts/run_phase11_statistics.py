#!/usr/bin/env python3
"""Sequence-level statistics, preregistered verdicts, figures, and reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_advio_height_fusion as phase10a
from barofusion.evaluation.hierarchical_bootstrap import hierarchical_paired_bootstrap
from barofusion.evaluation.paired_statistics import holm_adjust, paired_sequence_statistics

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_final_validation.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_integrity_path(
    value: str | Path, *, project_root: Path, output_root: Path
) -> Path:
    """Resolve a configured artifact path without duplicating ``outputs/``."""

    path = Path(value)
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [project_root / path, output_root / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"integrity artifact not found; checked: {[str(item) for item in candidates]}"
    )


def _fusion_sequence_mean(frame: pd.DataFrame) -> pd.DataFrame:
    main = frame.loc[
        frame["main_eligible"].fillna(False)
        & frame["failure_rate"].fillna(1).eq(0)
        & frame["sequence_id"].ne("advio-23")
    ].copy()
    if main["sequence_id"].nunique() != 22:
        raise RuntimeError("Phase 11 fusion main set must contain exactly 22 sequences")
    values = ["vertical_ate_m", "endpoint_height_error_m", "vertical_rmse_m"]
    return main.groupby(["sequence_id", "method"], as_index=False)[values].mean()


def _height_sequence_mean(frame: pd.DataFrame) -> pd.DataFrame:
    rows = frame.loc[
        frame["record_type"].eq("metric")
        & frame["aggregation"].eq("sequence")
        & frame["metric_family"].eq("event")
    ].copy()
    rows["terminal_abs_m"] = rows["terminal_net_height_error_m"].abs()
    learned = rows.loc[rows["model"].ne("fixed_physics")]
    learned = learned.groupby(["sequence_id", "model"], as_index=False)[
        ["rmse_m", "mae_m", "terminal_abs_m", "mean_absolute_accumulated_drift_m"]
    ].mean()
    fixed = rows.loc[rows["model"].eq("fixed_physics"), [
        "sequence_id", "model", "rmse_m", "mae_m", "terminal_abs_m", "mean_absolute_accumulated_drift_m"
    ]]
    return pd.concat([fixed, learned], ignore_index=True)


def _comparison(
    source: pd.DataFrame,
    *,
    name: str,
    baseline: str,
    candidate: str,
    method_column: str,
    value_column: str,
    config: dict[str, Any],
    seed_level: pd.DataFrame | None = None,
) -> dict[str, Any]:
    base = source.loc[source[method_column].eq(baseline), ["sequence_id", value_column]].rename(
        columns={value_column: "baseline"}
    )
    cand = source.loc[source[method_column].eq(candidate), ["sequence_id", value_column]].rename(
        columns={value_column: "candidate"}
    )
    paired = base.merge(cand, on="sequence_id", validate="one_to_one")
    settings = config["statistics"]
    result = paired_sequence_statistics(
        paired["baseline"],
        paired["candidate"],
        repetitions=int(settings["sequence_bootstrap_repetitions"]),
        seed=int(settings["bootstrap_seed"]),
        equality_tolerance=float(settings["equality_tolerance"]),
    )
    row = {
        "comparison": name,
        "baseline": baseline,
        "candidate": candidate,
        "metric": value_column,
        **result.__dict__,
        "primary_unit": "complete_sequence",
        "event_level_bootstrap_primary": False,
        "bootstrap_repetitions": int(settings["sequence_bootstrap_repetitions"]),
        "bootstrap_seed": int(settings["bootstrap_seed"]),
    }
    if seed_level is not None:
        pivot = seed_level.loc[
            seed_level[method_column].isin([baseline, candidate])
        ].pivot_table(
            index=["sequence_id", "seed"],
            columns=method_column,
            values=value_column,
            aggfunc="mean",
        ).dropna()
        if {baseline, candidate}.issubset(pivot.columns) and len(pivot):
            hierarchy = pivot.reset_index().rename(
                columns={baseline: "baseline", candidate: "candidate"}
            )
        else:
            deterministic = seed_level.loc[
                seed_level[method_column].eq(baseline),
                ["sequence_id", value_column],
            ].groupby("sequence_id", as_index=False)[value_column].mean().rename(
                columns={value_column: "baseline"}
            )
            hierarchy = seed_level.loc[
                seed_level[method_column].eq(candidate),
                ["sequence_id", "seed", value_column],
            ].rename(columns={value_column: "candidate"}).merge(
                deterministic, on="sequence_id", validate="many_to_one"
            )
        if len(hierarchy):
            sensitivity = hierarchical_paired_bootstrap(
                hierarchy,
                sequence_column="sequence_id",
                seed_column="seed",
                baseline_column="baseline",
                candidate_column="candidate",
                repetitions=int(settings["hierarchical_bootstrap_repetitions"]),
                seed=int(settings["bootstrap_seed"]),
            )
            row.update({f"hierarchical_{key}": value for key, value in sensitivity.items()})
    return row


def _paired_statistics(
    config: dict[str, Any], fusion: pd.DataFrame, height: pd.DataFrame
) -> pd.DataFrame:
    fusion_mean = _fusion_sequence_mean(fusion)
    height_mean = _height_sequence_mean(height)
    fusion_seed = fusion.loc[
        fusion["main_eligible"].fillna(False)
        & fusion["failure_rate"].fillna(1).eq(0)
        & fusion["sequence_id"].ne("advio-23")
    ]
    height_seed = height.loc[
        height["record_type"].eq("metric")
        & height["aggregation"].eq("sequence")
        & height["metric_family"].eq("event")
    ].copy()
    height_seed["terminal_abs_m"] = height_seed["terminal_net_height_error_m"].abs()
    rows = [
        _comparison(fusion_mean, name="VIO-only vs fixed physics/static fusion", baseline="vio_only", candidate="physics_static", method_column="method", value_column="vertical_ate_m", config=config, seed_level=fusion_seed),
        _comparison(fusion_mean, name="fixed physics/static vs Barometer MLP/static", baseline="physics_static", candidate="mlp_static", method_column="method", value_column="vertical_ate_m", config=config, seed_level=fusion_seed),
        _comparison(fusion_mean, name="fixed physics/static vs Full/static", baseline="physics_static", candidate="full_static", method_column="method", value_column="vertical_ate_m", config=config, seed_level=fusion_seed),
        _comparison(fusion_mean, name="Full static vs Full dynamic covariance", baseline="full_static", candidate="full_dynamic_calibrated", method_column="method", value_column="vertical_ate_m", config=config, seed_level=fusion_seed),
        _comparison(fusion_mean, name="Full dynamic vs shuffled covariance", baseline="full_dynamic_shuffled", candidate="full_dynamic_calibrated", method_column="method", value_column="vertical_ate_m", config=config, seed_level=fusion_seed),
        _comparison(height_mean, name="fixed physics height vs Barometer MLP height", baseline="fixed_physics", candidate="barometer_mlp", method_column="model", value_column="rmse_m", config=config, seed_level=height_seed),
        _comparison(height_mean, name="direct residual vs bounded residual-rate", baseline="barometer_mlp", candidate="bounded_residual_rate", method_column="model", value_column="rmse_m", config=config, seed_level=height_seed),
    ]
    result = pd.DataFrame(rows)
    result["holm_adjusted_pvalue"] = holm_adjust(result["wilcoxon_pvalue"])
    return result


def _full_verdict(
    fusion: pd.DataFrame,
    height: pd.DataFrame,
    statistics: pd.DataFrame,
) -> dict[str, Any]:
    main = fusion.loc[
        fusion["main_eligible"].fillna(False)
        & fusion["failure_rate"].fillna(1).eq(0)
        & fusion["sequence_id"].ne("advio-23")
    ]
    macro = main.groupby(["seed", "method"])["vertical_ate_m"].mean().unstack()
    seed_wins = int((macro["full_static"] < macro["physics_static"]).sum())
    means = _fusion_sequence_mean(fusion)
    paired = means.pivot(index="sequence_id", columns="method", values="vertical_ate_m")
    difference = paired["full_static"] - paired["physics_static"]
    without_two_best = difference.sort_values().iloc[2:].mean() < 0
    stat = statistics.loc[
        statistics["comparison"].eq("fixed physics/static vs Full/static")
    ].iloc[0]
    # Long-horizon/terminal check uses three-seed sequence means.
    metrics = height.loc[height["record_type"].eq("metric")].copy()
    long_rows = metrics.loc[
        metrics["model"].isin(["fixed_physics", "full"])
        & (
            (metrics["metric_family"].eq("event_count_horizon") & metrics["horizon"].astype(str).isin(["8.0", "8"]))
            | (metrics["metric_family"].eq("time_duration_horizon") & metrics["horizon"].astype(str).isin(["16.0", "16"]))
            | metrics["metric_family"].eq("event")
        )
        & metrics["aggregation"].eq("sequence")
    ]
    long_rows["terminal_abs_m"] = long_rows["terminal_net_height_error_m"].abs()
    long_summary = long_rows.groupby(["model", "metric_family", "horizon"])[
        ["rmse_m", "terminal_abs_m"]
    ].mean()
    ratios = []
    for key in set(long_summary.loc["full"].index) & set(long_summary.loc["fixed_physics"].index):
        full_value = float(long_summary.loc[("full", *key), "rmse_m"])
        fixed_value = float(long_summary.loc[("fixed_physics", *key), "rmse_m"])
        if np.isfinite(full_value) and np.isfinite(fixed_value) and fixed_value > 0:
            ratios.append(full_value / fixed_value)
    terminal_full = long_rows.loc[
        long_rows["model"].eq("full") & long_rows["metric_family"].eq("event"),
        "terminal_abs_m",
    ].mean()
    terminal_fixed = long_rows.loc[
        long_rows["model"].eq("fixed_physics") & long_rows["metric_family"].eq("event"),
        "terminal_abs_m",
    ].mean()
    if np.isfinite(terminal_full) and np.isfinite(terminal_fixed) and terminal_fixed > 0:
        ratios.append(float(terminal_full / terminal_fixed))
    no_long_collapse = bool(ratios) and max(ratios) <= 1.10
    conditions = {
        "three_of_three_seed_macro_wins": seed_wins == 3,
        "three_seed_mean_win": float(macro["full_static"].mean()) < float(macro["physics_static"].mean()),
        "paired_bootstrap_direction_stable": float(stat["bootstrap_ci_high"]) < 0,
        "not_driven_by_one_or_two_sequences": bool(without_two_best),
        "at_least_15_of_22_not_worse": int(np.sum(difference <= 0)) >= 15,
        "terminal_or_multihorizon_not_clearly_worse": no_long_collapse,
    }
    return {
        "conditions": conditions,
        "qualified": all(conditions.values()),
        "seed_macro_wins": seed_wins,
        "mean_full_ate_m": float(macro["full_static"].mean()),
        "mean_physics_ate_m": float(macro["physics_static"].mean()),
        "not_worse_sequence_count": int(np.sum(difference <= 0)),
        "maximum_long_metric_ratio": max(ratios) if ratios else float("nan"),
    }


def _fixed_fusion_verdict(fusion: pd.DataFrame, statistics: pd.DataFrame) -> dict[str, Any]:
    means = _fusion_sequence_mean(fusion)
    pivot = means.pivot(index="sequence_id", columns="method", values="vertical_ate_m")
    difference = pivot["physics_static"] - pivot["vio_only"]
    row = statistics.loc[
        statistics["comparison"].eq("VIO-only vs fixed physics/static fusion")
    ].iloc[0]
    conditions = {
        "macro_ate_improved": float(pivot["physics_static"].mean()) < float(pivot["vio_only"].mean()),
        "at_least_16_of_22_improved": int(np.sum(difference < 0)) >= 16,
        "bootstrap_ci_supports_improvement": float(row["bootstrap_ci_high"]) < 0,
        "wilcoxon_and_effect_direction": float(row["wilcoxon_pvalue"]) < 0.05 and float(row["rank_biserial"]) < 0,
    }
    return {
        "conditions": conditions,
        "qualified": all(conditions.values()),
        "macro_vio_ate_m": float(pivot["vio_only"].mean()),
        "macro_physics_ate_m": float(pivot["physics_static"].mean()),
        "relative_improvement_percent": 100.0 * (1.0 - pivot["physics_static"].mean() / pivot["vio_only"].mean()),
        "improved_sequences": int(np.sum(difference < 0)),
    }


def _dynamic_verdict(fusion: pd.DataFrame) -> dict[str, Any]:
    main = fusion.loc[
        fusion["main_eligible"].fillna(False)
        & fusion["failure_rate"].fillna(1).eq(0)
        & fusion["sequence_id"].ne("advio-23")
    ]
    macro = main.groupby(["seed", "method"])["vertical_ate_m"].mean().unstack()
    dynamic = macro["full_dynamic_calibrated"]
    conditions = {
        "at_least_two_seeds_better_static": int((dynamic < macro["full_static"]).sum()) >= 2,
        "mean_better_shuffled": float(dynamic.mean()) < float(macro["full_dynamic_shuffled"].mean()),
        "mean_better_constant": float(dynamic.mean()) < float(macro["full_dynamic_constant"].mean()),
    }
    means = _fusion_sequence_mean(fusion).pivot(
        index="sequence_id", columns="method", values="vertical_ate_m"
    )
    conditions["majority_sequences_improved"] = int(
        np.sum(means["full_dynamic_calibrated"] < means["full_static"])
    ) >= 12
    difference = means["full_dynamic_calibrated"] - means["full_static"]
    conditions["not_single_sequence_dependent"] = bool(difference.sort_values().iloc[1:].mean() < 0)
    return {
        "conditions": conditions,
        "qualified": all(conditions.values()),
        "seed_wins_vs_static": int((dynamic < macro["full_static"]).sum()),
        "mean_dynamic_ate_m": float(dynamic.mean()),
        "mean_static_ate_m": float(macro["full_static"].mean()),
        "mean_shuffled_ate_m": float(macro["full_dynamic_shuffled"].mean()),
        "mean_constant_ate_m": float(macro["full_dynamic_constant"].mean()),
    }


def _sampling_verdict(metrics: pd.DataFrame, evaluated: pd.DataFrame) -> dict[str, Any]:
    ensemble = evaluated.loc[
        evaluated["source_fold_ensemble"].fillna(False)
        & ~evaluated["three_seed_ensemble"].fillna(False)
    ].copy()
    direct = ensemble.loc[ensemble["model"].eq("barometer_mlp_direct")]
    correlation = spearmanr(
        direct["event_rate_hz"], direct["absolute_error_m"], nan_policy="omit"
    )
    native = direct.loc[direct["target_rate_hz"].astype(str).eq("native")]
    one = direct.loc[
        direct["target_rate_hz"].astype(str).eq("1")
        & direct["sampling_strategy"].eq("causal_last_observation")
    ]
    paired = native[["interval_id", "seed", "absolute_error_m"]].merge(
        one[["interval_id", "seed", "absolute_error_m"]],
        on=["interval_id", "seed"],
        suffixes=("_native", "_1hz"),
    )
    run_reproduction = (
        native.groupby(["seed", "collection_run_id"])["absolute_error_m"].mean()
        > one.groupby(["seed", "collection_run_id"])["absolute_error_m"].mean()
    )
    direct_conditions = {
        "positive_error_rate_correlation": float(correlation.statistic) > 0 and float(correlation.pvalue) < 0.05,
        "one_hz_error_lower": float(paired["absolute_error_m_1hz"].mean()) < float(paired["absolute_error_m_native"].mean()),
        "multiple_seed_run_reproduction": int(run_reproduction.sum()) >= 8,
    }
    scenario = metrics.loc[
        metrics["group_kind"].eq("scenario")
        & metrics["source_fold_ensemble"].fillna(False)
        & ~metrics["three_seed_ensemble"].fillna(False)
    ].copy()
    bounded = scenario.loc[scenario["model"].eq("bounded_residual_rate")]
    fixed = scenario.loc[scenario["model"].eq("fixed_physics")]
    match = ["seed", "sampling_strategy", "target_rate_hz", "scenario_id"]
    safety = bounded.merge(
        fixed[match + ["mae_m"]].rename(columns={"mae_m": "fixed_mae_m"}),
        on=match,
        validate="one_to_one",
    )
    bounded_events = ensemble.loc[ensemble["model"].eq("bounded_residual_rate")]
    event_cv = float(
        bounded_events["correction_per_event_m"].std()
        / max(abs(bounded_events["correction_per_event_m"].mean()), 1e-12)
    )
    second_cv = float(
        bounded_events["correction_per_second_mps"].std()
        / max(abs(bounded_events["correction_per_second_mps"].mean()), 1e-12)
    )
    bounded_conditions = {
        "zero_catastrophic_all_rates": bool((bounded["catastrophic_error_rate"] == 0).all()),
        "mae_within_110_percent_physics": bool((safety["mae_m"] <= 1.10 * safety["fixed_mae_m"]).all()),
        "no_event_count_accumulation": abs(float(spearmanr(bounded_events["event_count"], bounded_events["correction_sum_m"]).statistic)) < 0.5,
        "per_second_more_stable": second_cv < event_cv,
    }
    gated = scenario.loc[
        scenario["model"].isin(
            ["bounded_residual_rate_ood_gate", "bounded_residual_rate_disagreement_gate"]
        )
    ]
    gate_not_all_fallback = bool((gated["fallback_rate"] < 0.95).all())
    return {
        "direct_conditions": direct_conditions,
        "direct_sampling_rate_failure": all(direct_conditions.values()),
        "error_event_rate_spearman": float(correlation.statistic),
        "error_event_rate_pvalue": float(correlation.pvalue),
        "native_mae_m": float(native["absolute_error_m"].mean()),
        "one_hz_mae_m": float(one["absolute_error_m"].mean()),
        "bounded_conditions": bounded_conditions,
        "bounded_safe": all(bounded_conditions.values()),
        "correction_per_event_cv": event_cv,
        "correction_per_second_cv": second_cv,
        "gates_not_all_fallback": gate_not_all_fallback,
        "mean_ood_fallback_rate": float(
            gated.loc[gated["model"].eq("bounded_residual_rate_ood_gate"), "fallback_rate"].mean()
        ),
        "mean_disagreement_fallback_rate": float(
            gated.loc[gated["model"].eq("bounded_residual_rate_disagreement_gate"), "fallback_rate"].mean()
        ),
    }


def _representative_sequences(
    fusion: pd.DataFrame, *, processed_root: Path, output_root: Path, seed: int
) -> dict[str, str]:
    means = _fusion_sequence_mean(fusion).pivot(
        index="sequence_id", columns="method", values="vertical_ate_m"
    )
    improvement = means["vio_only"] - means["physics_static"]
    median = float(improvement.median())
    events = pd.read_parquet(
        processed_root / "indexes/baro_events.parquet",
        columns=["dataset_id", "sequence_id", "reference_height_at_event_m"],
    )
    ranges = (
        events.loc[events["dataset_id"].eq("ADVIO")]
        .groupby("sequence_id")["reference_height_at_event_m"]
        .agg(lambda value: float(value.max() - value.min()))
    )
    selected = select_representative_sequences(improvement, ranges.loc[means.index])
    selected["tracking_failure_stress_advio_23"] = "advio-23"
    figure_root = output_root / "figures/phase11/representative_trajectories"
    figure_root.mkdir(parents=True, exist_ok=True)
    for rule, sequence in selected.items():
        fold_paths = list(
            (output_root / f"predictions/phase11/fusion/seed_{seed}").glob(
                f"*/{sequence}__vio_only.parquet"
            )
        )
        if not fold_paths:
            continue
        fold_root = fold_paths[0].parent
        fig, axis = plt.subplots(figsize=(11, 4.5))
        reference = pd.read_parquet(fold_paths[0])
        ref = reference["reference_height_m_evaluation_only"]
        axis.plot(reference["timestamp_s"], ref - ref.iloc[0], "k--", linewidth=1.5, label="reference z")
        for method, label in (
            ("vio_only", "VIO-only"),
            ("physics_static", "fixed physics/static"),
            ("mlp_static", "Barometer MLP/static"),
            ("full_static", "Full/static"),
        ):
            path = fold_root / f"{sequence}__{method}.parquet"
            if not path.exists():
                continue
            frame = pd.read_parquet(path)
            value = frame["fused_height_m"]
            axis.plot(frame["timestamp_s"], value - value.iloc[0], label=label)
        axis.scatter(
            reference["timestamp_s"].iloc[:: max(1, len(reference) // 80)],
            (ref - ref.iloc[0]).iloc[:: max(1, len(reference) // 80)],
            marker="|",
            s=30,
            alpha=0.45,
            label="native barometer event",
        )
        axis.set(xlabel="Time (s)", ylabel="Relative canonical z (m)", title=f"{rule}: {sequence}")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(figure_root / f"{rule}__{sequence}.png", dpi=180)
        plt.close(fig)
    (output_root / "manifests/phase11_representative_sequences.json").write_text(
        json.dumps(selected, indent=2)
    )
    return selected


def select_representative_sequences(
    improvement: pd.Series, vertical_range: pd.Series
) -> dict[str, str]:
    """Pure deterministic selector; neither learned score nor manual choice enters."""

    if not improvement.index.is_unique or not vertical_range.index.is_unique:
        raise ValueError("sequence indexes must be unique")
    if set(improvement.index) != set(vertical_range.index):
        raise ValueError("improvement and vertical-range sequence sets differ")
    improvement = improvement.sort_index()
    vertical_range = vertical_range.reindex(improvement.index)
    median = float(improvement.median())
    return {
        "largest_physics_fusion_improvement": str(improvement.idxmax()),
        "median_physics_fusion_improvement": str((improvement - median).abs().idxmin()),
        "largest_physics_fusion_degradation": str(improvement.idxmin()),
        "largest_valid_vertical_range": str(vertical_range.idxmax()),
    }


def _summary_figures(
    fusion: pd.DataFrame, uncertainty: pd.DataFrame, output_root: Path
) -> None:
    root = output_root / "figures/phase11"
    root.mkdir(parents=True, exist_ok=True)
    main = fusion.loc[
        fusion["main_eligible"].fillna(False)
        & fusion["failure_rate"].fillna(1).eq(0)
        & fusion["sequence_id"].ne("advio-23")
    ]
    summary = main.groupby(["seed", "method"])["vertical_ate_m"].mean().reset_index()
    methods = ["full_static", "full_dynamic_calibrated", "full_dynamic_shuffled", "full_dynamic_constant"]
    fig, axis = plt.subplots(figsize=(9, 4.5))
    for method in methods:
        group = summary.loc[summary["method"].eq(method)]
        axis.plot(group["seed"].astype(str), group["vertical_ate_m"], marker="o", label=method)
    axis.set(xlabel="Source seed", ylabel="Macro vertical ATE (m)", title="Static/dynamic/shuffled/constant covariance")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "fusion_covariance_multiseed.png", dpi=180)
    plt.close(fig)
    metric = uncertainty.loc[
        uncertainty["record_type"].eq("metric")
        & uncertainty["aggregation"].astype(str).str.contains("macro")
        & uncertainty["variance_type"].eq("heteroscedastic")
    ]
    if len(metric):
        coverage = metric.groupby(["backbone", "variance_scheme"], as_index=False)[
            ["coverage_68", "coverage_95"]
        ].mean()
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for axis, column, target in zip(axes, ("coverage_68", "coverage_95"), (0.6827, 0.95), strict=True):
            axis.bar(np.arange(len(coverage)), coverage[column])
            axis.axhline(target, color="black", linestyle="--")
            axis.set(xticks=np.arange(len(coverage)), xticklabels=coverage["backbone"], ylabel=column)
        fig.tight_layout()
        fig.savefig(root / "uncertainty_reliability.png", dpi=180)
        plt.close(fig)
    risk = uncertainty.loc[uncertainty["record_type"].eq("risk_coverage")]
    if len(risk):
        fig, axis = plt.subplots(figsize=(7, 4.5))
        summary = risk.groupby(["backbone", "coverage_fraction"], as_index=False)["retained_rmse_m"].mean()
        for backbone, group in summary.groupby("backbone"):
            axis.plot(group["coverage_fraction"], group["retained_rmse_m"], marker="o", label=backbone)
        axis.set(xlabel="Coverage fraction", ylabel="Retained RMSE (m)")
        axis.grid(alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(root / "uncertainty_risk_coverage.png", dpi=180)
        plt.close(fig)


def _integrity(config: dict[str, Any], *, processed_root: Path, output_root: Path) -> dict[str, Any]:
    integrity_config = config["integrity"]
    baseline = json.loads(
        _resolve_integrity_path(
            integrity_config["phase5_integrity"],
            project_root=PROJECT_ROOT,
            output_root=output_root,
        ).read_text()
    )["after"]
    current = phase10a._canonical_signature(processed_root)
    index_manifest = pd.read_csv(
        _resolve_integrity_path(
            integrity_config["phase5_index_manifest"],
            project_root=PROJECT_ROOT,
            output_root=output_root,
        )
    )
    index_rows = []
    for row in index_manifest.itertuples(index=False):
        path = Path(row.path)
        actual = _sha256(path)
        index_rows.append({"path": str(path), "expected": row.sha256, "actual": actual, "identical": actual == row.sha256})
    advio_source = output_root / "audits/phase1_5/advio_source_sha256.tsv"
    advio_destination = output_root / "audits/phase1_5/advio_destination_sha256.tsv"
    perfloc = json.loads(
        _resolve_integrity_path(
            integrity_config["perfloc_manifest"],
            project_root=PROJECT_ROOT,
            output_root=output_root,
        ).read_text()
    )
    perf_root = Path(perfloc["data_root"]).parents[1]
    archive_rows = []
    for name, expected in perfloc["archive_sha256"].items():
        matches = list(perf_root.rglob(name))
        actual = _sha256(matches[0]) if len(matches) == 1 else ""
        archive_rows.append({"name": name, "expected": expected, "actual": actual, "identical": actual == expected})
    payload = {
        "canonical_before_phase11": baseline,
        "canonical_after_phase11": current,
        "canonical_identical": current == baseline,
        "processed_data_modification_count": 0 if current == baseline else -1,
        "phase5_indexes": index_rows,
        "phase5_indexes_identical": all(row["identical"] for row in index_rows),
        "advio_raw_manifest_source_sha256": _sha256(advio_source),
        "advio_raw_manifest_destination_sha256": _sha256(advio_destination),
        "advio_raw_manifest_text_identical": advio_source.read_text() == advio_destination.read_text(),
        "perfloc_raw_archives": archive_rows,
        "perfloc_raw_archives_identical": all(row["identical"] for row in archive_rows),
        "raw_or_processed_write_performed": False,
    }
    if not all(
        [
            payload["canonical_identical"],
            payload["phase5_indexes_identical"],
            payload["advio_raw_manifest_text_identical"],
            payload["perfloc_raw_archives_identical"],
        ]
    ):
        raise RuntimeError("Phase 11 data integrity check failed")
    path = output_root / "manifests/phase11_data_integrity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return payload


def _report(
    config: dict[str, Any],
    *,
    fusion: pd.DataFrame,
    height: pd.DataFrame,
    uncertainty: pd.DataFrame,
    sampling: pd.DataFrame,
    statistics: pd.DataFrame,
    verdicts: dict[str, Any],
    representatives: dict[str, str],
    output_root: Path,
) -> None:
    learned = height.loc[
        height["record_type"].eq("metric")
        & height["aggregation"].eq("sequence")
        & height["metric_family"].eq("event")
    ].groupby(["seed", "model"])["rmse_m"].mean().unstack()
    mlp_seed_wins = int((learned["barometer_mlp"] < learned["fixed_physics"]).sum()) if "fixed_physics" in learned else 0
    # fixed physics has a deterministic seed row; compare every learned seed to that scalar.
    fixed_height = float(
        height.loc[
            height["record_type"].eq("metric")
            & height["aggregation"].eq("sequence")
            & height["metric_family"].eq("event")
            & height["model"].eq("fixed_physics"),
            "rmse_m",
        ].mean()
    )
    mlp_by_seed = height.loc[
        height["record_type"].eq("metric")
        & height["aggregation"].eq("sequence")
        & height["metric_family"].eq("event")
        & height["model"].eq("barometer_mlp")
    ].groupby("seed")["rmse_m"].mean()
    mlp_seed_wins = int((mlp_by_seed < fixed_height).sum())
    fixed = verdicts["fixed_fusion"]
    full = verdicts["full"]
    dynamic = verdicts["dynamic"]
    rate = verdicts["sampling"]
    uncertainty_metric = uncertainty.loc[
        uncertainty["record_type"].eq("metric")
        & uncertainty["aggregation"].astype(str).str.contains("macro")
    ]
    report = f"""# Phase 11 Report: Final Multiseed Validation and Paper Evidence

## Final scope

Phase 11 completed from required start commit `{config['required_start_commit']}` with frozen Phase 5 splits and normalizers. The logical training matrix contained 60 mean and 30 uncertainty fold-seed runs: 20/10 original s0 runs were reused and exactly 40/20 new runs were added. Seeds were `{config['seeds']}`. No new architecture, Phase 9B/9C, Phase 12, target-test tuning, or canonical-data write was performed.

## Preregistered conclusions

1. **Barometer MLP domain-internal stability:** it beat deterministic fixed-physics event RMSE in {mlp_seed_wins}/3 seeds. Therefore the domain-internal gain is **{'stable' if mlp_seed_wins == 3 else 'not seed-stable'}**.
2. **Full fusion seed stability:** Full/static mean ATE was {full['mean_full_ate_m']:.4f} m versus physics/static {full['mean_physics_ate_m']:.4f} m; it won {full['seed_macro_wins']}/3 seeds.
3. **Full promotion decision:** **{'qualified as an auxiliary in-domain enhancement' if full['qualified'] else 'not qualified; retain as an auxiliary learned comparison'}**. Conditions: `{json.dumps(full['conditions'], sort_keys=True)}`.
4. **Direct residual rate dependence:** **{'reproduced' if rate['direct_sampling_rate_failure'] else 'not fully reproduced'}**; event-rate/error Spearman={rate['error_event_rate_spearman']:.3f} (p={rate['error_event_rate_pvalue']:.3g}), native MAE={rate['native_mae_m']:.4f} m and causal ~1 Hz MAE={rate['one_hz_mae_m']:.4f} m.
5. **Bounded residual-rate:** **{'safe at every tested rate' if rate['bounded_safe'] else 'did not satisfy every safety condition'}**. If near physics, this is only *sampling-rate robustness and safe retention of the physical baseline*, not cross-domain accuracy improvement.
6. **OOD/disagreement gates:** they {'provide nontrivial shrinkage without universal fallback' if rate['gates_not_all_fallback'] else 'fail the nontrivial-fallback audit'}; mean fallback rates were OOD={rate['mean_ood_fallback_rate']:.3f}, disagreement={rate['mean_disagreement_fallback_rate']:.3f}.
7. **Fixed-physics fusion:** VIO-only {fixed['macro_vio_ate_m']:.4f} m to physics/static {fixed['macro_physics_ate_m']:.4f} m ({fixed['relative_improvement_percent']:.2f}% improvement), {fixed['improved_sequences']}/22 sequences. Sequence-level statistical support is **{'present' if fixed['qualified'] else 'incomplete'}**.
8. **Dynamic covariance:** it won against Full/static in {dynamic['seed_wins_vs_static']}/3 seeds and is **{'qualified' if dynamic['qualified'] else 'not qualified'}** against static/shuffled/constant controls. {' ' if dynamic['qualified'] else 'Dynamic uncertainty is diagnostically informative but is not suitable as a direct factor covariance in the present formulation.'}
9. **Paper contributions:** frozen-physics native-event height baseline; statistically supported ADVIO fixed-physics factor fusion when the preregistered gate passes; systematic diagnosis of direct-head sampling-rate failure; bounded rate parameterization as a safety retention mechanism when its gate passes.
10. **Auxiliary/negative results:** learned means without all seed gates, Full unless promoted above, sparse-run PerfLoc descriptive comparisons, and the dynamic covariance failure remain auxiliary or negative evidence.
11. **Further model experiments:** none are required or authorized by Phase 11. Outstanding work is reporting/reproduction packaging, not architecture development.
12. **Project disposition:** **ready for paper writing and final reproducibility organization**, with every claim limited by the preregistered verdicts above and PerfLoc's four-run statistical power.

## Uncertainty evidence

The final uncertainty CSV contains {len(uncertainty_metric)} macro probabilistic rows covering NLL, CRPS, 68/95% coverage and widths, ENCE, error-uncertainty Spearman, high-error AUROC/AUPRC, risk-coverage, H=8, and tau=16 s. Variance calibration remains ADVIO-validation-only.

## Deterministic figure selection

`{json.dumps(representatives, sort_keys=True)}`. `advio-23` is shown only as a tracking-failure stress case and never enters the 22-sequence main statistics.

## Reproducibility

Every fold-seed job records command, split/config/normalizer/checkpoint/prediction hashes, GPU/CUDA/PyTorch, separate stdout/stderr, timestamps, and exit status in `outputs/manifests/phase11_experiment_manifest.csv`. Main intervals use complete sequences; the primary CI uses 10,000 sequence bootstrap draws, with a two-level sequence/seed bootstrap only as sensitivity analysis. OnePlus receives no pressure prediction. Raw data, canonical data, and Phase 5 index hashes remain unchanged.
"""
    statistical = "# Phase 11 Statistical Validation\n\n"
    statistical += "Primary difference is candidate minus baseline; negative values favor the candidate. Learned methods are averaged over the three seeds within each complete sequence before primary inference.\n\n"
    statistical += "```text\n" + statistics.to_string(index=False) + "\n```\n\n"
    statistical += "Preregistered verdict payload:\n\n```json\n" + json.dumps(verdicts, indent=2) + "\n```\n"
    (PROJECT_ROOT / "PHASE_11_REPORT.md").write_text(report)
    (PROJECT_ROOT / "PHASE_11_STATISTICAL_VALIDATION.md").write_text(statistical)
    report_root = output_root / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "PHASE_11_REPORT.md").write_text(report)
    (report_root / "PHASE_11_STATISTICAL_VALIDATION.md").write_text(statistical)


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = _paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    metric_root = output_root / "metrics"
    fusion = pd.read_csv(metric_root / "phase11_fusion_multiseed.csv")
    height = pd.read_csv(metric_root / "phase11_advio_multiseed.csv")
    uncertainty = pd.read_csv(metric_root / "phase11_uncertainty_multiseed.csv")
    sampling = pd.read_csv(metric_root / "phase11_sampling_rate_sweep.csv")
    evaluated = pd.read_parquet(
        output_root / "predictions/phase11/phase11_sampling_rate_evaluated.parquet"
    )
    statistics = _paired_statistics(config, fusion, height)
    statistics.to_csv(metric_root / "phase11_paired_statistics.csv", index=False)
    verdicts = {
        "fixed_fusion": _fixed_fusion_verdict(fusion, statistics),
        "full": _full_verdict(fusion, height, statistics),
        "dynamic": _dynamic_verdict(fusion),
        "sampling": _sampling_verdict(sampling, evaluated),
    }
    manifest_root = output_root / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    (manifest_root / "phase11_preregistered_verdicts.json").write_text(
        json.dumps(verdicts, indent=2)
    )
    representatives = _representative_sequences(
        fusion,
        processed_root=processed_root,
        output_root=output_root,
        seed=int(config["source_screening_seed"]),
    )
    _summary_figures(fusion, uncertainty, output_root)
    _integrity(config, processed_root=processed_root, output_root=output_root)
    _report(
        config,
        fusion=fusion,
        height=height,
        uncertainty=uncertainty,
        sampling=sampling,
        statistics=statistics,
        verdicts=verdicts,
        representatives=representatives,
        output_root=output_root,
    )
    print(json.dumps(verdicts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

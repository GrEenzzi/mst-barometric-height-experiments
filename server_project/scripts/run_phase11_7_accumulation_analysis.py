#!/usr/bin/env python3
"""Run preregistered interval-level accumulation and causal analyses."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.evaluation.accumulation_models import (
    _fit,
    fit_registered_models,
    leave_one_group_out_predictions,
    prediction_metrics,
)
from barofusion.evaluation.cluster_bootstrap import cluster_bootstrap
from barofusion.evaluation.interval_fixed_effects import (
    difference_slope,
    fixed_effect_cluster_ci,
    paired_rate_contrast,
    within_interval_slope,
)
from barofusion.evaluation.partial_r2 import partial_r2

ANALYSIS_CONFIG = PROJECT_ROOT / "configs/analysis/phase11_7_accumulation.yaml"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _group_column(dataset: str) -> str:
    return "sequence_id" if dataset == "ADVIO" else "collection_run_id"


def _seed_mean(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "dataset",
        "sequence_id",
        "collection_run_id",
        "device_id",
        "scenario_id",
        "interval_id",
        "overlap_group",
        "model",
        "train_rate",
        "test_rate",
        "sampling_strategy",
    ]
    numeric = [
        "start_time_s",
        "end_time_s",
        "duration_s",
        "event_count",
        "event_rate_hz",
        "delta_height_gt_m",
        "physical_prediction_m",
        "learned_correction_sum_m",
        "prediction_m",
        "signed_error_m",
        "absolute_error_m",
        "correction_per_event_m",
        "correction_per_second_mps",
        "mean_predicted_rate_mps",
        "pressure_coverage",
    ]
    aggregations: dict[str, str] = {column: "mean" for column in numeric}
    aggregations.update(
        {
            "anomaly_flag": "max",
            "is_primary_nonoverlap_interval": "min",
            "source_seed": lambda values: "three_seed_mean",
        }
    )
    return frame.groupby(keys, as_index=False, dropna=False).agg(aggregations)


def _rate_conditions(dataset: str) -> dict[str, set[str]]:
    controlled = "causal_0p5hz" if dataset == "ADVIO" else "causal_1hz"
    return {
        "all_primary_rate_views": set(),
        "native": {"native"},
        "controlled_approximately_1hz": {controlled},
    }


def _select_rate_condition(frame: pd.DataFrame, condition: str, rates: set[str]) -> pd.DataFrame:
    primary_strategy = frame["sampling_strategy"].isin(
        ["native", "causal_last_observation"]
    )
    if condition == "all_primary_rate_views":
        return frame.loc[primary_strategy]
    return frame.loc[primary_strategy & frame["test_rate"].isin(rates)]


def _prepared(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["abs_delta_height_gt_m"] = result["delta_height_gt_m"].abs()
    result["direction"] = np.sign(result["delta_height_gt_m"])
    result["abs_correction_m"] = result["learned_correction_sum_m"].abs()
    result["physical_error_m"] = (
        result["physical_prediction_m"] - result["delta_height_gt_m"]
    ).abs()
    return result


def regression_and_partial_r2(
    table: pd.DataFrame, seed_mean: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    regression_rows, partial_rows = [], []
    for seed_mode, source in [("three_seed_mean", seed_mean), ("each_seed", table)]:
        for dataset in ("ADVIO", "PerfLoc"):
            dataset_frame = source.loc[
                source["dataset"].eq(dataset) & ~source["model"].eq("fixed_physics")
            ]
            group_column = _group_column(dataset)
            for condition, rates in _rate_conditions(dataset).items():
                conditioned = _select_rate_condition(dataset_frame, condition, rates)
                group_keys = ["model", "train_rate"]
                if seed_mode == "each_seed":
                    group_keys.append("source_seed")
                for keys, group in conditioned.groupby(group_keys, dropna=False):
                    keys = keys if isinstance(keys, tuple) else (keys,)
                    if len(group) < 6:
                        continue
                    model, train_rate = keys[:2]
                    seed_value = keys[2] if len(keys) > 2 else "three_seed_mean"
                    fitted = fit_registered_models(group)
                    fitted.insert(0, "dataset_scope", dataset)
                    fitted.insert(1, "model", model)
                    fitted.insert(2, "train_rate", train_rate)
                    fitted.insert(3, "rate_condition", condition)
                    fitted.insert(4, "seed_mode", seed_mode)
                    fitted.insert(5, "source_seed", seed_value)
                    fitted["independent_group_column"] = group_column
                    fitted["independent_group_count"] = group[group_column].nunique()
                    regression_rows.append(fitted)
                    prepared = _prepared(group)
                    predictors = [
                        "event_count",
                        "duration_s",
                        "abs_delta_height_gt_m",
                        "direction",
                    ]
                    for tested in ("event_count", "duration_s"):
                        result = partial_r2(
                            prepared,
                            response="learned_correction_sum_m",
                            predictors=predictors,
                            tested_predictor=tested,
                        )
                        partial_rows.append(
                            {
                                "dataset_scope": dataset,
                                "model": model,
                                "train_rate": train_rate,
                                "rate_condition": condition,
                                "seed_mode": seed_mode,
                                "source_seed": seed_value,
                                "tested_predictor": tested,
                                **result,
                                "independent_group_column": group_column,
                                "independent_group_count": group[group_column].nunique(),
                            }
                        )
    # Pooled rows are descriptive only and never used for inferential decisions.
    pooled = seed_mean.loc[
        ~seed_mean["model"].eq("fixed_physics")
        & seed_mean["sampling_strategy"].isin(["native", "causal_last_observation"])
    ]
    for model, group in pooled.groupby("model"):
        fitted = fit_registered_models(group)
        fitted.insert(0, "dataset_scope", "pooled_descriptive_only")
        fitted.insert(1, "model", model)
        fitted.insert(2, "train_rate", "mixed_descriptive")
        fitted.insert(3, "rate_condition", "all_primary_rate_views")
        fitted.insert(4, "seed_mode", "three_seed_mean")
        fitted.insert(5, "source_seed", "three_seed_mean")
        fitted["independent_group_column"] = "dataset_specific"
        fitted["independent_group_count"] = np.nan
        regression_rows.append(fitted)
    return pd.concat(regression_rows, ignore_index=True), pd.DataFrame(partial_rows)


def fixed_effect_analysis(
    table: pd.DataFrame, seed_mean: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    repetitions = int(config["bootstrap"]["repetitions"])
    seed = int(config["bootstrap"]["seed"])
    rows, bootstrap_rows = [], []
    for seed_mode, source in [("three_seed_mean", seed_mean), ("each_seed", table)]:
        for dataset in ("ADVIO", "PerfLoc"):
            contrast = config["fixed_effects"]["primary_contrasts"][dataset]
            native = str(contrast["native"])
            controlled = str(contrast["controlled"])
            # The fixed-effect slope uses every frozen causal last-observation
            # view available for the same physical interval.  The explicit
            # paired contrast remains native-vs-controlled (0.5 Hz for ADVIO,
            # approximately 1 Hz for PerfLoc), as preregistered.
            selected = source.loc[
                source["dataset"].eq(dataset)
                & ~source["model"].eq("fixed_physics")
                & source["sampling_strategy"].isin(
                    ["native", "causal_last_observation"]
                )
            ]
            keys = ["model", "train_rate"]
            if seed_mode == "each_seed":
                keys.append("source_seed")
            for values, group in selected.groupby(keys, dropna=False):
                values = values if isinstance(values, tuple) else (values,)
                model, train_rate = values[:2]
                source_seed = values[2] if len(values) > 2 else "three_seed_mean"
                if group["test_rate"].nunique() < 2:
                    continue
                within = within_interval_slope(group)
                base = {
                    "dataset": dataset,
                    "model": model,
                    "train_rate": train_rate,
                    "seed_mode": seed_mode,
                    "source_seed": source_seed,
                    "analysis_type": "interval_fixed_effect",
                    "rate_view_scope": "all_frozen_causal_last_observation_views",
                    **within,
                }
                rows.append(base)
                paired = paired_rate_contrast(
                    group,
                    native_label=native,
                    controlled_label=controlled,
                )
                if len(paired):
                    difference = difference_slope(paired)
                    rows.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "train_rate": train_rate,
                            "seed_mode": seed_mode,
                            "source_seed": source_seed,
                            "analysis_type": f"native_minus_{controlled}_paired_difference",
                            **difference,
                        }
                    )
                if seed_mode != "three_seed_mean":
                    continue
                group_column = _group_column(dataset)
                if group[group_column].nunique() >= 2:
                    fixed_ci = fixed_effect_cluster_ci(
                        group,
                        group_column=group_column,
                        repetitions=repetitions,
                        seed=seed,
                    )
                    bootstrap_rows.append(
                        {
                            "experiment": "B_accumulation",
                            "effect": "interval_fixed_effect_beta_event_count",
                            "dataset": dataset,
                            "model": model,
                            "train_rate": train_rate,
                            **{
                                key: value
                                for key, value in fixed_ci.items()
                                if key != "draws"
                            },
                        }
                    )
                    if len(paired):
                        paired_ci = cluster_bootstrap(
                            paired,
                            group_column=group_column,
                            statistic=lambda sample: float(
                                difference_slope(sample)["beta_delta_event_count"]
                            ),
                            repetitions=repetitions,
                            seed=seed,
                        )
                        bootstrap_rows.append(
                            {
                                "experiment": "B_accumulation",
                                "effect": "paired_delta_correction_per_delta_event",
                                "dataset": dataset,
                                "model": model,
                                "train_rate": train_rate,
                                **{
                                    key: value
                                    for key, value in paired_ci.items()
                                    if key != "draws"
                                },
                            }
                        )
    result = pd.DataFrame(rows)
    comparison_keys = ["dataset", "train_rate", "seed_mode", "source_seed", "analysis_type"]
    wide = result.loc[result["analysis_type"].eq("interval_fixed_effect")].pivot_table(
        index=comparison_keys,
        columns="model",
        values="beta_event_count",
        aggfunc="first",
    ).reset_index()
    if {"barometer_mlp_direct", "bounded_residual_rate"}.issubset(wide.columns):
        wide["beta_event_count_slope_difference_direct_minus_rate"] = (
            wide["barometer_mlp_direct"] - wide["bounded_residual_rate"]
        )
        wide["analysis_type"] = "direct_minus_rate_slope_difference"
        result = pd.concat([result, wide], ignore_index=True, sort=False)
    return result, bootstrap_rows


def leave_group_out_analysis(
    table: pd.DataFrame, seed_mean: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for seed_mode, source in [("three_seed_mean", seed_mean), ("each_seed", table)]:
        for dataset in ("ADVIO", "PerfLoc"):
            controlled = "causal_0p5hz" if dataset == "ADVIO" else "causal_1hz"
            selected = source.loc[
                source["dataset"].eq(dataset)
                & ~source["model"].eq("fixed_physics")
                & source["test_rate"].isin(["native", controlled])
                & source["sampling_strategy"].isin(["native", "causal_last_observation"])
            ]
            keys = ["model", "train_rate", "test_rate"]
            if seed_mode == "each_seed":
                keys.append("source_seed")
            group_column = _group_column(dataset)
            for values, group in selected.groupby(keys, dropna=False):
                values = values if isinstance(values, tuple) else (values,)
                if group[group_column].nunique() < 2:
                    continue
                predicted = leave_one_group_out_predictions(
                    group, group_column=group_column
                )
                event_metric = prediction_metrics(
                    predicted, "predicted_by_event_count_m"
                )
                duration_metric = prediction_metrics(
                    predicted, "predicted_by_duration_m"
                )
                predicted["dataset_scope"] = dataset
                predicted["seed_mode"] = seed_mode
                predicted["source_seed_analysis"] = (
                    values[3] if len(values) > 3 else "three_seed_mean"
                )
                for prefix, metric in (
                    ("event_predictor", event_metric),
                    ("duration_predictor", duration_metric),
                ):
                    for name, value in metric.items():
                        predicted[f"{prefix}_{name}"] = value
                rows.append(predicted)
    return pd.concat(rows, ignore_index=True)


def sensitivity_analysis(table: pd.DataFrame, seed_mean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in ("ADVIO", "PerfLoc"):
        base_dataset = seed_mean.loc[
            seed_mean["dataset"].eq(dataset)
            & ~seed_mean["model"].eq("fixed_physics")
            & seed_mean["sampling_strategy"].isin(["native", "causal_last_observation"])
        ]
        for (model, train_rate), base in base_dataset.groupby(["model", "train_rate"]):
            variants: list[tuple[str, pd.DataFrame, bool]] = [
                ("primary_anomalies_retained", base, False),
                ("anomalies_excluded", base.loc[~base["anomaly_flag"]], False),
                (
                    "top_1pct_event_count_excluded",
                    base.loc[base["event_count"].le(base["event_count"].quantile(0.99))],
                    False,
                ),
                ("huber_regression", base, True),
            ]
            for scenario, group in base.groupby("scenario_id"):
                variants.append((f"scenario_{scenario}", group, False))
            for direction, group in base.groupby(np.sign(base["delta_height_gt_m"])):
                variants.append((f"direction_{int(direction):+d}", group, False))
            for name, selected, robust in variants:
                if len(selected) < 6:
                    continue
                data = _prepared(selected)
                result = _fit(
                    data,
                    "learned_correction_sum_m",
                    ["event_count", "duration_s", "abs_delta_height_gt_m", "direction"],
                    robust=robust,
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "train_rate": train_rate,
                        "sensitivity": name,
                        "beta_event_count": result["coefficients"]["event_count"],
                        "beta_duration": result["coefficients"]["duration_s"],
                        "r2": result["r2"],
                        "n_observations": result["n_observations"],
                        "independent_group_count": selected[
                            _group_column(dataset)
                        ].nunique(),
                    }
                )
        # The frozen interval-aggregation strategy is PerfLoc auxiliary only.
        auxiliary = table.loc[
            table["dataset"].eq(dataset)
            & table["sampling_strategy"].eq("causal_interval_aggregation")
            & ~table["model"].eq("fixed_physics")
        ]
        for (model, train_rate), group in auxiliary.groupby(["model", "train_rate"]):
            if len(group) < 6:
                continue
            data = _prepared(group)
            result = _fit(
                data,
                "learned_correction_sum_m",
                ["event_count", "duration_s", "abs_delta_height_gt_m", "direction"],
            )
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "train_rate": train_rate,
                    "sensitivity": "causal_interval_aggregation_auxiliary",
                    "beta_event_count": result["coefficients"]["event_count"],
                    "beta_duration": result["coefficients"]["duration_s"],
                    "r2": result["r2"],
                    "n_observations": result["n_observations"],
                    "independent_group_count": group[_group_column(dataset)].nunique(),
                }
            )
    # Every source seed is a fixed, predeclared sensitivity.
    for (dataset, model, train_rate, source_seed), group in table.loc[
        ~table["model"].eq("fixed_physics")
        & table["sampling_strategy"].isin(["native", "causal_last_observation"])
    ].groupby(["dataset", "model", "train_rate", "source_seed"]):
        if len(group) < 6:
            continue
        data = _prepared(group)
        result = _fit(
            data,
            "learned_correction_sum_m",
            ["event_count", "duration_s", "abs_delta_height_gt_m", "direction"],
        )
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "train_rate": train_rate,
                "sensitivity": f"source_seed_{source_seed}",
                "beta_event_count": result["coefficients"]["event_count"],
                "beta_duration": result["coefficients"]["duration_s"],
                "r2": result["r2"],
                "n_observations": result["n_observations"],
                "independent_group_count": group[_group_column(dataset)].nunique(),
            }
        )
    return pd.DataFrame(rows)


def rate_penalty_sensitivity(output_root: Path) -> pd.DataFrame:
    """Predeclared leave-one/two-sequence influence audit for Experiment A."""

    penalties = pd.read_csv(
        output_root / "metrics/phase11_7_mismatch_penalties.csv"
    )
    primary = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ]
    rows = []
    for (model, direction), group in primary.groupby(["model", "direction"]):
        sequence = group.groupby("sequence_id", as_index=False)["penalty"].mean()
        groups = sorted(sequence["sequence_id"].unique())
        for first_index, first in enumerate(groups):
            kept = sequence.loc[sequence["sequence_id"].ne(first)]
            rows.append(
                {
                    "experiment": "A_rate_transfer",
                    "dataset": "ADVIO",
                    "model": model,
                    "train_rate": direction,
                    "sensitivity": "leave_one_sequence_out",
                    "excluded_groups": first,
                    "effect": float(kept["penalty"].mean()),
                    "n_observations": len(kept),
                    "independent_group_count": len(kept),
                }
            )
            for second in groups[first_index + 1 :]:
                kept = sequence.loc[~sequence["sequence_id"].isin([first, second])]
                rows.append(
                    {
                        "experiment": "A_rate_transfer",
                        "dataset": "ADVIO",
                        "model": model,
                        "train_rate": direction,
                        "sensitivity": "leave_two_sequences_out",
                        "excluded_groups": f"{first}|{second}",
                        "effect": float(kept["penalty"].mean()),
                        "n_observations": len(kept),
                        "independent_group_count": len(kept),
                    }
                )
    delta = (
        primary.dropna(subset=["delta_penalty"])
        .drop_duplicates(
            ["sequence_id", "source_seed", "direction", "metric", "tau_s"]
        )
        .groupby("sequence_id", as_index=False)["delta_penalty"]
        .mean()
    )
    groups = sorted(delta["sequence_id"].unique())
    for first_index, first in enumerate(groups):
        kept = delta.loc[delta["sequence_id"].ne(first)]
        rows.append(
            {
                "experiment": "A_rate_transfer",
                "dataset": "ADVIO",
                "model": "direct_minus_residual_rate",
                "train_rate": "combined",
                "sensitivity": "leave_one_sequence_out",
                "excluded_groups": first,
                "effect": float(kept["delta_penalty"].mean()),
                "n_observations": len(kept),
                "independent_group_count": len(kept),
            }
        )
        for second in groups[first_index + 1 :]:
            kept = delta.loc[~delta["sequence_id"].isin([first, second])]
            rows.append(
                {
                    "experiment": "A_rate_transfer",
                    "dataset": "ADVIO",
                    "model": "direct_minus_residual_rate",
                    "train_rate": "combined",
                    "sensitivity": "leave_two_sequences_out",
                    "excluded_groups": f"{first}|{second}",
                    "effect": float(kept["delta_penalty"].mean()),
                    "n_observations": len(kept),
                    "independent_group_count": len(kept),
                }
            )
    return pd.DataFrame(rows)


def regression_bootstrap(
    seed_mean: pd.DataFrame, config: dict[str, Any]
) -> list[dict[str, Any]]:
    repetitions = int(config["bootstrap"]["repetitions"])
    seed = int(config["bootstrap"]["seed"])
    rows = []
    selected = seed_mean.loc[
        ~seed_mean["model"].eq("fixed_physics")
        & seed_mean["sampling_strategy"].isin(["native", "causal_last_observation"])
    ]
    for (dataset, model, train_rate), group in selected.groupby(
        ["dataset", "model", "train_rate"]
    ):
        group_column = _group_column(dataset)
        if group[group_column].nunique() < 2:
            continue
        data = _prepared(group)
        predictors = ["event_count", "duration_s", "abs_delta_height_gt_m", "direction"]
        for predictor in ("event_count", "duration_s"):
            result = cluster_bootstrap(
                data,
                group_column=group_column,
                statistic=lambda sample, predictor=predictor: float(
                    _fit(
                        sample,
                        "learned_correction_sum_m",
                        predictors,
                    )["coefficients"][predictor]
                ),
                repetitions=repetitions,
                seed=seed,
            )
            rows.append(
                {
                    "experiment": "B_accumulation",
                    "effect": f"full_model_beta_{predictor}",
                    "dataset": dataset,
                    "model": model,
                    "train_rate": train_rate,
                    **{key: value for key, value in result.items() if key != "draws"},
                }
            )
            partial_result = cluster_bootstrap(
                data,
                group_column=group_column,
                statistic=lambda sample, predictor=predictor: float(
                    partial_r2(
                        sample,
                        response="learned_correction_sum_m",
                        predictors=predictors,
                        tested_predictor=predictor,
                    )["partial_r2"]
                ),
                repetitions=repetitions,
                seed=seed,
            )
            rows.append(
                {
                    "experiment": "B_accumulation",
                    "effect": f"partial_r2_{predictor}",
                    "dataset": dataset,
                    "model": model,
                    "train_rate": train_rate,
                    **{
                        key: value
                        for key, value in partial_result.items()
                        if key != "draws"
                    },
                }
            )
    return rows


def _decisions(
    output_root: Path,
    partial: pd.DataFrame,
    fixed: pd.DataFrame,
    loo: pd.DataFrame,
    bootstrap: pd.DataFrame,
    decision_thresholds: dict[str, Any],
) -> dict[str, Any]:
    partial_r2_advantage_min = float(
        decision_thresholds["partial_r2_event_count_direct_minus_rate_min"]
    )
    fixed_effect_rate_to_direct_max = float(
        decision_thresholds["fixed_effect_absolute_slope_rate_to_direct_max"]
    )
    stable_sensitivity_required_variants = int(
        decision_thresholds["stable_sensitivity_required_variants"]
    )
    penalties = pd.read_csv(output_root / "metrics/phase11_7_mismatch_penalties.csv")
    primary_penalty = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ]
    direct = primary_penalty.loc[primary_penalty["model"].eq("barometer_mlp_direct")]
    direction_means = direct.groupby("direction")["penalty"].mean()
    seed_positive = direct.groupby(["direction", "source_seed"])["penalty"].mean().gt(0)
    delta = primary_penalty.dropna(subset=["delta_penalty"])["delta_penalty"]
    direction_comparison = primary_penalty.pivot_table(
        index="direction", columns="model", values="penalty", aggfunc="mean"
    )
    rate_smaller_both_directions = bool(
        {"barometer_mlp_direct", "bounded_residual_rate"}.issubset(
            direction_comparison.columns
        )
        and (
            direction_comparison["barometer_mlp_direct"]
            > direction_comparison["bounded_residual_rate"]
        ).all()
    )
    a_bootstrap = bootstrap.loc[bootstrap["experiment"].eq("A_rate_transfer")]
    combined_direct = a_bootstrap.loc[
        a_bootstrap["effect"].eq("combined_direction_mismatch_penalty")
        & a_bootstrap["model"].eq("barometer_mlp_direct")
    ]
    combined_delta = a_bootstrap.loc[
        a_bootstrap["effect"].eq(
            "combined_direction_delta_penalty_direct_minus_rate"
        )
    ]
    bootstrap_support = bool(
        len(combined_direct) == 1
        and float(combined_direct.iloc[0]["ci_lower"]) > 0
        and len(combined_delta) == 1
        and float(combined_delta.iloc[0]["ci_lower"]) > 0
    )
    all_sensitivity = pd.read_csv(
        output_root / "metrics/phase11_7_sensitivity_analysis.csv"
    )
    influence = all_sensitivity.loc[
        all_sensitivity.get("experiment", "").eq("A_rate_transfer")
        if "experiment" in all_sensitivity
        else pd.Series(False, index=all_sensitivity.index)
    ]
    direct_influence = influence.loc[
        influence["model"].eq("barometer_mlp_direct")
    ]
    delta_influence = influence.loc[
        influence["model"].eq("direct_minus_residual_rate")
    ]
    not_sequence_dominated = bool(
        len(direct_influence)
        and direct_influence["effect"].gt(0).all()
        and len(delta_influence)
        and delta_influence["effect"].gt(0).all()
    )
    integrity = json.loads(
        (output_root / "audits/phase11_7_data_integrity.json").read_text()
    )
    physics_invariant = bool(
        integrity["fixed_physics_max_absolute_difference_m"]
        <= integrity["fixed_physics_tolerance_m"]
    )
    a_strong = bool(
        len(direction_means) == 2
        and direction_means.gt(0).all()
        and seed_positive.groupby("direction").sum().ge(2).all()
        and len(delta)
        and delta.mean() > 0
        and rate_smaller_both_directions
        and bootstrap_support
        and not_sequence_dominated
        and physics_invariant
    )
    a_partial = bool(direction_means.gt(0).any() or (len(delta) and delta.mean() > 0))
    experiment_a = "Strong Support" if a_strong else ("Partial Support" if a_partial else "Not Supported")

    main_partial = partial.loc[
        partial["seed_mode"].eq("three_seed_mean")
        & partial["rate_condition"].eq("all_primary_rate_views")
        & partial["tested_predictor"].eq("event_count")
    ]
    pivot_partial = main_partial.pivot_table(
        index=["dataset_scope", "train_rate"], columns="model", values="partial_r2"
    )
    partial_difference = (
        pivot_partial.get("barometer_mlp_direct", pd.Series(dtype=float))
        - pivot_partial.get("bounded_residual_rate", pd.Series(dtype=float))
    ).dropna()
    partial_advantage = bool(
        len(partial_difference)
        and partial_difference.mean() >= partial_r2_advantage_min
        and partial_difference.gt(0).all()
    )
    partial_advantage_any = bool(
        len(partial_difference) and partial_difference.gt(0).mean() >= 0.5
    )
    main_fixed = fixed.loc[
        fixed["seed_mode"].eq("three_seed_mean")
        & fixed["analysis_type"].eq("interval_fixed_effect")
    ]
    pivot_fixed = main_fixed.pivot_table(
        index=["dataset", "train_rate"], columns="model", values="beta_event_count"
    )
    direct_fixed_abs = pivot_fixed.get(
        "barometer_mlp_direct", pd.Series(dtype=float)
    ).abs()
    rate_fixed_abs = pivot_fixed.get(
        "bounded_residual_rate", pd.Series(dtype=float)
    ).abs()
    fixed_ratio_supported = (
        rate_fixed_abs <= fixed_effect_rate_to_direct_max * direct_fixed_abs
    ).dropna()
    fixed_advantage = bool(
        len(fixed_ratio_supported) and fixed_ratio_supported.all()
    )
    fixed_advantage_any = bool(
        len(fixed_ratio_supported) and fixed_ratio_supported.mean() >= 0.5
    )
    loo_main = loo.loc[loo["seed_mode"].eq("three_seed_mean")]
    loo_summary = loo_main.groupby(["dataset_scope", "model", "train_rate", "test_rate"])[
        ["event_predictor_r2", "duration_predictor_r2"]
    ].first()
    direct_loo = loo_summary.reset_index().loc[
        loo_summary.reset_index()["model"].eq("barometer_mlp_direct")
    ]
    rate_loo = loo_summary.reset_index().loc[
        loo_summary.reset_index()["model"].eq("bounded_residual_rate")
    ]
    loo_support = bool(
        len(direct_loo)
        and len(rate_loo)
        and (
            direct_loo["event_predictor_r2"]
            > direct_loo["duration_predictor_r2"]
        ).all()
        and (
            rate_loo["duration_predictor_r2"]
            >= rate_loo["event_predictor_r2"]
        ).all()
    )
    loo_partial_support = bool(
        len(direct_loo)
        and len(rate_loo)
        and (
            direct_loo["event_predictor_r2"]
            > direct_loo["duration_predictor_r2"]
        ).mean()
        >= 0.5
        and (
            rate_loo["duration_predictor_r2"]
            >= rate_loo["event_predictor_r2"]
        ).mean()
        >= 0.5
    )
    b_bootstrap = bootstrap.loc[
        bootstrap["experiment"].eq("B_accumulation")
    ]
    direct_beta_ci = b_bootstrap.loc[
        b_bootstrap["effect"].eq("full_model_beta_event_count")
        & b_bootstrap["model"].eq("barometer_mlp_direct")
    ].copy()
    direct_beta_ci["ci_excludes_zero"] = (
        direct_beta_ci["ci_lower"].gt(0) | direct_beta_ci["ci_upper"].lt(0)
    )
    direct_beta_supported_both_datasets = bool(
        set(direct_beta_ci["dataset"]) >= {"ADVIO", "PerfLoc"}
        and direct_beta_ci["ci_excludes_zero"].all()
        and np.sign(direct_beta_ci["estimate"]).nunique() == 1
    )
    fixed_ci = b_bootstrap.loc[
        b_bootstrap["effect"].eq("interval_fixed_effect_beta_event_count")
        & b_bootstrap["model"].eq("barometer_mlp_direct")
    ].copy()
    fixed_ci["ci_excludes_zero"] = (
        fixed_ci["ci_lower"].gt(0) | fixed_ci["ci_upper"].lt(0)
    )
    direct_fixed_effect_nonzero = bool(
        set(fixed_ci["dataset"]) >= {"ADVIO", "PerfLoc"}
        and fixed_ci["ci_excludes_zero"].all()
        and np.sign(fixed_ci["estimate"]).nunique() == 1
    )
    b_sensitivity = all_sensitivity.loc[
        all_sensitivity.get(
            "experiment", pd.Series(index=all_sensitivity.index, dtype=object)
        )
        .fillna("B_accumulation")
        .ne("A_rate_transfer")
    ]
    fixed_sensitivities = {
        "primary_anomalies_retained",
        "anomalies_excluded",
        "top_1pct_event_count_excluded",
        "huber_regression",
    }
    stable_sensitivity_groups = []
    for _, group in b_sensitivity.loc[
        b_sensitivity["model"].eq("barometer_mlp_direct")
        & b_sensitivity["sensitivity"].isin(fixed_sensitivities)
    ].groupby(["dataset", "train_rate"]):
        signs = np.sign(group["beta_event_count"].dropna())
        stable_sensitivity_groups.append(
            bool(
                len(signs) == stable_sensitivity_required_variants
                and signs.nunique() == 1
            )
        )
    anomaly_robust = bool(stable_sensitivity_groups and all(stable_sensitivity_groups))
    b_strong = bool(
        partial_advantage
        and fixed_advantage
        and loo_support
        and direct_beta_supported_both_datasets
        and direct_fixed_effect_nonzero
        and anomaly_robust
    )
    b_partial = bool(
        partial_advantage_any
        or fixed_advantage_any
        or loo_partial_support
        or direct_beta_ci["ci_excludes_zero"].any()
        or fixed_ci["ci_excludes_zero"].any()
    )
    experiment_b = (
        "Strong Mechanistic Support"
        if b_strong
        else ("Partial Mechanistic Support" if b_partial else "Not Supported")
    )
    if experiment_a == "Strong Support" and experiment_b == "Strong Mechanistic Support":
        joint = "A. Strong Causal and Mechanistic Support"
    elif experiment_a == "Strong Support" and experiment_b == "Partial Mechanistic Support":
        joint = "B. Strong Causal, Partial Mechanistic Support"
    elif "Not Supported" not in {experiment_a, experiment_b}:
        joint = "C. Partial Support"
    else:
        joint = "D. Not Supported"
    return {
        "experiment_a": experiment_a,
        "experiment_b": experiment_b,
        "joint_conclusion": joint,
        "decision_inputs": {
            "direct_direction_mean_penalty_tau16_rmse": direction_means.to_dict(),
            "direct_positive_seed_count_by_direction": seed_positive.groupby("direction").sum().to_dict(),
            "mean_delta_penalty_tau16_rmse": float(delta.mean()) if len(delta) else None,
            "residual_rate_penalty_smaller_both_directions": rate_smaller_both_directions,
            "combined_bootstrap_support": bootstrap_support,
            "leave_one_two_sequence_support": not_sequence_dominated,
            "fixed_physics_invariant": physics_invariant,
            "decision_thresholds": decision_thresholds,
            "mean_direct_minus_rate_partial_r2_event_count": (
                float(partial_difference.mean()) if len(partial_difference) else None
            ),
            "direct_partial_r2_advantage_all_registered_scopes": partial_advantage,
            "direct_partial_r2_advantage_majority": partial_advantage_any,
            "fixed_effect_rate_to_direct_ratio_supported_fraction": (
                float(fixed_ratio_supported.mean())
                if len(fixed_ratio_supported)
                else None
            ),
            "direct_fixed_effect_sensitivity_ratio_supported_all_scopes": fixed_advantage,
            "direct_fixed_effect_sensitivity_ratio_supported_majority": fixed_advantage_any,
            "leave_group_out_predictor_pattern": loo_support,
            "leave_group_out_predictor_pattern_majority": loo_partial_support,
            "direct_beta_event_count_ci_support_all_scopes_with_consistent_sign": direct_beta_supported_both_datasets,
            "direct_interval_fixed_effect_ci_support_all_scopes_with_consistent_sign": direct_fixed_effect_nonzero,
            "anomaly_and_top1pct_sensitivity_direction_stable": anomaly_robust,
        },
        "automatic_model_tuning_triggered": False,
        "phase12_started": False,
    }


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    config = yaml.safe_load(ANALYSIS_CONFIG.read_text())
    output_root = Path(_paths()["output_root"])
    metric_root = output_root / "metrics"
    table = pd.read_csv(
        metric_root / "phase11_7_interval_theory_table.csv",
        low_memory=False,
    )
    if not table["is_primary_nonoverlap_interval"].all():
        raise RuntimeError("primary analysis contains overlapping intervals")
    seed_mean = _seed_mean(table)
    regression, partial = regression_and_partial_r2(table, seed_mean)
    fixed, fixed_bootstrap = fixed_effect_analysis(table, seed_mean, config)
    loo = leave_group_out_analysis(table, seed_mean)
    sensitivity = pd.concat(
        [sensitivity_analysis(table, seed_mean), rate_penalty_sensitivity(output_root)],
        ignore_index=True,
        sort=False,
    )
    regression.to_csv(metric_root / "phase11_7_regression_coefficients.csv", index=False)
    partial.to_csv(metric_root / "phase11_7_partial_r2.csv", index=False)
    fixed.to_csv(metric_root / "phase11_7_interval_fixed_effects.csv", index=False)
    loo.to_csv(metric_root / "phase11_7_leave_group_out_prediction.csv", index=False)
    sensitivity.to_csv(metric_root / "phase11_7_sensitivity_analysis.csv", index=False)
    bootstrap_path = metric_root / "phase11_7_cluster_bootstrap.csv"
    existing = pd.read_csv(bootstrap_path)
    # Cross-rate inference owns the Experiment A rows.  Rebuild Experiment B
    # deterministically so resuming this script cannot duplicate bootstrap rows.
    existing = existing.loc[existing["experiment"].eq("A_rate_transfer")].copy()
    bootstrap_rows = [*fixed_bootstrap, *regression_bootstrap(seed_mean, config)]
    bootstrap = pd.concat(
        [existing, pd.DataFrame(bootstrap_rows)], ignore_index=True, sort=False
    )
    bootstrap.to_csv(bootstrap_path, index=False)
    # The inference stage creates the Experiment A portion of this shared
    # artifact; this stage deterministically extends it with Experiment B.
    # Preserve the original hash and make the final shared-artifact hash
    # explicit in the inference manifest instead of leaving stale provenance.
    inference_manifest_path = (
        output_root / "manifests/phase11_7_inference_manifest.csv"
    )
    inference_manifest = pd.read_csv(inference_manifest_path)
    shared = inference_manifest["prediction_path"].eq(str(bootstrap_path))
    if int(shared.sum()) != 1:
        raise RuntimeError("shared cluster-bootstrap inference manifest row missing")
    inference_manifest.loc[shared, "pre_analysis_prediction_sha256"] = (
        inference_manifest.loc[shared, "prediction_sha256"].iloc[0]
    )
    inference_manifest.loc[shared, "prediction_sha256"] = _sha256(bootstrap_path)
    inference_manifest.loc[shared, "prediction_rows"] = len(bootstrap)
    inference_manifest.loc[shared, "artifact_extended_by"] = (
        "phase11_7_accumulation_analysis"
    )
    inference_manifest.to_csv(inference_manifest_path, index=False)
    decisions = _decisions(
        output_root,
        partial,
        fixed,
        loo,
        bootstrap,
        config["decision_thresholds"],
    )
    (metric_root / "phase11_7_decisions.json").write_text(
        json.dumps(decisions, indent=2, sort_keys=True)
    )
    artifacts = [
        metric_root / "phase11_7_regression_coefficients.csv",
        metric_root / "phase11_7_partial_r2.csv",
        metric_root / "phase11_7_interval_fixed_effects.csv",
        metric_root / "phase11_7_leave_group_out_prediction.csv",
        metric_root / "phase11_7_cluster_bootstrap.csv",
        metric_root / "phase11_7_sensitivity_analysis.csv",
        metric_root / "phase11_7_decisions.json",
    ]
    ended = datetime.now(timezone.utc).isoformat()
    manifest_rows = []
    for artifact in artifacts:
        manifest_rows.append(
            {
                "analysis": artifact.stem,
                "command": " ".join(sys.argv),
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
                ).strip(),
                "analysis_config_sha256": _sha256(ANALYSIS_CONFIG),
                "interval_table_sha256": _sha256(
                    metric_root / "phase11_7_interval_theory_table.csv"
                ),
                "data_manifest_hash": yaml.safe_load(
                    (
                        PROJECT_ROOT
                        / "configs/experiments/phase11_7_rate_transfer.yaml"
                    ).read_text()
                )["native_reuse"]["canonical_signature_sha256"],
                "bootstrap_repetitions": config["bootstrap"]["repetitions"],
                "bootstrap_seed": config["bootstrap"]["seed"],
                "independent_units": "ADVIO_sequence_and_PerfLoc_collection_run",
                "event_level_primary_inference": False,
                "start_time_utc": started,
                "end_time_utc": ended,
                "exit_code": 0,
                "stdout_path": str(
                    output_root / "logs/phase11_7/accumulation_analysis.out"
                ),
                "stderr_path": str(
                    output_root / "logs/phase11_7/accumulation_analysis.err"
                ),
                "output_path": str(artifact),
                "output_sha256": _sha256(artifact),
            }
        )
    pd.DataFrame(manifest_rows).to_csv(
        output_root / "manifests/phase11_7_analysis_manifest.csv", index=False
    )
    print(
        json.dumps(
            {
                "regression_rows": len(regression),
                "partial_r2_rows": len(partial),
                "fixed_effect_rows": len(fixed),
                "leave_group_out_rows": len(loo),
                "sensitivity_rows": len(sensitivity),
                "cluster_bootstrap_rows": len(bootstrap),
                **decisions,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

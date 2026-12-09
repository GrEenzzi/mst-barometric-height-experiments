#!/usr/bin/env python3
"""Build the seven preregistered Phase 11.7 vector figures."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.evaluation.interval_fixed_effects import paired_rate_contrast


def _paths() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _save(fig: plt.Figure, root: Path, stem: str) -> None:
    if not fig.get_constrained_layout():
        fig.tight_layout()
    fig.savefig(root / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(root / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _seed_mean(table: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "dataset",
        "sequence_id",
        "collection_run_id",
        "interval_id",
        "model",
        "train_rate",
        "test_rate",
        "sampling_strategy",
    ]
    numeric = [
        "event_count",
        "duration_s",
        "learned_correction_sum_m",
        "delta_height_gt_m",
    ]
    return table.groupby(keys, as_index=False, dropna=False)[numeric].mean()


def main() -> int:
    output_root = Path(_paths()["output_root"])
    metrics = output_root / "metrics"
    root = output_root / "figures/phase11_7"
    root.mkdir(parents=True, exist_ok=True)
    sequence = pd.read_csv(metrics / "phase11_7_rate_transfer_sequence.csv")
    tau16 = sequence.loc[
        sequence["tau_s"].eq(16.0)
        & sequence["train_rate"].isin(["native", "causal_0p5hz"])
        & sequence["test_rate"].isin(["native", "causal_0p5hz"])
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    rates = ["native", "causal_0p5hz"]
    models = ["barometer_mlp_direct", "bounded_residual_rate"]
    model_labels = {
        "barometer_mlp_direct": "Direct residual",
        "bounded_residual_rate": "Residual-rate",
    }
    images = []
    matrices = []
    for model in models:
        matrix = np.full((2, 2), np.nan)
        selected = tau16.loc[tau16["model"].eq(model)]
        for i, train_rate in enumerate(rates):
            for j, test_rate in enumerate(rates):
                matrix[i, j] = selected.loc[
                    selected["train_rate"].eq(train_rate)
                    & selected["test_rate"].eq(test_rate),
                    "rmse_m",
                ].mean()
        matrices.append(matrix)
    vmin = min(np.nanmin(matrix) for matrix in matrices)
    vmax = max(np.nanmax(matrix) for matrix in matrices)
    for axis, model, matrix in zip(axes, models, matrices, strict=True):
        image = axis.imshow(matrix, vmin=vmin, vmax=vmax, cmap="viridis")
        images.append(image)
        axis.set_xticks(range(2), ["native", "0.5 Hz"])
        axis.set_yticks(range(2), ["native", "0.5 Hz"])
        axis.set_xlabel("Test rate")
        axis.set_ylabel("Train rate")
        axis.set_title(model_labels[model])
        for i in range(2):
            for j in range(2):
                axis.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color="white")
    fig.colorbar(images[-1], ax=axes, label=r"$\tau=16$ s RMSE (m)")
    _save(fig, root, "train_test_rate_heatmap")

    penalties = pd.read_csv(metrics / "phase11_7_mismatch_penalties.csv")
    paired = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ].pivot_table(
        index=["sequence_id", "source_seed", "direction"],
        columns="model",
        values="penalty",
        aggfunc="first",
    ).dropna()
    fig, axis = plt.subplots(figsize=(6.5, 4.2))
    x = [0, 1]
    rng = np.random.default_rng(117)
    sequence_points = paired.groupby(level=0).mean()
    for _, row in sequence_points.iterrows():
        jitter = rng.uniform(-0.035, 0.035)
        axis.plot(
            [x[0] + jitter, x[1] + jitter],
            [row[models[0]], row[models[1]]],
            color="0.65",
            alpha=0.45,
            linewidth=0.7,
        )
    bootstrap = pd.read_csv(metrics / "phase11_7_cluster_bootstrap.csv")
    combined_ci = bootstrap.loc[
        bootstrap["experiment"].eq("A_rate_transfer")
        & bootstrap["effect"].eq("combined_direction_mismatch_penalty")
        & bootstrap["model"].isin(models)
    ].set_index("model")
    for position, model, color in zip(
        x, models, ["#b2182b", "#2166ac"], strict=True
    ):
        estimate = float(combined_ci.loc[model, "estimate"])
        lower = float(combined_ci.loc[model, "ci_lower"])
        upper = float(combined_ci.loc[model, "ci_upper"])
        axis.errorbar(
            position,
            estimate,
            yerr=[[estimate - lower], [upper - estimate]],
            fmt="o",
            markersize=7,
            capsize=4,
            color=color,
            linewidth=1.4,
            zorder=3,
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x, ["Direct", "Residual-rate"])
    axis.set_ylabel("Mismatch penalty, tau=16 RMSE (m)")
    _save(fig, root, "rate_mismatch_penalty_paired")

    table = pd.read_csv(
        metrics / "phase11_7_interval_theory_table.csv",
        low_memory=False,
    )
    mean_table = _seed_mean(table.loc[~table["model"].eq("fixed_physics")])
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10, 8),
        sharex=False,
        sharey=False,
        constrained_layout=True,
    )
    for row, dataset in enumerate(["ADVIO", "PerfLoc"]):
        for column, model in enumerate(models):
            axis = axes[row, column]
            selected = mean_table.loc[
                mean_table["dataset"].eq(dataset) & mean_table["model"].eq(model)
            ]
            axis.scatter(
                selected["event_count"],
                selected["learned_correction_sum_m"],
                s=8,
                alpha=0.35,
            )
            axis.axhline(0, color="0.3", linewidth=0.6)
            axis.set_title(f"{dataset}: {model_labels[model]}")
            axis.set_xlabel("Event count")
            axis.set_ylabel("Accumulated correction (m)")
    _save(fig, root, "accumulated_correction_vs_event_count")

    partial = pd.read_csv(metrics / "phase11_7_partial_r2.csv")
    partial = partial.loc[
        partial["seed_mode"].eq("three_seed_mean")
        & partial["rate_condition"].eq("all_primary_rate_views")
    ]
    summary = partial.groupby(["model", "tested_predictor"], as_index=False)[
        "partial_r2"
    ].mean()
    fig, axis = plt.subplots(figsize=(7, 4.2))
    width = 0.35
    for index, model in enumerate(models):
        selected = summary.set_index(["model", "tested_predictor"])
        values = [
            selected.loc[(model, "event_count"), "partial_r2"],
            selected.loc[(model, "duration_s"), "partial_r2"],
        ]
        axis.bar(
            np.arange(2) + (index - 0.5) * width,
            values,
            width,
            label=model_labels[model],
        )
    axis.set_xticks(range(2), ["Event count", "Duration"])
    axis.set_ylabel(r"Partial $R^2$")
    axis.legend(fontsize=8)
    _save(fig, root, "partial_r2_comparison")

    causal = mean_table.loc[
        mean_table["dataset"].eq("ADVIO")
        & mean_table["test_rate"].isin(["native", "causal_0p5hz"])
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, model in zip(axes, models, strict=True):
        paired_frame = paired_rate_contrast(causal.loc[causal["model"].eq(model)])
        axis.scatter(
            paired_frame["delta_event_count"],
            paired_frame["delta_correction_m"],
            s=12,
            alpha=0.45,
        )
        axis.axhline(0, color="0.3", linewidth=0.6)
        axis.set_title(model_labels[model])
        axis.set_xlabel(r"$\Delta$ event count (native - 0.5 Hz)")
        axis.set_ylabel(r"$\Delta$ correction (m)")
    _save(fig, root, "within_interval_causal_contrast")

    loo = pd.read_csv(
        metrics / "phase11_7_leave_group_out_prediction.csv",
        low_memory=False,
    )
    loo = loo.loc[loo["seed_mode"].eq("three_seed_mean")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, model in zip(axes, models, strict=True):
        selected = loo.loc[loo["model"].eq(model)]
        axis.scatter(
            selected["learned_correction_sum_m"],
            selected["predicted_by_event_count_m"],
            s=8,
            alpha=0.35,
            label=r"$N\mu_{event}$",
        )
        axis.scatter(
            selected["learned_correction_sum_m"],
            selected["predicted_by_duration_m"],
            s=8,
            alpha=0.35,
            label=r"$T\mu_{rate}$",
        )
        limits = np.nanmin(selected[["learned_correction_sum_m", "predicted_by_event_count_m", "predicted_by_duration_m"]].to_numpy()), np.nanmax(selected[["learned_correction_sum_m", "predicted_by_event_count_m", "predicted_by_duration_m"]].to_numpy())
        axis.plot(limits, limits, "k--", linewidth=0.7)
        axis.set_title(model_labels[model])
        axis.set_xlabel("Observed correction (m)")
        axis.set_ylabel("Leave-group-out prediction (m)")
        axis.legend(fontsize=8)
    _save(fig, root, "leave_group_out_prediction")

    seed_effect = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ].groupby(["model", "source_seed", "direction"], as_index=False)["penalty"].mean()
    fig, axis = plt.subplots(figsize=(8, 4.2))
    positions = np.arange(seed_effect["source_seed"].nunique())
    seeds = sorted(seed_effect["source_seed"].unique())
    markers = {"native_train": "o", "0p5_train": "s"}
    colors = {models[0]: "#b2182b", models[1]: "#2166ac"}
    for model in models:
        for direction in markers:
            selected = seed_effect.loc[
                seed_effect["model"].eq(model) & seed_effect["direction"].eq(direction)
            ].set_index("source_seed").reindex(seeds)
            axis.plot(
                positions,
                selected["penalty"],
                marker=markers[direction],
                color=colors[model],
                linestyle="-" if direction == "native_train" else "--",
                label=(
                    f"{model_labels[model]}, "
                    f"{'native train' if direction == 'native_train' else '0.5 Hz train'}"
                ),
            )
    axis.axhline(0, color="black", linewidth=0.7)
    axis.set_xticks(positions, [str(seed) for seed in seeds])
    axis.set_xlabel("Source seed")
    axis.set_ylabel("Mean mismatch penalty (m)")
    axis.legend(fontsize=6, ncol=2)
    _save(fig, root, "per_seed_stability")
    print(f"wrote 14 vector files to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

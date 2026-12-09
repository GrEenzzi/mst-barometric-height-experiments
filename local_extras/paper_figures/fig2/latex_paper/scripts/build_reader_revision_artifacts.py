#!/usr/bin/env python3
"""Build reader-facing figures and tables from frozen row-level artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures_reader_revision"
TABLES = ROOT / "tables_reader_revision"
METRICS = ROOT / "phase_results" / "metrics"
PHASE12C = ROOT / "phase_results" / "phase12c"
PHASE12D = ROOT / "phase_results" / "phase12d"
READER_DATA = ROOT / "reader_revision_data"
SUBMISSION = ROOT.parent / "measurement_submission_v7_3"

INITIAL_LABELS = {
    "barometer_mlp_direct": "Initial-D",
    "bounded_residual_rate": "Initial-RQT",
}
MATCHED_LABELS = {
    "direct_unbounded": "DU",
    "direct_bounded": "DQT",
    "rate_unbounded": "RU",
    "rate_bounded": "RQT",
}
FUSION_LABELS = {
    "vio_only": "VIO-only",
    "fixed_physics_static": "Fixed physics/static",
    "historical_direct_static": "Initial-D/static",
    "factorial_du_static": "DU/static",
    "factorial_db_qt_static": "DQT/static",
    "factorial_ru_static": "RU/static",
    "factorial_rb_qt_static": "RQT/static",
    "full_static": "Full/static",
    "full_dynamic": "Full/dynamic",
    "full_shuffled": "Full/shuffled",
    "full_constant": "Full/constant",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_figure(
    fig: plt.Figure,
    name: str,
    submission_stem: str | None = None,
) -> None:
    fig.savefig(FIGURES / name, bbox_inches="tight")
    if submission_stem is not None:
        fig.savefig(SUBMISSION / f"{submission_stem}.pdf", bbox_inches="tight")
        fig.savefig(
            SUBMISSION / f"{submission_stem}.png",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)


def write_table(name: str, columns: str, header: str, rows: list[str]) -> None:
    body = [
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        header + r" \\",
        "\\midrule",
        *[row + r" \\" for row in rows],
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ]
    (TABLES / name).write_text("\n".join(body))


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.labelsize": 9.2,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )


def figure2_initial_rate_transfer() -> None:
    sequence = pd.read_csv(METRICS / "phase11_7_rate_transfer_sequence.csv")
    selected = sequence.loc[
        sequence["tau_s"].eq(16.0)
        & sequence["train_rate"].isin(["native", "causal_0p5hz"])
        & sequence["test_rate"].isin(["native", "causal_0p5hz"])
        & sequence["model"].isin(INITIAL_LABELS)
    ]
    rates = ["native", "causal_0p5hz"]
    rate_labels = ["Native", "0.5 Hz"]
    matrices: dict[str, np.ndarray] = {}
    for model in INITIAL_LABELS:
        matrix = np.empty((2, 2), dtype=float)
        for row, train in enumerate(rates):
            for column, test in enumerate(rates):
                matrix[row, column] = selected.loc[
                    selected["model"].eq(model)
                    & selected["train_rate"].eq(train)
                    & selected["test_rate"].eq(test),
                    "rmse_m",
                ].mean()
        matrices[model] = matrix

    vmin = min(float(value.min()) for value in matrices.values())
    vmax = max(float(value.max()) for value in matrices.values())
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.04, h_pad=0.025, wspace=0.08, hspace=0.02)
    image = None
    for axis, model in zip(axes, INITIAL_LABELS, strict=True):
        matrix = matrices[model]
        image = axis.pcolormesh(
            [-0.5, 0.5, 1.5],
            [-0.5, 0.5, 1.5],
            matrix,
            vmin=vmin,
            vmax=vmax,
            cmap="viridis",
            shading="flat",
            edgecolors="none",
            rasterized=False,
        )
        axis.set_xlim(-0.5, 1.5)
        axis.set_ylim(1.5, -0.5)
        axis.set_xticks(range(2), rate_labels)
        axis.set_yticks(range(2), rate_labels)
        axis.set_xlabel("Test view")
        axis.set_ylabel("Train view")
        axis.set_title(INITIAL_LABELS[model], fontweight="bold")
        for row in range(2):
            for column in range(2):
                role = "matched" if row == column else "mismatch"
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]:.3f}\n{role}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9.2,
                    fontweight="bold" if row != column else "normal",
                )
    assert image is not None
    colorbar = fig.colorbar(
        image,
        ax=axes,
        shrink=0.86,
        pad=0.035,
        aspect=24,
        label=r"$\tau = 16$ s RMSE (m)",
    )
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    save_figure(
        fig,
        "figure2_initial_rate_heatmap.pdf",
        submission_stem="fig02a_initial_rate_heatmap",
    )

    penalties = pd.read_csv(METRICS / "phase11_7_mismatch_penalties.csv")
    paired = penalties.loc[
        penalties["metric"].eq("rmse_m")
        & penalties["tau_s"].eq(16.0)
        & penalties["model"].isin(INITIAL_LABELS)
    ]
    paired = (
        paired.groupby(["sequence_id", "direction", "model"], as_index=False)["penalty"]
        .mean()
        .groupby(["sequence_id", "model"], as_index=False)["penalty"]
        .mean()
        .pivot(index="sequence_id", columns="model", values="penalty")
        .dropna()
    )
    bootstrap = pd.read_csv(METRICS / "phase11_7_cluster_bootstrap.csv")
    ci = bootstrap.loc[
        bootstrap["experiment"].eq("A_rate_transfer")
        & bootstrap["effect"].eq("combined_direction_mismatch_penalty")
        & bootstrap["model"].isin(INITIAL_LABELS)
    ].set_index("model")
    models = list(INITIAL_LABELS)
    colors = ["#B2182B", "#2166AC"]
    markers = ["o", "s"]
    fig, axis = plt.subplots(figsize=(3.55, 2.85))
    for _, row in paired.iterrows():
        axis.plot([0, 1], [row[models[0]], row[models[1]]], color="0.72", linewidth=0.7, alpha=0.55)
    for x, model, color, marker in zip(range(2), models, colors, markers, strict=True):
        estimate = float(ci.loc[model, "estimate"])
        lower = float(ci.loc[model, "ci_lower"])
        upper = float(ci.loc[model, "ci_upper"])
        axis.errorbar(
            x,
            estimate,
            yerr=[[estimate - lower], [upper - estimate]],
            fmt=marker,
            markersize=7.2,
            color=color,
            markerfacecolor="white" if model == "bounded_residual_rate" else color,
            markeredgewidth=1.4,
            capsize=4,
            linewidth=1.4,
            zorder=5,
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks([0, 1], [INITIAL_LABELS[item] for item in models])
    axis.set_ylabel(r"Mismatch penalty at $\tau=16$ s (m)")
    axis.set_title("Paired complete-sequence penalties", fontweight="bold")
    axis.grid(axis="y", alpha=0.25, linewidth=0.5)
    save_figure(fig, "figure2_initial_mismatch_penalty.pdf")


def figure3_matched_interaction() -> None:
    penalties = pd.read_csv(PHASE12C / "metrics/factorial_mismatch_penalties.csv")
    primary = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ]
    sequence_means = primary.groupby(
        ["direction", "model", "sequence_id"], as_index=False
    )["penalty"].mean()
    means = sequence_means.groupby(["direction", "model"])["penalty"].mean()
    effects = pd.read_csv(PHASE12C / "metrics/factorial_main_effects.csv")
    effects = effects.loc[effects["seed_scope"].eq("pooled_seed_mean")]
    directions = ["native_train", "0p5_train"]
    titles = ["Native-trained models", "0.5-Hz-trained models"]
    branches = [
        ("direct_unbounded", "rate_unbounded", "Unbounded", "#2F5597", "o", "-", "time_scaling_unbounded_effect"),
        ("direct_bounded", "rate_bounded", "QT", "#D97706", "s", "--", "time_scaling_bounded_effect"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.72), sharey=True)
    for axis, direction, title in zip(axes, directions, titles, strict=True):
        for direct, rate, label, color, marker, linestyle, effect_name in branches:
            y_direct = float(means.loc[(direction, direct)])
            y_rate = float(means.loc[(direction, rate)])
            axis.plot(
                [0, 1],
                [y_direct, y_rate],
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=6.5,
                markerfacecolor="white" if label == "QT" else color,
                markeredgewidth=1.3,
                linewidth=1.6,
                label=label,
            )
            row = effects.loc[
                effects["direction"].eq(direction) & effects["effect"].eq(effect_name)
            ].iloc[0]
            estimate = float(row["estimate"])
            lower = float(row["ci_lower"])
            upper = float(row["ci_upper"])
            axis.errorbar(
                1,
                y_rate,
                yerr=[[estimate - lower], [upper - estimate]],
                color=color,
                capsize=4,
                linewidth=1.2,
                fmt="none",
                zorder=4,
            )
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks([0, 1], ["Direct", "Rate"])
        axis.set_title(title, fontweight="bold")
        axis.grid(axis="y", alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("16-s mismatch penalty (m)")
    axes[1].legend(loc="lower left", frameon=False)
    fig.subplots_adjust(
        left=0.085,
        right=0.995,
        bottom=0.17,
        top=0.90,
        wspace=0.12,
    )
    save_figure(
        fig,
        "figure3_matched_interaction.pdf",
        submission_stem="fig02b_matched_ablation",
    )

    combined = effects.loc[
        effects["direction"].eq("combined")
        & effects["effect"].isin(
            ["time_scaling_marginal_effect", "bounding_marginal_effect", "interaction_effect"]
        )
    ].set_index("effect")
    keys = ["time_scaling_marginal_effect", "bounding_marginal_effect", "interaction_effect"]
    values = combined.loc[keys, "estimate"].to_numpy(float)
    errors = np.vstack(
        [
            values - combined.loc[keys, "ci_lower"].to_numpy(float),
            combined.loc[keys, "ci_upper"].to_numpy(float) - values,
        ]
    )
    fig, axis = plt.subplots(figsize=(5.5, 3.0))
    axis.errorbar(np.arange(3), values, yerr=errors, fmt="o", capsize=4, color="#2F4B7C")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(np.arange(3), ["Time composition", "Complete QT head", "Interaction"])
    axis.set_ylabel("Effect on mismatch penalty (m)\nnegative is favorable")
    axis.set_title("Two-direction marginal summary", fontweight="bold")
    axis.grid(axis="y", alpha=0.25)
    save_figure(fig, "supplement_marginal_effects.pdf")


def interval_contrasts() -> pd.DataFrame:
    use = [
        "dataset",
        "sequence_id",
        "interval_id",
        "source_seed",
        "model",
        "train_rate",
        "test_rate",
        "sampling_strategy",
        "tau_s",
        "event_count",
        "learned_correction_sum_m",
        "analysis_eligible",
    ]
    frame = pd.read_csv(
        READER_DATA / "phase11_7_interval_theory_table.csv",
        usecols=use,
        low_memory=False,
    )
    frame = frame.loc[
        frame["dataset"].eq("ADVIO")
        & frame["model"].isin(INITIAL_LABELS)
        & frame["train_rate"].isin(["native", "causal_0p5hz"])
        & frame["test_rate"].isin(["native", "causal_0p5hz"])
        & frame["sampling_strategy"].isin(["native", "causal_last_observation"])
        & frame["tau_s"].eq(16.0)
        & frame["analysis_eligible"].eq(True)
    ]
    seed_mean = frame.groupby(
        ["sequence_id", "interval_id", "model", "train_rate", "test_rate"],
        as_index=False,
    )[["event_count", "learned_correction_sum_m"]].mean()
    wide = seed_mean.pivot(
        index=["sequence_id", "interval_id", "model", "train_rate"],
        columns="test_rate",
        values=["event_count", "learned_correction_sum_m"],
    ).dropna()
    result = wide.reset_index()
    result["delta_event_count"] = (
        result[("event_count", "native")] - result[("event_count", "causal_0p5hz")]
    )
    result["delta_correction_m"] = (
        result[("learned_correction_sum_m", "native")]
        - result[("learned_correction_sum_m", "causal_0p5hz")]
    )
    result.columns = [
        column if isinstance(column, str) else column[0]
        for column in result.columns
    ]
    return result[["sequence_id", "interval_id", "model", "train_rate", "delta_event_count", "delta_correction_m"]]


def figure4_initial_diagnostics() -> None:
    partial = pd.read_csv(METRICS / "phase11_7_partial_r2.csv")
    bootstrap = pd.read_csv(METRICS / "phase11_7_cluster_bootstrap.csv")
    categories = [
        ("ADVIO\nnative train", "ADVIO", "native"),
        ("ADVIO\n0.5-Hz train", "ADVIO", "causal_0p5hz"),
        ("PerfLoc\nexternal", "PerfLoc", "native"),
    ]
    models = [
        ("barometer_mlp_direct", "Initial-D", "#2F5597", "///"),
        ("bounded_residual_rate", "Initial-RQT", "#D97706", "\\\\"),
    ]
    estimates: dict[tuple[str, str], tuple[float, float, float]] = {}
    for category, dataset, train_rate in categories:
        for model, _, _, _ in models:
            row = partial.loc[
                partial["dataset_scope"].eq(dataset)
                & partial["model"].eq(model)
                & partial["train_rate"].eq(train_rate)
                & partial["rate_condition"].eq("all_primary_rate_views")
                & partial["seed_mode"].eq("three_seed_mean")
                & partial["tested_predictor"].eq("event_count")
            ].iloc[0]
            ci = bootstrap.loc[
                bootstrap["experiment"].eq("B_accumulation")
                & bootstrap["effect"].eq("partial_r2_event_count")
                & bootstrap["model"].eq(model)
                & bootstrap["dataset"].eq(dataset)
                & bootstrap["train_rate"].eq(train_rate)
            ].iloc[0]
            estimates[(category, model)] = (
                float(row["partial_r2"]),
                float(ci["ci_lower"]),
                float(ci["ci_upper"]),
            )

    contrasts = interval_contrasts()
    group_specs = [
        ("native", "barometer_mlp_direct", "Native train\nInitial-D", "#2F5597", "o"),
        ("native", "bounded_residual_rate", "Native train\nInitial-RQT", "#D97706", "s"),
        ("causal_0p5hz", "barometer_mlp_direct", "0.5-Hz train\nInitial-D", "#2F5597", "o"),
        ("causal_0p5hz", "bounded_residual_rate", "0.5-Hz train\nInitial-RQT", "#D97706", "s"),
    ]
    distributions = [
        contrasts.loc[
            contrasts["train_rate"].eq(train) & contrasts["model"].eq(model),
            "delta_correction_m",
        ].to_numpy(float)
        for train, model, _, _, _ in group_specs
    ]
    if any(len(values) == 0 for values in distributions):
        raise RuntimeError("incomplete initial-model interval contrasts")

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(7.16, 3.15), gridspec_kw={"width_ratios": [0.9, 1.35]}
    )
    x = np.arange(len(categories), dtype=float)
    width = 0.34
    for model_index, (model, label, color, hatch) in enumerate(models):
        values, lower, upper = [], [], []
        for category, _, _ in categories:
            value, lo, hi = estimates[(category, model)]
            values.append(value)
            lower.append(value - lo)
            upper.append(hi - value)
        ax0.bar(
            x + (model_index - 0.5) * width,
            values,
            width,
            yerr=np.vstack([lower, upper]),
            capsize=3,
            color=color,
            edgecolor="black",
            linewidth=0.6,
            hatch=hatch,
            label=label,
            error_kw={"elinewidth": 0.9},
        )
    ax0.set_xticks(x, [item[0] for item in categories])
    ax0.set_ylabel(r"Event-count partial $R^2$\n(controlling for duration)")
    ax0.set_title("(a) Initial-model diagnostics", fontweight="bold")
    ax0.set_ylim(0, 0.64)
    ax0.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax0.legend(loc="upper left", frameon=False)

    box = ax1.boxplot(
        distributions,
        positions=np.arange(4),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.4},
        whiskerprops={"linewidth": 0.9},
        capprops={"linewidth": 0.9},
    )
    for patch, (_, _, _, color, _) in zip(box["boxes"], group_specs, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.22)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.1)
    rng = np.random.default_rng(1205)
    for position, (values, spec) in enumerate(zip(distributions, group_specs, strict=True)):
        color, marker = spec[3], spec[4]
        jitter = rng.uniform(-0.17, 0.17, size=len(values))
        ax1.scatter(
            position + jitter,
            values,
            s=9,
            marker=marker,
            facecolors="none" if marker == "s" else color,
            edgecolors=color,
            linewidths=0.55,
            alpha=0.40,
        )
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(np.arange(4), [item[2] for item in group_specs], rotation=16, ha="right")
    ax1.set_ylabel(r"$\Delta C_i=C_{i,\mathrm{native}}-C_{i,0.5\mathrm{Hz}}$ (m)")
    ax1.set_title("(b) Paired correction-contrast distributions", fontweight="bold")
    ax1.grid(axis="y", alpha=0.22, linewidth=0.5)
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.27, top=0.91, wspace=0.31)
    save_figure(fig, "figure4_initial_diagnostics.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), sharex=True)
    train_styles = [
        ("native", "Native-trained", "#2F5597", "o"),
        ("causal_0p5hz", "0.5-Hz-trained", "#D97706", "s"),
    ]
    for axis, model in zip(axes, INITIAL_LABELS, strict=True):
        for train, label, color, marker in train_styles:
            selected = contrasts.loc[
                contrasts["model"].eq(model) & contrasts["train_rate"].eq(train)
            ]
            jitter = np.linspace(-0.035, 0.035, len(selected))
            axis.scatter(
                selected["delta_event_count"] + jitter,
                selected["delta_correction_m"],
                s=10,
                marker=marker,
                facecolors="none" if marker == "s" else color,
                edgecolors=color,
                alpha=0.45,
                linewidths=0.6,
                label=label,
            )
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_title(INITIAL_LABELS[model], fontweight="bold")
        axis.set_xlabel(r"$\Delta N_i=N_{i,\mathrm{native}}-N_{i,0.5\mathrm{Hz}}$")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel(r"$\Delta C_i$ (m)")
    axes[1].legend(frameon=False)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.19, top=0.90, wspace=0.12)
    save_figure(fig, "supplement_delta_c_delta_n.pdf")


def figure5_perfloc_rate_sweep() -> None:
    rows = pd.read_csv(METRICS / "phase11_sampling_rate_sweep.csv")
    models = [
        ("fixed_physics", "Fixed physics", "black", "s", ":"),
        ("barometer_mlp_direct", "Initial-D", "#2F5597", "o", "-"),
        ("bounded_residual_rate", "Initial-RQT", "#D97706", "^", "--"),
    ]
    target_rates = ["0.5", "1", "2", "5", "10", "native"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95), sharey=True)
    for axis, scenario in zip(axes, ["AS4", "AS5"], strict=True):
        for model, label, color, marker, linestyle in models:
            points = []
            for target_rate in target_rates:
                strategy = "native" if target_rate == "native" else "causal_last_observation"
                selected = rows.loc[
                    rows["model"].eq(model)
                    & rows["source_fold_ensemble"].eq(True)
                    & rows["three_seed_ensemble"].eq(False)
                    & rows["group_kind"].eq("scenario")
                    & rows["scenario_id"].eq(scenario)
                    & rows["sampling_strategy"].eq(strategy)
                    & rows["target_rate_hz"].astype(str).eq(target_rate)
                ]
                if len(selected) != 3:
                    raise RuntimeError(f"unexpected rate-sweep rows: {scenario}/{model}/{target_rate}")
                points.append(
                    (
                        float(selected["event_rate_hz"].mean()),
                        float(selected["mae_m"].mean()),
                        float(selected["mae_m"].std(ddof=1)),
                        target_rate,
                    )
                )
            controlled = points[:-1]
            axis.errorbar(
                [item[0] for item in controlled],
                [item[1] for item in controlled],
                yerr=None if model == "fixed_physics" else [item[2] for item in controlled],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.35,
                markersize=4.8,
                capsize=2.2,
                elinewidth=0.8,
                label=label,
            )
            native = points[-1]
            axis.errorbar(
                [native[0]],
                [native[1]],
                yerr=None if model == "fixed_physics" else [[native[2]], [native[2]]],
                color=color,
                marker="*",
                markerfacecolor="white",
                markeredgewidth=1.25,
                linestyle="none",
                markersize=8.0,
                capsize=2.2,
                elinewidth=0.8,
                zorder=5,
            )
        axis.axvline(0.893, color="0.35", linestyle="-.", linewidth=1.0)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(f"{scenario} (two analyzed runs)", fontweight="bold")
        axis.set_xlabel("Realized pressure-event rate (Hz)")
        axis.grid(which="both", alpha=0.23, linewidth=0.5)
    axes[0].set_ylabel("Interval MAE (m, logarithmic scale)")
    axes[0].set_ylim(0.20, 7.0)
    handles, labels = axes[0].get_legend_handles_labels()
    native_handle = plt.Line2D(
        [], [], color="0.2", marker="*", markerfacecolor="white", linestyle="none", markersize=8, label="Native observation"
    )
    source_handle = plt.Line2D(
        [], [], color="0.35", linestyle="-.", linewidth=1.0, label="ADVIO median: 0.893 Hz"
    )
    fig.legend(
        handles + [native_handle, source_handle],
        labels + ["Native observation", "ADVIO source median: 0.893 Hz"],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.19, top=0.76, wspace=0.08)
    save_figure(fig, "figure5_perfloc_rate_sweep.pdf")


def trajectory_figure(sequence: str, title: str, output_name: str) -> None:
    prediction_root = PHASE12D / "predictions/fusion_repair/seed_314159"
    matches = list(prediction_root.glob(f"*/{sequence}__*.parquet"))
    paths = {path.stem.split("__", 1)[1]: path for path in matches}
    methods = [
        ("vio_only", "VIO-only", "#2F5597", "-", "o"),
        ("physics_static", "Fixed physics", "#2E7D32", "-.", "s"),
        ("rate_bounded_static", "RQT", "#C62828", "--", "^"),
        ("full_static", "Full/static", "#7B1FA2", ":", "D"),
    ]
    metrics = pd.read_csv(PHASE12D / "metrics/phase12d_fusion_seed_sequence.csv")
    metric_keys = {
        "vio_only": "vio_only",
        "physics_static": "fixed_physics_static",
        "rate_bounded_static": "factorial_rb_qt_static",
        "full_static": "full_static",
    }
    selected_metrics = metrics.loc[
        metrics["seed"].eq(314159) & metrics["sequence_id"].eq(sequence)
    ].set_index("method")
    fig, axis = plt.subplots(figsize=(4.25, 3.05))
    reference_frame: pd.DataFrame | None = None
    annotation_rows = []
    for key, label, color, linestyle, marker in methods:
        if key not in paths:
            raise FileNotFoundError(f"missing trajectory: {sequence}/{key}")
        frame = pd.read_parquet(paths[key])
        reference_frame = frame
        height = frame["fused_height_m"] - frame["fused_height_m"].iloc[0]
        markevery = max(1, len(frame) // 14)
        axis.plot(
            frame["timestamp_s"],
            height,
            label=label,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=markevery,
            markersize=3.1,
            linewidth=1.35,
        )
        ate = float(selected_metrics.loc[metric_keys[key], "vertical_ate_m"])
        annotation_rows.append(f"{label} {ate:.3f}")
    assert reference_frame is not None
    reference = (
        reference_frame["reference_height_m_evaluation_only"]
        - reference_frame["reference_height_m_evaluation_only"].iloc[0]
    )
    axis.plot(
        reference_frame["timestamp_s"],
        reference,
        color="black",
        linestyle=(0, (5, 2)),
        linewidth=1.55,
        label="Reference",
    )
    handles, labels = axis.get_legend_handles_labels()
    order = [len(handles) - 1, 0, 1, 2, 3]
    fig.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.90),
    )
    fig.text(
        0.5,
        0.745,
        "ATE (m, seed 314159): " + " | ".join(annotation_rows),
        ha="center",
        va="center",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.65", "alpha": 0.90},
    )
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Relative vertical position (m)")
    fig.suptitle(title, fontweight="bold", y=0.99)
    axis.grid(alpha=0.23, linewidth=0.5)
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.16, top=0.66)
    save_figure(fig, output_name)


def figure6_trajectories() -> None:
    trajectory_figure(
        "advio-14",
        "ADVIO-14: Largest fixed-physics improvement",
        "figure6_advio14.pdf",
    )
    trajectory_figure(
        "advio-03",
        "ADVIO-03: Largest fixed-physics degradation",
        "figure6_advio03.pdf",
    )
    trajectory_figure(
        "advio-08",
        "ADVIO-08: Median fixed-physics improvement",
        "supplement_advio08.pdf",
    )


def reader_tables() -> None:
    penalties = pd.read_csv(PHASE12C / "metrics/factorial_mismatch_penalties.csv")
    primary = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ]
    means = primary.groupby(["direction", "model"])["penalty"].mean()
    rows = []
    for direction, label in [("native_train", "Native"), ("0p5_train", "0.5 Hz")]:
        rows.append(
            f"{label} & "
            + " & ".join(
                f"{float(means.loc[(direction, model)]):.4f}"
                for model in ["direct_unbounded", "direct_bounded", "rate_unbounded", "rate_bounded"]
            )
        )
    write_table(
        "matched_penalties.tex",
        "lrrrr",
        "Train view & DU & DQT & RU & RQT",
        rows,
    )

    matrix = pd.read_csv(PHASE12C / "tables/factorial_ablation.csv")
    matrix = matrix.loc[matrix["test_rate"].isin(["native", "causal_0p5hz"])]
    rows = []
    for model in ["direct_unbounded", "direct_bounded", "rate_unbounded", "rate_bounded"]:
        for train in ["native", "causal_0p5hz"]:
            part = matrix.loc[
                matrix["model"].eq(model) & matrix["train_rate"].eq(train)
            ].set_index("test_rate")
            rows.append(
                f"{MATCHED_LABELS[model]} & {'Native' if train == 'native' else '0.5 Hz'} & "
                f"{part.loc['native', 'rmse_m']:.4f} & {part.loc['causal_0p5hz', 'rmse_m']:.4f}"
            )
    write_table(
        "matched_matrix_complete.tex",
        "llrr",
        "Model & Train view & Native RMSE & 0.5-Hz RMSE",
        rows,
    )

    quarter = pd.read_csv(PHASE12D / "metrics/phase12d_0p25hz_summary.csv")
    rows = []
    for model in ["direct_unbounded", "direct_bounded", "rate_unbounded", "rate_bounded"]:
        for train in ["native", "causal_0p5hz"]:
            item = quarter.loc[
                quarter["model"].eq(model) & quarter["train_view"].eq(train)
            ].iloc[0]
            rows.append(
                f"{MATCHED_LABELS[model]} & {'Native' if train == 'native' else '0.5 Hz'} & "
                f"{int(item.sequence_count)} & {int(item.seed_count)} & "
                f"${item.macro_sequence_rmse_m:.4f}\\pm{item.seed_macro_rmse_population_sd_m:.4f}$ & "
                f"{item.macro_sequence_mae_m:.4f}"
            )
    write_table(
        "quarter_hz.tex",
        "llrrrr",
        "Model & Train view & Sequences & Seeds & 16-s RMSE & 16-s MAE",
        rows,
    )

    summary = pd.read_csv(PHASE12D / "metrics/phase12d_fusion_summary.csv").set_index("method")
    core_order = [
        "vio_only",
        "fixed_physics_static",
        "historical_direct_static",
        "factorial_du_static",
        "factorial_db_qt_static",
        "factorial_ru_static",
        "factorial_rb_qt_static",
        "full_static",
        "full_dynamic",
    ]
    full_order = core_order + ["full_shuffled", "full_constant"]

    def fusion_rows(order: list[str]) -> list[str]:
        output = []
        for method in order:
            item = summary.loc[method]
            if method in ["vio_only", "fixed_physics_static"]:
                ate = f"{item.vertical_ate_mean_m:.4f}"
            else:
                ate = f"${item.vertical_ate_mean_m:.4f}\\pm{item.vertical_ate_seed_macro_sd_m:.4f}$"
            output.append(
                f"{FUSION_LABELS[method]} & {ate} & "
                f"{int(item.improved_vs_vio_count)}/22 & {item.delta_ate_vs_physics_m:+.4f}"
            )
        return output

    header = "Method & Vertical ATE (m) & Sequences with lower ATE than VIO & $\\Delta$ vs. physics (m)"
    write_table("fusion_core.tex", "lrrr", header, fusion_rows(core_order))
    write_table("fusion_complete.tex", "lrrr", header, fusion_rows(full_order))

    bounds = pd.read_csv(PHASE12D / "metrics/phase12d_bounds.csv")
    rows = []
    for (fold, view), group in bounds.groupby(["fold", "training_view"], sort=True):
        first = group.iloc[0]
        rows.append(
            f"{str(fold).replace('advio_outer_', 'F')} & {'Native' if view == 'native' else '0.5 Hz'} & "
            f"{int(first.r_training_event_count)} & {int(first.q_training_event_count)} & "
            f"{first.r_max:.6f} & {first.q_max:.6f} & "
            f"{'yes' if bool(first.q_max_secondary_clipping_triggered) else 'no'} & "
            f"{str(first.r_source_hash)[:8]}/{str(first.q_source_hash)[:8]}"
        )
    write_table(
        "bounds_summary.tex",
        "llrrrrll",
        "Fold & View & $N_r$ & $N_q$ & $r_{\\max}$ & $q_{\\max}$ & $q$ clip & $r/q$ source ID",
        rows,
    )

    display_map = FUSION_LABELS
    for stem in ["confirmatory", "exploratory"]:
        frame = pd.read_csv(PHASE12D / f"metrics/phase12d_{stem}_tests.csv")
        rows = []
        for item in frame.itertuples(index=False):
            comparison = f"{display_map[item.method]} $-$ {display_map[item.reference]}"
            if stem == "confirmatory":
                rows.append(
                    f"{comparison} & {item.paired_mean_difference_m:+.4f} & "
                    f"[{item.bootstrap_ci_lower_m:+.4f}, {item.bootstrap_ci_upper_m:+.4f}] & "
                    f"{item.wilcoxon_p_raw:.5f} & {item.wilcoxon_p_adjusted:.5f} & {int(item.sequence_count)}"
                )
            else:
                rows.append(
                    f"{comparison} & {item.paired_mean_difference_m:+.4f} & "
                    f"[{item.bootstrap_ci_lower_m:+.4f}, {item.bootstrap_ci_upper_m:+.4f}] & "
                    f"{item.wilcoxon_p_raw:.5f} & {int(item.sequence_count)}"
                )
        if stem == "confirmatory":
            write_table(
                "confirmatory_tests.tex",
                "lrrrrr",
                "Comparison (method $-$ reference) & Mean & 95\\% CI & Raw $p$ & Holm $p$ & $n$",
                rows,
            )
        else:
            write_table(
                "exploratory_tests.tex",
                "lrrrr",
                "Exploratory comparison & Mean & 95\\% CI & Raw $p$ & $n$",
                rows,
            )

    gates = pd.read_csv(PHASE12D / "metrics/phase12d_gate_results.csv")
    labels = {
        "barometer_mlp_direct": "Initial-D",
        "bounded_residual_rate": "Initial-RQT",
        "bounded_residual_rate_disagreement_gate": "Initial-RQT + disagreement gate",
        "bounded_residual_rate_ood_gate": "Initial-RQT + OOD gate",
        "fixed_physics": "Fixed physics",
    }
    rows = []
    for model, label in labels.items():
        item = gates.loc[gates["model"].eq(model)].iloc[0]
        rows.append(
            f"{label} & {int(item.n)} & {item.mae_m:.4f} & {item.rmse_m:.4f} & "
            f"{100 * item.fallback_rate:.2f}\\% & {item.fallback_strength:.4f}"
        )
    write_table(
        "gate_results.tex",
        "lrrrrr",
        "Method & Intervals & MAE & RMSE & Fallback & Strength",
        rows,
    )


def main() -> int:
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    set_style()
    figure2_initial_rate_transfer()
    figure3_matched_interaction()
    figure4_initial_diagnostics()
    figure5_perfloc_rate_sweep()
    figure6_trajectories()
    reader_tables()
    sources = [
        METRICS / "phase11_7_rate_transfer_sequence.csv",
        METRICS / "phase11_7_mismatch_penalties.csv",
        METRICS / "phase11_7_cluster_bootstrap.csv",
        METRICS / "phase11_7_partial_r2.csv",
        METRICS / "phase11_sampling_rate_sweep.csv",
        READER_DATA / "phase11_7_interval_theory_table.csv",
        PHASE12C / "metrics/factorial_mismatch_penalties.csv",
        PHASE12C / "metrics/factorial_main_effects.csv",
        PHASE12C / "tables/factorial_ablation.csv",
        PHASE12D / "metrics/phase12d_fusion_seed_sequence.csv",
        PHASE12D / "metrics/phase12d_fusion_summary.csv",
    ]
    manifest = {
        "source_files": [
            {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for path in sources
        ],
        "figure_files": sorted(path.name for path in FIGURES.glob("*.pdf")),
        "table_files": sorted(path.name for path in TABLES.glob("*.tex")),
        "statistics_changed": False,
        "experiments_rerun": False,
    }
    (ROOT / "reader_revision_artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

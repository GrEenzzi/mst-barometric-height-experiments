#!/usr/bin/env python3
"""Generate Phase 12D manuscript tables and figures from archived row-level data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_LABELS = {
    "direct_unbounded": "Factorial-DU",
    "direct_bounded": "Factorial-DB-QT",
    "rate_unbounded": "Factorial-RU",
    "rate_bounded": "Factorial-RB-QT",
}

EFFECT_LABELS = {
    "time_scaling_marginal_effect": "time scaling",
    "bounding_marginal_effect": "scaled-tanh head",
    "interaction_effect": "interaction",
}


def output_root() -> Path:
    values = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    return Path(values["output_root"])


def tex_escape(value: object) -> str:
    return str(value).replace("&", "\\&").replace("_", "\\_")


def write_table(path: Path, columns: str, header: str, rows: list[str]) -> None:
    path.write_text(
        "\n".join(
            [
                f"\\begin{{tabular}}{{{columns}}}",
                "\\toprule",
                header + " \\\\",
                "\\midrule",
                *[row + " \\\\" for row in rows],
                "\\bottomrule",
                "\\end{tabular}",
                "",
            ]
        )
    )


def factorial_artifacts(root: Path, phase12d: Path) -> None:
    metrics12c = root / "phase12c/metrics"
    tables12c = root / "phase12c/tables"
    metrics12d = phase12d / "metrics"
    tables12d = phase12d / "tables"
    figures12d = phase12d / "figures/manuscript"

    penalties = pd.read_csv(metrics12c / "factorial_mismatch_penalties.csv")
    effects = pd.read_csv(metrics12c / "factorial_main_effects.csv")
    renamed = effects.copy()
    renamed["effect"] = renamed["effect"].replace(
        {
            "bounding_marginal_effect": "scaled_tanh_head_marginal_effect",
            "time_scaling_bounded_effect": "time_scaling_qt_branch_effect",
            "bounding_direct_effect": "scaled_tanh_head_direct_effect",
            "bounding_rate_effect": "scaled_tanh_head_rate_effect",
        }
    )
    renamed["direction"] = renamed["direction"].replace(
        {"native_train": "native train", "0p5_train": "0.5-Hz train"}
    )
    renamed["sign_convention"] = renamed["sign_convention"].str.replace(
        "bounded minus unbounded", "QT minus unbounded", regex=False
    )
    renamed.to_csv(metrics12d / "phase12d_factorial_effects_qt.csv", index=False)

    primary = penalties.loc[
        penalties["metric"].eq("rmse_m") & penalties["tau_s"].eq(16.0)
    ]
    ordered = list(MODEL_LABELS)
    colors = ["#4C78A8", "#72B7B2", "#F58518", "#E45756"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for axis, direction, title in zip(
        axes,
        ["native_train", "0p5_train"],
        ["Native train", "0.5-Hz train"],
        strict=True,
    ):
        selected = primary.loc[primary["direction"].eq(direction)]
        means = [
            selected.loc[selected["model"].eq(model), "penalty"].mean()
            for model in ordered
        ]
        axis.bar(["DU", "D-QT", "RU", "R-QT"], means, color=colors)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("16-s mismatch penalty (m)")
    fig.tight_layout()
    fig.savefig(figures12d / "factorial_mismatch_penalty_qt.pdf")
    plt.close(fig)

    selected = effects.loc[
        effects["seed_scope"].eq("pooled_seed_mean")
        & effects["direction"].eq("combined")
    ].set_index("effect")
    effect_names = list(EFFECT_LABELS)
    rows = selected.loc[effect_names]
    values = rows["estimate"].to_numpy(float)
    errors = np.vstack(
        [values - rows["ci_lower"].to_numpy(float), rows["ci_upper"].to_numpy(float) - values]
    )
    fig, axis = plt.subplots(figsize=(6.8, 3.8))
    axis.errorbar(
        np.arange(3), values, yerr=errors, fmt="o", capsize=4, color="#2F4B7C"
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(
        np.arange(3), [EFFECT_LABELS[name] for name in effect_names]
    )
    axis.set_ylabel("effect on mismatch penalty (m)\nnegative is favorable")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures12d / "time_scaling_vs_scaled_tanh_effects.pdf")
    plt.close(fig)

    matrix = pd.read_csv(tables12c / "factorial_ablation.csv")
    matrix = matrix.loc[matrix["test_rate"].isin(["native", "causal_0p5hz"])]
    table_rows: list[str] = []
    for model in ordered:
        for train_view in ["native", "causal_0p5hz"]:
            part = matrix.loc[
                matrix["model"].eq(model) & matrix["train_rate"].eq(train_view)
            ].set_index("test_rate")
            table_rows.append(
                f"{MODEL_LABELS[model]} & "
                f"{'native' if train_view == 'native' else '0.5 Hz'} & "
                f"{part.loc['native', 'rmse_m']:.4f} & "
                f"{part.loc['causal_0p5hz', 'rmse_m']:.4f}"
            )
    write_table(
        tables12d / "factorial_ablation_qt.tex",
        "llrr",
        "Model & Train view & Native RMSE & 0.5-Hz RMSE",
        table_rows,
    )


def bounds_table(phase12d: Path) -> None:
    bounds = pd.read_csv(phase12d / "metrics/phase12d_bounds.csv")
    rows: list[str] = []
    for item in bounds.itertuples(index=False):
        fold = str(item.fold).replace("advio_outer_", "F")
        view = "native" if item.training_view == "native" else "0.5 Hz"
        source_ids = f"{str(item.r_source_hash)[:8]}/{str(item.q_source_hash)[:8]}"
        checkpoint_ids = (
            f"{str(item.direct_checkpoint_sha256)[:8]}/"
            f"{str(item.rate_checkpoint_sha256)[:8]}"
        )
        rows.append(
            f"{fold} & {view} & {int(item.seed)} & "
            f"{int(item.r_training_event_count)} & {int(item.q_training_event_count)} & "
            f"{float(item.r_max):.6f} & {float(item.q_max):.6f} & "
            f"{'yes' if bool(item.q_max_secondary_clipping_triggered) else 'no'} & "
            f"{source_ids} & {checkpoint_ids}"
        )
    write_table(
        phase12d / "tables/bounds_phase12d.tex",
        "llrrrrrlll",
        "Fold & View & Seed & $N_r$ & $N_q$ & $r_{\\max}$ & $q_{\\max}$ & $q$ clip & $r/q$ source ID & DB/RB checkpoint ID",
        rows,
    )


def quarter_hz_table(phase12d: Path) -> None:
    frame = pd.read_csv(phase12d / "metrics/phase12d_0p25hz_summary.csv")
    order = ["direct_unbounded", "direct_bounded", "rate_unbounded", "rate_bounded"]
    rows: list[str] = []
    for model in order:
        for train_view in ["native", "causal_0p5hz"]:
            item = frame.loc[
                frame["model"].eq(model) & frame["train_view"].eq(train_view)
            ].iloc[0]
            rows.append(
                f"{MODEL_LABELS[model]} & "
                f"{'native' if train_view == 'native' else '0.5 Hz'} & "
                f"{int(item.sequence_count)} & {int(item.seed_count)} & "
                f"${item.macro_sequence_rmse_m:.4f}\\pm"
                f"{item.seed_macro_rmse_population_sd_m:.4f}$ & "
                f"{item.macro_sequence_mae_m:.4f}"
            )
    write_table(
        phase12d / "tables/quarter_hz_phase12d.tex",
        "llrrrr",
        "Model & Train view & Sequences & Seeds & 16-s RMSE & 16-s MAE",
        rows,
    )


def fusion_tables(phase12d: Path) -> None:
    confirm = pd.read_csv(phase12d / "metrics/phase12d_confirmatory_tests.csv")
    rows = []
    for item in confirm.itertuples(index=False):
        rows.append(
            f"{tex_escape(item.method_display)} $-$ {tex_escape(item.reference_display)} & "
            f"{item.paired_mean_difference_m:+.4f} & "
            f"[{item.bootstrap_ci_lower_m:+.4f}, {item.bootstrap_ci_upper_m:+.4f}] & "
            f"{item.wilcoxon_p_raw:.5f} & {item.wilcoxon_p_adjusted:.5f} & "
            f"{int(item.sequence_count)}"
        )
    write_table(
        phase12d / "tables/confirmatory_tests_phase12d.tex",
        "lrrrrr",
        "Comparison (method $-$ reference) & Mean & 95\\% CI & Raw $p$ & Holm $p$ & $n$",
        rows,
    )

    exploratory = pd.read_csv(phase12d / "metrics/phase12d_exploratory_tests.csv")
    rows = []
    for item in exploratory.itertuples(index=False):
        rows.append(
            f"{tex_escape(item.method_display)} $-$ {tex_escape(item.reference_display)} & "
            f"{item.paired_mean_difference_m:+.4f} & "
            f"[{item.bootstrap_ci_lower_m:+.4f}, {item.bootstrap_ci_upper_m:+.4f}] & "
            f"{item.wilcoxon_p_raw:.5f} & {int(item.sequence_count)}"
        )
    write_table(
        phase12d / "tables/exploratory_tests_phase12d.tex",
        "lrrrr",
        "Exploratory comparison & Mean & 95\\% CI & Raw $p$ & $n$",
        rows,
    )


def gate_tables(phase12d: Path) -> None:
    results = pd.read_csv(phase12d / "metrics/phase12d_gate_results.csv")
    labels = {
        "barometer_mlp_direct": "Historical-Direct",
        "bounded_residual_rate": "Historical-Rate-QT",
        "bounded_residual_rate_disagreement_gate": "H-Rate-QT + disagreement gate",
        "bounded_residual_rate_ood_gate": "H-Rate-QT + OOD gate",
        "fixed_physics": "Fixed physics",
    }
    rows = []
    for model in labels:
        item = results.loc[results["model"].eq(model)].iloc[0]
        rows.append(
            f"{labels[model]} & {int(item.n)} & {item.mae_m:.4f} & "
            f"{item.rmse_m:.4f} & {100.0 * item.fallback_rate:.2f}\\% & "
            f"{item.fallback_strength:.4f}"
        )
    write_table(
        phase12d / "tables/gate_results_phase12d.tex",
        "lrrrrr",
        "Method & Intervals & MAE & RMSE & Fallback & Strength",
        rows,
    )

    thresholds = pd.read_csv(phase12d / "metrics/phase12d_gate_thresholds.csv")
    rows = []
    for item in thresholds.sort_values("seed").itertuples(index=False):
        rows.append(
            f"{int(item.seed)} & {item.ood_score_source_validation_q95:.6f} & "
            f"{item.source_fold_disagreement_q95_m:.6f} & "
            f"{item.uncertainty_event_sigma_q95_m:.6f} & no"
        )
    write_table(
        phase12d / "tables/gate_thresholds_phase12d.tex",
        "rrrrl",
        "Seed & OOD $q_{.95}$ & Disagreement $q_{.95}$ (m) & $\\sigma$ $q_{.95}$ (m) & Target labels",
        rows,
    )


def sparse_table(phase12d: Path) -> None:
    frame = pd.read_csv(
        phase12d / "metrics/phase12d_sparse_adaptation_device_draws.csv"
    )
    device_names = {
        "Google_Pixel_XL_google": "Pixel XL",
        "LGE_VS986_lge": "LG VS986",
        "motorola_Nexus_6_google": "Nexus 6",
        "samsung_SM_G920V_Verizon": "SM-G920V",
    }
    rows = []
    for item in frame.itertuples(index=False):
        run = str(item.collection_run_id).replace("perfloc-additional-", "")
        rows.append(
            f"{int(item.shot)} & {tex_escape(run)} & {device_names[str(item.device_id)]} & "
            f"{int(item.support_draw_count)} & {int(item.chronological_query_interval_count)} & "
            f"{item.chronological_relative_mae_change_percent:+.3f} & "
            f"[{item.all_draw_min_relative_mae_change_percent:+.3f}, "
            f"{item.all_draw_max_relative_mae_change_percent:+.3f}]"
        )
    write_table(
        phase12d / "tables/sparse_adaptation_phase12d.tex",
        "rllrrrr",
        "$K$ & Run & Device & Draws & Query $n$ & Chron. $\\Delta$MAE (\\%) & Draw range (\\%)",
        rows,
    )


def covariance_table(phase12d: Path) -> None:
    frame = pd.read_csv(phase12d / "metrics/phase12d_covariance_controls.csv")
    order = ["full_static", "full_dynamic", "full_shuffled", "full_constant"]
    labels = {
        "full_static": "Full/static",
        "full_dynamic": "Full/dynamic",
        "full_shuffled": "Full/shuffled",
        "full_constant": "Full/constant",
    }
    grouped = frame.groupby("method")["macro_vertical_ate_m"]
    base = frame.loc[frame["method"].eq("full_static")].set_index("seed")
    rows = []
    for method in order:
        selected = frame.loc[frame["method"].eq(method)].set_index("seed")
        values = selected["macro_vertical_ate_m"].to_numpy(float)
        difference = float(values.mean() - grouped.get_group("full_static").mean())
        wins = int(
            (selected["macro_vertical_ate_m"] < base["macro_vertical_ate_m"]).sum()
        )
        rows.append(
            f"{labels[method]} & 3 & ${values.mean():.4f}\\pm{values.std(ddof=0):.4f}$ & "
            f"{difference:+.4f} & {wins}/3"
        )
    write_table(
        phase12d / "tables/covariance_controls_phase12d.tex",
        "lrrrr",
        "Method & Seeds & Vertical ATE (m) & $\\Delta$ vs. static (m) & Beats static",
        rows,
    )


def trajectory_figures(root: Path, phase12d: Path) -> None:
    prediction_root = phase12d / "predictions/fusion_repair/seed_314159"
    figure_root = phase12d / "figures/manuscript"
    selections = {
        "advio-14": "ADVIO-14: Largest Fixed-Physics Fusion Improvement",
        "advio-03": "ADVIO-03: Largest Fixed-Physics Fusion Degradation",
        "advio-08": "ADVIO-08: Median Fixed-Physics Fusion Improvement",
    }
    methods = [
        ("vio_only", "VIO-only", "#4C78A8", "-"),
        ("physics_static", "Fixed physics/static", "#59A14F", "-"),
        ("rate_bounded_static", "Factorial-RB-QT/static", "#E45756", "-"),
        ("full_static", "Full/static", "#B279A2", "-"),
    ]
    for sequence, title in selections.items():
        matches = list(prediction_root.glob(f"*/{sequence}__*.parquet"))
        if not matches:
            raise FileNotFoundError(f"missing Phase 12D trajectory rows for {sequence}")
        fig, axis = plt.subplots(figsize=(8.2, 3.8))
        reference_frame: pd.DataFrame | None = None
        for method, label, color, linestyle in methods:
            path = next(
                (item for item in matches if item.name == f"{sequence}__{method}.parquet"),
                None,
            )
            if path is None:
                raise FileNotFoundError(f"missing {sequence}/{method}")
            frame = pd.read_parquet(path)
            reference_frame = frame
            height = frame["fused_height_m"] - frame["fused_height_m"].iloc[0]
            axis.plot(
                frame["timestamp_s"],
                height,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=1.3,
            )
        assert reference_frame is not None
        reference = (
            reference_frame["reference_height_m_evaluation_only"]
            - reference_frame["reference_height_m_evaluation_only"].iloc[0]
        )
        axis.plot(
            reference_frame["timestamp_s"],
            reference,
            "k--",
            label="Reference",
            linewidth=1.5,
        )
        axis.set(xlabel="Time (s)", ylabel="Relative vertical position (m)", title=title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7.5, ncol=3)
        fig.tight_layout()
        fig.savefig(
            figure_root / f"trajectory_{sequence.replace('-', '')}_phase12d.png",
            dpi=220,
        )
        plt.close(fig)


def main() -> int:
    root = output_root()
    phase12d = root / "phase12d"
    for directory in [phase12d / "metrics", phase12d / "tables", phase12d / "figures/manuscript"]:
        directory.mkdir(parents=True, exist_ok=True)
    factorial_artifacts(root, phase12d)
    bounds_table(phase12d)
    quarter_hz_table(phase12d)
    fusion_tables(phase12d)
    gate_tables(phase12d)
    sparse_table(phase12d)
    covariance_table(phase12d)
    trajectory_figures(root, phase12d)
    print(
        json.dumps(
            {
                "tables": len(list((phase12d / "tables").glob("*.tex"))),
                "manuscript_figures": len(
                    list((phase12d / "figures/manuscript").glob("*"))
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

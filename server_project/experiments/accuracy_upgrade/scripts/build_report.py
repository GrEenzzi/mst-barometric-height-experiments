#!/usr/bin/env python3
"""Build final tables, figures, and the evidence-bounded experiment report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, PROJECT_ROOT


def save(fig: plt.Figure, name: str) -> None:
    root = EXPERIMENT_ROOT / "figures"
    root.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(root / f"{name}.png", dpi=180)
    fig.savefig(root / f"{name}.pdf")
    plt.close(fig)


def main() -> int:
    final_root = EXPERIMENT_ROOT / "results/final_locked"
    required = [
        final_root / "final_run_completed.json",
        EXPERIMENT_ROOT / "accuracy_upgrade_summary.csv",
        EXPERIMENT_ROOT / "accuracy_upgrade_statistics.json",
        EXPERIMENT_ROOT / "accuracy_upgrade_per_sequence.csv",
        EXPERIMENT_ROOT / "accuracy_upgrade_per_run.csv",
        EXPERIMENT_ROOT / "accuracy_upgrade_ablation.csv",
        EXPERIMENT_ROOT / "tables/postprocessor_full_comparison.csv",
        EXPERIMENT_ROOT
        / "audit/final_lock_amendments/timestamp_fix_amendment_20260807T202506Z.json",
        EXPERIMENT_ROOT
        / "audit/ablation_oom_attempt_20260809/oom_and_retry_amendment.json",
        PROJECT_ROOT / "outputs/tables/phase11_table1_advio_height.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"report inputs missing: {missing}")
    frozen = yaml.safe_load((EXPERIMENT_ROOT / "frozen_final_config.yaml").read_text())
    statistics = json.loads((EXPERIMENT_ROOT / "accuracy_upgrade_statistics.json").read_text())
    summary = pd.read_csv(EXPERIMENT_ROOT / "accuracy_upgrade_summary.csv")
    per_sequence = pd.read_csv(EXPERIMENT_ROOT / "accuracy_upgrade_per_sequence.csv")
    per_run = pd.read_csv(EXPERIMENT_ROOT / "accuracy_upgrade_per_run.csv")
    ablation = pd.read_csv(EXPERIMENT_ROOT / "accuracy_upgrade_ablation.csv")
    screening = pd.read_csv(EXPERIMENT_ROOT / "tables/screening_validation_ranking.csv")
    focused = pd.read_csv(EXPERIMENT_ROOT / "tables/focused_validation_ranking.csv")
    safe = pd.read_csv(EXPERIMENT_ROOT / "tables/safe_fusion_validation_ranking.csv")
    screening_safe = pd.read_csv(
        EXPERIMENT_ROOT / "tables/screening_safe_baseline_ranking.csv"
    )
    postprocessors = pd.read_csv(
        EXPERIMENT_ROOT / "tables/postprocessor_full_comparison.csv"
    )
    phase11_height = pd.read_csv(
        PROJECT_ROOT / "outputs/tables/phase11_table1_advio_height.csv"
    )
    amendment = json.loads(
        (
            EXPERIMENT_ROOT
            / "audit/final_lock_amendments/timestamp_fix_amendment_20260807T202506Z.json"
        ).read_text()
    )
    ablation_amendment = json.loads(
        (
            EXPERIMENT_ROOT
            / "audit/ablation_oom_attempt_20260809/oom_and_retry_amendment.json"
        ).read_text()
    )
    rate = pd.read_csv(final_root / "rate_robustness.csv")
    fusion = pd.read_csv(final_root / "fusion_per_sequence.csv")
    perf = pd.read_csv(final_root / "perfloc_summary.csv")
    efficiency = pd.read_csv(final_root / "efficiency.csv")
    advio_predictions = pd.read_parquet(final_root / "advio_predictions_evaluated.parquet")
    perfloc_predictions = pd.read_parquet(final_root / "perfloc_predictions_evaluated.parquet")
    table_root = EXPERIMENT_ROOT / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    screening.to_csv(table_root / "table1_validation_screening.csv", index=False)
    screening_safe.to_csv(
        table_root / "table1b_screening_blend_shrinkage.csv", index=False
    )
    primary = per_sequence.loc[
        per_sequence.seed.eq("three_seed_mean_metric")
        & per_sequence.sampling_view.eq("native")
        & per_sequence.horizon.eq("16s")
    ].copy()
    final_height_rows = []
    requested_horizons = ["H=1", "H=8", "2s", "4s", "8s", "16s", "terminal"]
    ensemble_height = per_sequence.loc[
        per_sequence.seed.eq("three_seed_mean_metric")
        & per_sequence.sampling_view.eq("native")
        & per_sequence.horizon.isin(requested_horizons)
    ]
    for horizon in requested_horizons:
        values = ensemble_height.loc[ensemble_height.horizon.eq(horizon)]
        if values.empty:
            raise RuntimeError(f"final height table is missing {horizon}")
        final_height_rows.extend(
            [
                {
                    "method": "fixed_physics",
                    "horizon": horizon,
                    "sequence_count": int(values.sequence_id.nunique()),
                    "sequence_macro_rmse_m": float(values.physics_rmse_m.mean()),
                    "sequence_macro_mae_m": float(values.physics_mae_m.mean()),
                },
                {
                    "method": f"{frozen['model']}__{frozen['method']}",
                    "horizon": horizon,
                    "sequence_count": int(values.sequence_id.nunique()),
                    "sequence_macro_rmse_m": float(values.rmse_m.mean()),
                    "sequence_macro_mae_m": float(values.mae_m.mean()),
                },
            ]
        )
    final_height = pd.DataFrame(final_height_rows)
    final_height.to_csv(table_root / "table2_final_advio_height.csv", index=False)
    rate.to_csv(table_root / "table3_rate_transfer_robustness.csv", index=False)
    perf.to_csv(table_root / "table4_perfloc_zero_shot.csv", index=False)
    fusion_primary = fusion.loc[fusion.seed.eq("three_seed_mean_ate")]
    fusion_table = fusion_primary.groupby("method", as_index=False).agg(
        vertical_ate_m=("vertical_ate_m", "mean"),
        sequence_count=("sequence_id", "nunique"),
    )
    fusion_pairs = fusion_primary.pivot(
        index="sequence_id", columns="method", values="vertical_ate_m"
    )
    fusion_table["sequences_better_than_vio"] = fusion_table["method"].map(
        lambda method: int(
            np.sum(fusion_pairs[method].to_numpy(float) < fusion_pairs["vio_only"].to_numpy(float))
        )
    )
    fusion_table["delta_vs_physics_m"] = fusion_table["method"].map(
        lambda method: float(
            np.mean(fusion_pairs[method].to_numpy(float) - fusion_pairs["physics"].to_numpy(float))
        )
    )
    fusion_table.to_csv(table_root / "table5_fusion.csv", index=False)
    fusion.groupby(["seed", "method"], as_index=False).agg(
        vertical_ate_m=("vertical_ate_m", "mean"),
        sequence_count=("sequence_id", "nunique"),
    ).to_csv(table_root / "table5b_fusion_per_seed.csv", index=False)
    ablation.to_csv(table_root / "table6_ablation.csv", index=False)
    postprocessors.to_csv(
        table_root / "table6b_postprocessor_validation_comparison.csv", index=False
    )
    efficiency.groupby("seed", as_index=False).agg(
        parameter_count=("parameter_count", "first"),
        approximate_macs_per_window=("approximate_macs_per_window", "mean"),
        training_time_s=("training_time_s", "mean"),
        best_checkpoint_train_rmse_16s_m=(
            "best_checkpoint_train_rmse_16s_m",
            "mean",
        ),
        train_validation_gap_16s_m=("train_validation_gap_16s_m", "mean"),
        inference_latency_ms_per_window=("inference_latency_ms_per_window", "mean"),
        peak_gpu_memory_mb=("peak_gpu_memory_mb", "mean"),
        maximum_resident_set_mb=("maximum_resident_set_mb", "mean"),
    ).to_csv(table_root / "table7_efficiency.csv", index=False)

    fig, axis = plt.subplots(figsize=(8, 4.5))
    ordered = screening.sort_values("mean_composite_score")
    axis.barh(ordered.model, ordered.mean_composite_score)
    axis.invert_yaxis()
    axis.set(xlabel="Mean inner-validation composite score", ylabel="Candidate")
    save(fig, "validation_composite_score_ranking")

    fig, axis = plt.subplots(figsize=(6, 5))
    axis.scatter(screening.mean_rmse_16s_m, screening.mean_terminal_m, s=55)
    for row in screening.itertuples(index=False):
        axis.annotate(row.model, (row.mean_rmse_16s_m, row.mean_terminal_m), fontsize=8)
    axis.set(xlabel="Validation 16-s RMSE (m)", ylabel="Validation terminal error (m)")
    save(fig, "rmse16_vs_terminal")

    fig, axis = plt.subplots(figsize=(6, 5))
    axis.scatter(screening.mean_rmse_16s_m, screening.mean_mismatch_m, s=55)
    for row in screening.itertuples(index=False):
        axis.annotate(row.model, (row.mean_rmse_16s_m, row.mean_mismatch_m), fontsize=8)
    axis.set(xlabel="Validation 16-s RMSE (m)", ylabel="Native/0.5-Hz mismatch (m)")
    save(fig, "source_accuracy_vs_mismatch")

    historical_path = PROJECT_ROOT / "outputs/tables/phase11_table2_perfloc_zero_shot.csv"
    fig, axis = plt.subplots(figsize=(6.5, 5))
    if historical_path.is_file():
        historical = pd.read_csv(historical_path)
        historical = historical.loc[
            historical.rate.astype(str).eq("native")
            & historical.model.isin(["fixed_physics", "bounded_residual_rate"])
        ]
        for name, group in historical.groupby("model"):
            axis.scatter(group.mae_m.mean(), group.rmse_m.mean(), label=name)
    native_perf = perf.loc[perf.sampling_view.eq("native")].iloc[0]
    axis.scatter(native_perf.macro_mae_m, native_perf.macro_rmse_m, marker="*", s=140, label="accuracy upgrade")
    axis.set(xlabel="PerfLoc run-macro MAE (m)", ylabel="PerfLoc run-macro RMSE (m)")
    axis.legend()
    save(fig, "source_accuracy_vs_perfloc")

    fig, axis = plt.subplots(figsize=(6, 4.5))
    axis.bar(fusion_table.method, fusion_table.vertical_ate_m)
    axis.tick_params(axis="x", rotation=20)
    axis.set(ylabel="Vertical ATE (m)")
    save(fig, "fusion_ate_comparison")

    selected_postprocessors = postprocessors.loc[
        postprocessors.model.eq(frozen["model"])
    ].sort_values("mean_composite_score")
    fig, axis = plt.subplots(figsize=(8, 4.8))
    colors = [
        "#2c7fb8" if method == frozen["method"] else "#bdbdbd"
        for method in selected_postprocessors.method
    ]
    axis.barh(
        selected_postprocessors.method,
        selected_postprocessors.mean_composite_score,
        color=colors,
    )
    axis.invert_yaxis()
    axis.set(
        xlabel="Mean inner-validation composite score (lower is better)",
        ylabel="Postprocessor",
    )
    save(fig, "postprocessor_validation_comparison")

    perfloc_predictions["realized_gain_m"] = np.abs(
        perfloc_predictions.physics_prediction_m - perfloc_predictions.reference_m
    ) - np.abs(perfloc_predictions.prediction_m - perfloc_predictions.reference_m)
    fig, axis = plt.subplots(figsize=(6, 5))
    axis.scatter(
        perfloc_predictions.gate_strength,
        perfloc_predictions.realized_gain_m,
        s=5,
        alpha=0.2,
    )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(xlabel="Gate/blend strength", ylabel="Realized absolute-error gain (m)")
    save(fig, "gate_strength_vs_realized_gain")

    ensemble = advio_predictions.groupby(
        [
            "window_id",
            "sequence_id",
            "sampling_view",
            "event_horizon",
            "end_source_event_index",
            "reference_m",
            "physics_prediction_m",
        ],
        as_index=False,
    ).prediction_m.mean()
    h1 = ensemble.loc[
        ensemble.sampling_view.eq("native") & ensemble.event_horizon.eq(1)
    ]
    representative = (
        primary.assign(gain=primary.physics_rmse_m - primary.rmse_m)
        .sort_values("gain")
        .iloc[[0, len(primary) // 2, -1]].sequence_id.tolist()
    )
    fig, axes = plt.subplots(len(representative), 1, figsize=(8, 7), sharex=False)
    for axis, sequence in zip(np.atleast_1d(axes), representative):
        frame = h1.loc[h1.sequence_id.eq(sequence)].sort_values("end_source_event_index")
        step = np.arange(len(frame))
        axis.plot(step, np.cumsum(frame.reference_m.to_numpy(float)), label="reference")
        axis.plot(
            step,
            np.cumsum(frame.physics_prediction_m.to_numpy(float)),
            label="physics",
        )
        axis.plot(
            step,
            np.cumsum(frame.prediction_m.to_numpy(float)),
            label="candidate",
        )
        axis.set_title(sequence)
    axes[0].legend(ncol=3)
    save(fig, "representative_trajectories")

    parameter_columns = [
        name
        for name in ("scale_delta", "effective_temperature_k", "drift_rate_mps")
        if name in advio_predictions
    ]
    fig, axis = plt.subplots(figsize=(6.5, 4.5))
    if parameter_columns:
        for column in parameter_columns:
            axis.hist(advio_predictions[column].dropna(), bins=40, alpha=0.45, label=column)
        axis.legend()
        axis.set(xlabel="Predicted physical parameter", ylabel="Count")
    else:
        calibration = pd.read_csv(EXPERIMENT_ROOT / "results/dev/safe_fusion_calibration.csv")
        selected = calibration.loc[
            calibration.model.eq(frozen["model"]) & calibration.method.eq(frozen["method"])
        ]
        axis.hist(selected.coefficient.dropna(), bins=np.linspace(0, 1, 12))
        axis.set(xlabel="Validation-selected physical/learned blend", ylabel="Fold count")
        axis.text(0.02, 0.95, "Free-residual final model: no PPN parameter output", transform=axis.transAxes, va="top")
    save(fig, "physical_parameter_distributions")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    correction = advio_predictions.prediction_m - advio_predictions.physics_prediction_m
    axes[0].hist(correction, bins=60)
    axes[0].set(xlabel="Applied correction (m)", ylabel="Count")
    for sequence, frame in h1.groupby("sequence_id"):
        frame = frame.sort_values("end_source_event_index")
        cumulative = np.cumsum(
            (frame.prediction_m - frame.physics_prediction_m).to_numpy(float)
        )
        axes[1].plot(np.arange(len(frame)), cumulative, alpha=0.5)
    axes[1].set(xlabel="H=1 step", ylabel="Cumulative correction (m)")
    save(fig, "correction_magnitude_and_drift")

    fig, axis = plt.subplots(figsize=(7, 4.5))
    for fold in range(5):
        path = EXPERIMENT_ROOT / (
            f"checkpoints/{frozen['checkpoint_stage']}/{frozen['model']}/advio_outer_{fold}"
            f"/seed_{frozen['seeds'][0]}/{frozen['loss_set']}/training_history.csv"
        )
        history = pd.read_csv(path)
        axis.plot(history.epoch, history.rmse_16s_m, label=f"fold {fold}")
    axis.set(xlabel="Epoch", ylabel="Inner-validation 16-s RMSE (m)")
    axis.legend(ncol=2)
    save(fig, "train_validation_curves")

    tier = statistics["tier"]
    seed_stats = statistics["seed_16s_rmse"]
    fusion_seed_stats = statistics["seed_fusion_ate"]
    final_values = dict(zip(summary.metric, summary.value))
    failures = screening.sort_values("mean_composite_score", ascending=False).head(3).model.tolist()
    height_inference = statistics["height_vs_physics"]
    fusion_physics_inference = statistics["fusion_vs_physics"]
    fusion_vio_inference = statistics["fusion_vs_vio"]
    worst_height = primary.assign(
        delta_rmse_m=primary.rmse_m - primary.physics_rmse_m
    ).sort_values("delta_rmse_m", ascending=False).iloc[0]
    fusion_failures = fusion_pairs.assign(
        candidate_minus_physics=fusion_pairs["candidate"] - fusion_pairs["physics"]
    ).sort_values("candidate_minus_physics", ascending=False)
    worst_fusion_sequence = str(fusion_failures.index[0])
    worst_fusion_delta = float(fusion_failures.iloc[0]["candidate_minus_physics"])
    native_runs = per_run.loc[per_run.sampling_view.eq("native")]
    worst_run = native_runs.sort_values("mae_m", ascending=False).iloc[0]
    selected_anchor = postprocessors.loc[
        postprocessors.model.eq(frozen["model"])
        & postprocessors.method.eq(frozen["method"])
    ].iloc[0]
    global_blend = postprocessors.loc[
        postprocessors.model.eq(frozen["model"])
        & postprocessors.method.eq("global_blend")
    ].iloc[0]
    anchor_composite_gain = float(
        global_blend.mean_composite_score - selected_anchor.mean_composite_score
    )
    anchor_parameters = []
    for fold_name, fold_values in frozen["fold_calibration"].items():
        values = fold_values["physics_anchor"]
        tau = values["tau_seconds"]
        tau_text = "inf" if np.isinf(float(tau)) else f"{float(tau):g} s"
        anchor_parameters.append(
            f"{fold_name.replace('advio_outer_', 'fold ')}: "
            f"beta={float(values['beta']):g}, tau={tau_text}, "
            f"Dmax={float(values['max_deviation_m']):g} m"
        )
    anchor_parameter_text = "; ".join(anchor_parameters)
    full_ablation = ablation.loc[
        ablation.ablation.eq("full_selected_configuration_matched_budget")
    ].iloc[0]
    mechanism = ablation.loc[
        ablation.ablation.isin(
            [
                "no_rate_augmentation",
                "no_long_horizon_loss",
                "no_terminal_loss",
                "no_physics_deviation",
                "remove_imu",
            ]
        )
    ].copy()
    mechanism["score_degradation"] = (
        mechanism.mean_composite_score - float(full_ablation.mean_composite_score)
    )
    dominant_mechanism = mechanism.sort_values(
        "score_degradation", ascending=False
    ).iloc[0]
    matched_budget_score = float(full_ablation.mean_composite_score)
    ablation_by_name = ablation.set_index("ablation")
    no_rate_row = ablation_by_name.loc["no_rate_augmentation"]
    no_long_row = ablation_by_name.loc["no_long_horizon_loss"]
    no_terminal_row = ablation_by_name.loc["no_terminal_loss"]
    no_physics_row = ablation_by_name.loc["no_physics_deviation"]
    no_imu_row = ablation_by_name.loc["remove_imu"]
    medium_row = ablation_by_name.loc["medium_capacity"]
    small_reference = ablation_by_name.loc["small_capacity_screening_reference"]
    phase11_best = phase11_height.loc[
        ~phase11_height.method.eq("fixed_physics")
    ].sort_values("tau16_rmse_m_mean").iloc[0]
    screening_w_e2e = screening.loc[screening.model.eq("w_e2e")].iloc[0]
    screening_free = screening.loc[
        screening.family.isin(["wr_mlp", "wr_tcn", "wr_gru"])
    ].sort_values("mean_composite_score").iloc[0]
    screening_ppn = screening.loc[screening.model.eq("ppn_affine")].iloc[0]
    best_first_stage = screening.sort_values("mean_rmse_16s_m").iloc[0]
    mode_moe_status = (
        f"not triggered because {best_first_stage.model} achieved "
        f"{best_first_stage.mean_rmse_16s_m:.4f} m versus its "
        f"{best_first_stage.mean_physics_rmse_16s_m:.4f}-m physics reference"
        if best_first_stage.mean_rmse_16s_m
        < best_first_stage.mean_physics_rmse_16s_m
        else "triggered; see the retained Mode-MoE development artifacts"
    )
    report = f"""# Accuracy Upgrade Final Report

## Protocol and locked choice

The experiment completed with one metric-bearing locked outer evaluation. The selected source-only configuration was `{frozen['model']}` with `{frozen['method']}`, loss set `{frozen['loss_set']}`, and seeds {frozen['seeds']}. The frozen configuration SHA-256 is `{json.loads((final_root / 'final_run_completed.json').read_text())['config_sha256']}`. Development used complete-sequence inner validation only; the valid final run wrote ADVIO and PerfLoc target-blind predictions before loading their separate label files.

The physical anchor operates only on chronologically composable, non-overlapping increments. For learned-minus-physics residual r_k, it updates a cumulative correction state as D_tilde_k = exp(-dt_k/tau) D_(k-1) + beta r_k, hard-clips the state to +/-Dmax, and applies only the state difference D_k-D_(k-1) to the physical increment. Thus cumulative learned compensation cannot leave the validation-selected physical corridor. Foldwise settings were: {anchor_parameter_text}. All beta/tau/Dmax values came from the corresponding inner-validation fold; outer ADVIO labels, PerfLoc labels, and final fusion results were not used.

The bounded anchor achieved validation composite {selected_anchor.mean_composite_score:.4f}, improving on the prior GlobalBlend winner ({global_blend.mean_composite_score:.4f}) by {anchor_composite_gain:.4f} while satisfying all five hard-constraint folds. This comparison is reported in `tables/table6b_postprocessor_validation_comparison.csv`.

The optional Mode-MoE branch was {mode_moe_status}. This decision was made from first-stage inner-validation height accuracy before final evaluation.

## Confirmatory result

- ADVIO 16-s sequence-macro RMSE: {final_values['16s_sequence_macro_rmse_m']:.4f} m (target baseline 0.4219 m).
- ADVIO terminal sequence-macro absolute error: {final_values['terminal_sequence_macro_mae_m']:.4f} m (target baseline 0.6245 m).
- 22-sequence vertical fusion ATE: {final_values['fusion_22_sequence_ate_m']:.4f} m (target baseline 0.7763 m).
- PerfLoc native interval-pooled MAE: {final_values['native_interval_pooled_mae_m']:.4f} m (target baseline 0.2679 m).
- PerfLoc native four-run macro MAE: {final_values['native_four_run_macro_mae_m']:.4f} m (target baseline 0.2608 m).
- Final preregistered success level: **Tier {tier}**.

This is a mixed result, not a general victory over fixed physics. The candidate improved the ADVIO 16-s sequence-macro error and its paired bootstrap interval excluded zero, but the raw Wilcoxon p-value ({height_inference['wilcoxon_pvalue']:.4f}) and Holm-adjusted p-value ({statistics['holm_adjusted_p'][0]:.4f}) did not cross 0.05. PerfLoc interval-pooled MAE improved slightly, while terminal error, fusion ATE, and especially PerfLoc equal-run macro MAE regressed. It therefore remains Tier {tier} and should not replace the physical baseline as a universally safer estimator.

The paired complete-sequence 16-s difference (candidate minus physics) was {height_inference['mean_difference']:+.4f} m with 95% bootstrap CI [{height_inference['bootstrap_ci_low']:+.4f}, {height_inference['bootstrap_ci_high']:+.4f}], raw Wilcoxon p={height_inference['wilcoxon_pvalue']:.6g}, and matched rank-biserial effect {height_inference['rank_biserial']:+.4f}. Fusion candidate-minus-physics was {fusion_physics_inference['mean_difference']:+.4f} m, CI [{fusion_physics_inference['bootstrap_ci_low']:+.4f}, {fusion_physics_inference['bootstrap_ci_high']:+.4f}], p={fusion_physics_inference['wilcoxon_pvalue']:.6g}; candidate-minus-VIO was {fusion_vio_inference['mean_difference']:+.4f} m, CI [{fusion_vio_inference['bootstrap_ci_low']:+.4f}, {fusion_vio_inference['bootstrap_ci_high']:+.4f}], p={fusion_vio_inference['wilcoxon_pvalue']:.6g}. Holm-adjusted p-values for the fixed three-test family are {statistics['holm_adjusted_p']}.

The 16-s seed mean was {seed_stats['mean']:.4f} m, median {seed_stats['median']:.4f} m, best {seed_stats['best']:.4f} m, and worst {seed_stats['worst']:.4f} m. Population SD (ddof=0) was {seed_stats['population_sd_ddof0']:.4f} m; sample SD (ddof=1) was {seed_stats['sample_sd_ddof1']:.4f} m.

Fusion ATE across the three seeds had mean {fusion_seed_stats['mean']:.4f} m, median {fusion_seed_stats['median']:.4f} m, best {fusion_seed_stats['best']:.4f} m, worst {fusion_seed_stats['worst']:.4f} m, population SD {fusion_seed_stats['population_sd_ddof0']:.4f} m, and sample SD {fusion_seed_stats['sample_sd_ddof1']:.4f} m.

## Required questions

1. **Fixed-time windows versus event outputs.** They were comparable, not uniformly better. The best Phase 11 learned row (`{phase11_best.method}`) had 16-s RMSE {phase11_best.tau16_rmse_m_mean:.4f} m and terminal error {phase11_best.terminal_abs_m_mean:.4f} m; the locked fixed-window anchor had {final_values['16s_sequence_macro_rmse_m']:.4f} m and {final_values['terminal_sequence_macro_mae_m']:.4f} m. The new method was {final_values['16s_sequence_macro_rmse_m'] - float(phase11_best.tau16_rmse_m_mean):+.4f} m on 16-s RMSE and {final_values['terminal_sequence_macro_mae_m'] - float(phase11_best.terminal_abs_m_mean):+.4f} m on terminal error. Protocol differences prevent treating this historical comparison as a randomized causal ablation.
2. **Window residual versus end-to-end.** The best free window-residual screening model (`{screening_free.model}`) beat W-E2E: composite {screening_free.mean_composite_score:.4f} versus {screening_w_e2e.mean_composite_score:.4f}, and 16-s RMSE {screening_free.mean_rmse_16s_m:.4f} m versus {screening_w_e2e.mean_rmse_16s_m:.4f} m. W-E2E remains fully reported.
3. **Physics parameters versus free residual.** PPN-Affine beat the best free-residual screening family: composite {screening_ppn.mean_composite_score:.4f} versus {screening_free.mean_composite_score:.4f}, with {int(screening_ppn.eligible_fold_count)} versus {int(screening_free.eligible_fold_count)} eligible folds. This supports constrained parameter learning on source validation; it is not evidence of universal cross-domain superiority.
4. **Rate augmentation and consistency.** Removing rate augmentation worsened matched-budget composite from {matched_budget_score:.4f} to {no_rate_row.mean_composite_score:.4f}. The locked L0 consistency weight was already zero, so `no_consistency_loss` is explicitly labeled as the matching-budget reference rather than falsely presented as an independent removal. Final 0.5/0.25-Hz penalties are in Table 3.
5. **Long/terminal supervision.** Removing long-horizon supervision worsened matched-budget composite by {float(no_long_row.mean_composite_score) - matched_budget_score:+.4f}; removing terminal supervision worsened it by {float(no_terminal_row.mean_composite_score) - matched_budget_score:+.4f}. Terminal supervision was the stronger supported training-loss contribution.
6. **Capacity.** The medium WR-TCN scored {medium_row.mean_composite_score:.4f} with {int(medium_row.eligible_fold_count)}/5 eligible folds. The retained small screening reference scored {small_reference.mean_composite_score:.4f} with {int(small_reference.eligible_fold_count)}/5, but budgets/heads differ, so this is not a clean width-only causal contrast. Neither result beat the matched PPN reference ({matched_budget_score:.4f}); expansion is not recommended.
7. **IMU gain.** Removing IMU changed matched-budget composite from {matched_budget_score:.4f} to {no_imu_row.mean_composite_score:.4f} (improvement {matched_budget_score - float(no_imu_row.mean_composite_score):+.4f}). Thus these ablations do not support a stable IMU gain. `remove_imu` and `pressure_only` share one execution because pressure and IMU are the only two learned modalities. Removing physics-deviation regularization also improved composite to {no_physics_row.mean_composite_score:.4f}, so that regularizer is not a supported gain in this reduced-budget analysis.
8. **GlobalBlend, SafeGate, and the physical anchor.** Raw learned, GlobalBlend, shrinkage, cross-fitted SafeGate, leaky/full anchors, and the bounded anchor are retained in Tables 6 and 6b. The bounded anchor won on source-only validation ({selected_anchor.mean_composite_score:.4f} versus {global_blend.mean_composite_score:.4f} for GlobalBlend) and was frozen before outer labels.
9. **ADVIO height improvement.** Yes for 16-s RMSE: {final_values['16s_sequence_macro_rmse_m']:.4f} m versus 0.4219 m, with mean paired difference {height_inference['mean_difference']:+.4f} m and CI [{height_inference['bootstrap_ci_low']:+.4f}, {height_inference['bootstrap_ci_high']:+.4f}]. However terminal error worsened to {final_values['terminal_sequence_macro_mae_m']:.4f} m versus 0.6245 m.
10. **Fusion improvement.** No versus fixed physics: ATE was {final_values['fusion_22_sequence_ate_m']:.4f} m versus 0.7763 m and the paired CI crossed zero. It remained clearly better than VIO-only, with mean paired difference {fusion_vio_inference['mean_difference']:+.4f} m and a fully negative CI.
11. **PerfLoc preservation.** Interval-pooled MAE was slightly better ({final_values['native_interval_pooled_mae_m']:.4f} m versus 0.2679 m), but the primary equal-run macro MAE was materially worse ({final_values['native_four_run_macro_mae_m']:.4f} m versus 0.2608 m). Four per-run rows are primary; the 388 intervals are not treated as independent experiments.
12. **Tier.** The locked result is Tier {tier}; thresholds were not revised.
13. **Main source of improvement.** At the final postprocessing stage, the bounded cumulative physical anchor improved validation composite over GlobalBlend by {anchor_composite_gain:.4f}; this is the clearest supported safety/selection gain. Within the matched 20-epoch/one-seed training ablations, the largest validation degradation relative to `full_selected_configuration_matched_budget` was `{dominant_mechanism.ablation}` ({dominant_mechanism.score_degradation:+.4f} composite-score units). A negative degradation would mean none of the tested removals supported a positive contribution.
14. **Failures.** The worst screening families were {', '.join(failures)}. They remain in the ranking and are not deleted; failure is interpreted through source accuracy, mismatch, terminal, fusion, and capacity rather than best-seed cherry-picking.
15. **Publication recommendation.** The Tier {tier} result supports a source-domain accuracy/safety analysis or follow-up paper, but not replacement of the current physical baseline in the main paper's general cross-domain or fusion claim. If integrated, it must be labeled exploratory and must retain the terminal, fusion, and run-macro regressions.

## Statistical and leakage audit

The independent ADVIO unit is a complete sequence; fusion uses 22 sequences. PerfLoc uses four collection runs. Confirmatory Holm adjustment covers height versus physics, fusion versus physics, and fusion versus VIO-only. All three seeds, including the worst seed, are reported. No final result was used to refit a model, coefficient, gate, anchor, normalizer, or threshold. The metric-bearing final run ordinal is one, and `results/final_locked` refuses overwrite.

Before that valid run, the first final command failed during PerfLoc cache construction because millisecond-resolution application timestamps collided. It produced no ADVIO, PerfLoc, or fusion performance metric. The technical amendment restored the already-existing high-resolution `sensor_timestamp_local_s` event clock and changed no model, loss, checkpoint, beta, Dmax, validation score, fusion calibration, or reference-label-dependent choice. Amendment hashes and the archived failed attempt are retained under `audit/final_lock_amendments/`; its recorded outcome is `{amendment['final_attempt_1_outcome']}`.

The first three-worker ablation attempt was separately killed by the server's {ablation_amendment['foreground_diagnosis']['container_memory_limit_bytes'] / (1024 ** 3):.0f}-GiB cgroup (foreground exit {ablation_amendment['foreground_diagnosis']['exit_code']}). Partial artifacts and the pre-retry manifest were archived. The retry changed only in-memory row storage and, for PPN losses with exactly zero consistency weight, omitted the mathematically unused second view/forward pass. Compact-row batches and zero-consistency PPN gradients passed exact equivalence checks. The retry used one worker, never loaded outer/PerfLoc labels, and did not modify or rerun `final_locked`.

The worst 16-s sequence case was `{worst_height.sequence_id}` with candidate-minus-physics RMSE {worst_height.delta_rmse_m:+.4f} m. The worst fusion regression was `{worst_fusion_sequence}` at {worst_fusion_delta:+.4f} m. The highest-error native PerfLoc run was `{worst_run.collection_run_id}` with MAE {worst_run.mae_m:.4f} m. These cases are retained in the machine-readable per-sequence/per-run files and representative plots.

## Artifacts

Tables 1--7 plus the postprocessor comparison are under `tables/`; the ten requested figures plus the anchor comparison are under `figures/`. Per-sequence, per-run, ablation, raw statistics, blind predictions, evaluated predictions, fusion pairs, terminal details, rate robustness, efficiency, logs, checkpoint provenance, technical amendments, and failure manifests remain machine-readable in this experiment directory.
"""
    (EXPERIMENT_ROOT / "accuracy_upgrade_report.md").write_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

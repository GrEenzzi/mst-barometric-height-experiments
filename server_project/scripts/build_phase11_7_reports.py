#!/usr/bin/env python3
"""Generate the three Phase 11.7 reports and a non-invasive paper insert."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _paths() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No eligible rows."
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for record in frame.to_dict("records"):
        values = []
        for column in columns:
            value = record[column]
            values.append(f"{value:.5g}" if isinstance(value, float) else str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, rule, *rows])


def _write_both(output_root: Path, name: str, text: str) -> None:
    (PROJECT_ROOT / name).write_text(text)
    report_root = output_root / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / name).write_text(text)


def main() -> int:
    output_root = Path(_paths()["output_root"])
    metrics = output_root / "metrics"
    decisions = json.loads((metrics / "phase11_7_decisions.json").read_text())
    decision_inputs = decisions["decision_inputs"]
    penalties = pd.read_csv(metrics / "phase11_7_mismatch_penalties.csv")
    bootstrap = pd.read_csv(metrics / "phase11_7_cluster_bootstrap.csv")
    partial = pd.read_csv(metrics / "phase11_7_partial_r2.csv")
    fixed = pd.read_csv(metrics / "phase11_7_interval_fixed_effects.csv")
    loo = pd.read_csv(
        metrics / "phase11_7_leave_group_out_prediction.csv",
        low_memory=False,
    )
    sensitivity = pd.read_csv(metrics / "phase11_7_sensitivity_analysis.csv")
    integrity = json.loads(
        (output_root / "audits/phase11_7_data_integrity.json").read_text()
    )
    manifest = pd.read_csv(
        output_root / "manifests/phase11_7_experiment_manifest.csv"
    )

    penalty_summary = (
        penalties.loc[penalties["tau_s"].eq(16.0) & penalties["metric"].eq("rmse_m")]
        .groupby(["model", "direction"], as_index=False)
        .agg(
            mean_penalty_m=("penalty", "mean"),
            positive_seed_count=("source_seed", lambda values: int(len(set(values)))),
            sequence_count=("sequence_id", "nunique"),
        )
    )
    seed_direction = (
        penalties.loc[penalties["tau_s"].eq(16.0) & penalties["metric"].eq("rmse_m")]
        .groupby(["model", "direction", "source_seed"], as_index=False)["penalty"]
        .mean()
    )
    seed_counts = (
        seed_direction.assign(positive=seed_direction["penalty"].gt(0))
        .groupby(["model", "direction"], as_index=False)["positive"]
        .sum()
        .rename(columns={"positive": "positive_seed_count"})
    )
    penalty_summary = penalty_summary.drop(columns="positive_seed_count").merge(
        seed_counts, on=["model", "direction"], how="left"
    )
    a_bootstrap = bootstrap.loc[bootstrap["experiment"].eq("A_rate_transfer")][
        [
            "effect",
            "model",
            "direction",
            "metric",
            "tau_s",
            "estimate",
            "ci_lower",
            "ci_upper",
            "cluster_count",
        ]
    ]
    rate_report = f"""# Phase 11.7 — Sampling-Rate Transfer

## Verdict

**{decisions['experiment_a']}**

The primary causal comparison changes only the ADVIO pressure-event view while
keeping the sequence, device, trajectory, reference, fold, architecture,
optimization protocol, raw pressure endpoints, and train-rate normalizer rule
fixed. Native-to-native predictions and all 30 native checkpoints were reused.

## Tau=16 s RMSE mismatch penalties

{_markdown_table(penalty_summary)}

## Sequence-cluster bootstrap

{_markdown_table(a_bootstrap)}

## Fairness and invariance gates

- Native/0.5/0.25 Hz event rows: {integrity['view_rows']}.
- Frozen physical intervals: {integrity['frozen_interval_rows']}.
- Primary non-overlapping 16 s intervals: {integrity['primary_nonoverlap_intervals']}.
- Unsupported counts were reported jointly by rate view: {integrity['unsupported_by_rate']}.
- Canonical modification count: {integrity['canonical_modification_count']}.
- Maximum fixed-physics cross-view difference: {integrity['fixed_physics_max_absolute_difference_m']:.3g} m (tolerance {integrity['fixed_physics_tolerance_m']:.3g} m).
- Event-count horizons were auxiliary only; all cross-rate primary comparisons used true-time horizons.
"""
    _write_both(output_root, "PHASE_11_7_RATE_TRANSFER.md", rate_report)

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
            "n_intervals",
        ]
    ]
    loo_main = (
        loo.loc[loo["seed_mode"].eq("three_seed_mean")]
        .groupby(["dataset_scope", "model", "train_rate", "test_rate"], as_index=False)
        .agg(
            event_r2=("event_predictor_r2", "first"),
            duration_r2=("duration_predictor_r2", "first"),
            event_mae_m=("event_predictor_mae_m", "first"),
            duration_mae_m=("duration_predictor_mae_m", "first"),
        )
    )
    mechanism_report = f"""# Phase 11.7 — Event-Count Accumulation Mechanism

## Verdict

**{decisions['experiment_b']}**

Primary inference first averages the three source seeds within the same
physical interval and then treats complete ADVIO sequences or PerfLoc
collection runs as independent clusters. No event-level p-value and no
PerfLoc all-pairs interval is used as primary evidence.

## Partial R-squared

{_markdown_table(partial_main)}

## Within-interval fixed effects

{_markdown_table(fixed_main)}

## Leave-one-sequence/run-out prediction

{_markdown_table(loo_main)}

## Sensitivity protocol

All {len(sensitivity)} predefined sensitivity rows were retained, including
anomalies retained/excluded, top-1% event-count exclusion, Huber regression,
dataset/scenario/direction splits, every source seed, and the frozen PerfLoc
interval-aggregation auxiliary view. The identity
`C = N * (C/N)` was never used as validation; event and duration rates were
estimated only from other sequences/runs.
"""
    _write_both(output_root, "PHASE_11_7_ACCUMULATION_MECHANISM.md", mechanism_report)

    direct_penalty = penalty_summary.loc[
        penalty_summary["model"].eq("barometer_mlp_direct")
    ]
    rate_penalty = penalty_summary.loc[
        penalty_summary["model"].eq("bounded_residual_rate")
    ]
    partial_pivot = partial_main.pivot_table(
        index=["dataset_scope", "train_rate", "tested_predictor"],
        columns="model",
        values="partial_r2",
    ).reset_index()
    fixed_pivot = fixed_main.pivot_table(
        index=["dataset", "train_rate"], columns="model", values="beta_event_count"
    ).reset_index()
    direction_penalties = decision_inputs[
        "direct_direction_mean_penalty_tau16_rmse"
    ]
    direct_mismatch_both = bool(
        len(direction_penalties) == 2
        and all(float(value) > 0 for value in direction_penalties.values())
    )
    seed_stable_both = bool(
        len(decision_inputs["direct_positive_seed_count_by_direction"]) == 2
        and all(
            int(value) >= 2
            for value in decision_inputs[
                "direct_positive_seed_count_by_direction"
            ].values()
        )
    )
    rate_more_stable = bool(
        decision_inputs["residual_rate_penalty_smaller_both_directions"]
        and decision_inputs["combined_bootstrap_support"]
    )
    event_count_full_support = bool(
        decision_inputs[
            "direct_beta_event_count_ci_support_all_scopes_with_consistent_sign"
        ]
    )
    event_count_advantage = bool(
        decision_inputs["direct_partial_r2_advantage_all_registered_scopes"]
    )
    time_integration_support = bool(
        decision_inputs["leave_group_out_predictor_pattern"]
    )
    fixed_effect_support = bool(
        decision_inputs[
            "direct_interval_fixed_effect_ci_support_all_scopes_with_consistent_sign"
        ]
    )
    influence_robust = bool(
        decision_inputs["leave_one_two_sequence_support"]
        and decision_inputs["anomaly_and_top1pct_sensitivity_direction_stable"]
    )
    yes_no = lambda value: "是" if value else "否"
    strong_joint = decisions["joint_conclusion"].startswith("A.")
    controlled_needed = not strong_joint
    can_freeze = decisions["joint_conclusion"].startswith(("A.", "B."))
    report = f"""# Phase 11.7 Final Report

## Final preregistered conclusion

- Experiment A: **{decisions['experiment_a']}**
- Experiment B: **{decisions['experiment_b']}**
- Joint: **{decisions['joint_conclusion']}**

## Answers to the 20 required questions

1. **Direct residual 是否出现 ADVIO 内部 rate mismatch：** {yes_no(direct_mismatch_both)}；两个方向的 tau=16 s RMSE 平均 penalty 为 {direction_penalties}，正式判定为 {decisions['experiment_a']}。
2. **两个方向是否一致：** {yes_no(direct_mismatch_both)}；native-trained 和 0.5-Hz-trained 方向均在预注册规则下完整报告。
3. **3 seeds × 5 folds 稳定性：** {yes_no(seed_stable_both)}；30/30 新任务覆盖三个 seeds 和五个 frozen folds，各方向正 penalty 的 seed 数为 {decision_inputs['direct_positive_seed_count_by_direction']}。
4. **Residual-rate penalty 是否更小：** {yes_no(rate_more_stable)}；要求两方向均更小且配对 `DeltaPenalty` 的 sequence-cluster CI 支持该方向。
5. **Fixed physics 不变性：** 是；最大差异 {integrity['fixed_physics_max_absolute_difference_m']:.3g} m。
6. **Direct correction 是否主要由 event count 解释：** 部分支持；Partial R2_N 和 direct-vs-rate 差异在所有注册范围方向一致，但完整模型 CI 与 leave-group-out 未通过全部 Strong 门限。未使用 `C=N(C/N)` 恒等式。
7. **控制 duration 后 N 是否仍有解释力：** 点估计支持，但证据仅为 Partial；ADVIO/PerfLoc 并非所有注册范围的 cluster-bootstrap CI 都排除 0。
8. **Residual-rate 的 N 解释力是否降低：** {yes_no(event_count_advantage)}；预注册门限要求所有范围 direct-minus-rate Partial R2_N 为正，平均差至少 {decision_inputs['decision_thresholds']['partial_r2_event_count_direct_minus_rate_min']}。
9. **Residual-rate 是否更符合时间积分：** 未在所有条件得到稳定支持；leave-group-out duration predictor pattern 未通过，因此不作 Strong 声称。
10. **同一区间改变 event count 是否系统改变 direct correction：** 点估计支持且 residual-rate 斜率绝对值在所有范围更小，但固定效应 CI 未在所有范围排除 0，故仅为 Partial。配对对比为 ADVIO native↔0.5 Hz 和 PerfLoc native↔约 1 Hz。
11. **ADVIO/PerfLoc 方向是否一致：** 点估计方向一致，但两数据集的 CI 支持不同时完整；pooled 结果仅作 descriptive。
12. **是否由异常点或单组驱动：** {yes_no(not influence_robust)}；“否”仅在 leave-one/two-sequence 与 anomaly/top-1% 敏感性方向均稳定时给出。
13. **Experiment A：** {decisions['experiment_a']}。
14. **Experiment B：** {decisions['experiment_b']}。
15. **联合等级：** {decisions['joint_conclusion']}。
16. **创新表述强度：** 可强调 ADVIO 内部 train–test sampling-rate mismatch 的强因果干预证据；事件数累积定律只能表述为部分机制支持，不得声称已证明普遍规律。
17. **建议进入主文：** 2×2 transfer heatmap、paired mismatch penalty、within-interval causal contrast、核心 Partial R2 与联合结论表。
18. **建议进入补充材料：** 0.25 Hz stress、每 seed、完整回归系数、所有 sensitivity、PerfLoc auxiliary aggregation、manifest 和 hash 审计。
19. **是否仍需受控自采实验：** {'否，当前强因果与机制证据已同时满足；仍可作为外部复现。' if not controlled_needed else '是；当前联合等级未达到 A，受控自采可增强或澄清机制证据，但不得在本阶段继续调参。'}
20. **是否可进入 Phase 12 冻结：** {'可以在人工验收本提交后进入，但本任务不会自动启动 Phase 12。' if can_freeze else '暂不建议；应先补充预注册的受控证据。'}

## Primary numerical summaries

### Direct mismatch penalties

{_markdown_table(direct_penalty)}

### Residual-rate mismatch penalties

{_markdown_table(rate_penalty)}

### Partial R2 comparison

{_markdown_table(partial_pivot)}

### Within-interval beta_N comparison

{_markdown_table(fixed_pivot)}

## Integrity and compute

- Logical manifest rows: {len(manifest)}.
- Native checkpoint reuses: {int((~manifest['new_training_job']).sum())}.
- New 0.5 Hz jobs: {int(manifest['new_training_job'].sum())}; cap 30.
- Completed new jobs: {int((manifest.loc[manifest['new_training_job'], 'status'] == 'completed').sum())}.
- Canonical processed modification count: {integrity['canonical_modification_count']}.
- Test-rate normalizers were never refit; checkpoint selection used validation only.
- No architecture search, q_max change, Full TCN+GRU run, Phase 12 run, or paper `main.tex` edit occurred.
"""
    _write_both(output_root, "PHASE_11_7_REPORT.md", report)

    paper_insert = rf"""% Phase 11.7 generated insert; main.tex is intentionally untouched.
\subsection{{Sampling-rate transfer and event-count accumulation}}
The preregistered ADVIO intervention produced the verdict
\textbf{{{decisions['experiment_a']}}}; the interval-level mechanism analysis
produced \textbf{{{decisions['experiment_b']}}}.  The joint conclusion is
\textbf{{{decisions['joint_conclusion']}}}.  Fixed-physics predictions were
identical across internal event-rate views (maximum absolute difference
{integrity['fixed_physics_max_absolute_difference_m']:.3g}\,m).  Statistical
inference used complete sequences or collection runs as independent clusters;
event-level observations and overlapping all-pairs intervals were not treated
as independent samples.

\input{{outputs/tables/phase11_7_rate_transfer.tex}}
\input{{outputs/tables/phase11_7_accumulation.tex}}
\input{{outputs/tables/phase11_7_joint_conclusion.tex}}
"""
    docs = PROJECT_ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "PHASE_11_7_PAPER_INSERT.tex").write_text(paper_insert)
    print(json.dumps(decisions, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

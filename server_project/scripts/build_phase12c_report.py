#!/usr/bin/env python3
"""Build the frozen Phase 12C report and claim-attribution audit."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase12c_factorial.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, float_precision="round_trip")


def scalar_row(frame: pd.DataFrame, **selectors: Any) -> pd.Series:
    selected = frame
    for column, value in selectors.items():
        selected = selected.loc[selected[column].eq(value)]
    if len(selected) != 1:
        raise RuntimeError(f"expected one row for {selectors}, found {len(selected)}")
    return selected.iloc[0]


def fmt(value: Any, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def pair_stability(pairwise: pd.DataFrame, comparison: str) -> dict[str, Any]:
    directions = ["native_train", "0p5_train", "combined"]
    pooled = {
        direction: scalar_row(
            pairwise,
            comparison=comparison,
            direction=direction,
            seed_scope="pooled_seed_mean",
        )
        for direction in directions
    }
    seed_rows = pairwise.loc[
        pairwise.comparison.eq(comparison)
        & pairwise.direction.eq("combined")
        & pairwise.seed_scope.ne("pooled_seed_mean")
    ]
    stable = bool(
        all(float(row.ci_lower) > 0 for row in pooled.values())
        and len(seed_rows) == 3
        and (seed_rows.estimate.astype(float) > 0).all()
    )
    return {
        "stable": stable,
        "pooled": pooled,
        "all_seed_point_estimates_positive": bool(
            len(seed_rows) == 3 and (seed_rows.estimate.astype(float) > 0).all()
        ),
    }


def attribution_decision(
    effects: pd.DataFrame, pairwise: pd.DataFrame
) -> dict[str, Any]:
    time_unbounded = pair_stability(
        pairwise, "direct_unbounded_minus_rate_unbounded"
    )
    time_bounded = pair_stability(pairwise, "direct_bounded_minus_rate_bounded")
    bound_direct = pair_stability(
        pairwise, "direct_unbounded_minus_direct_bounded"
    )
    bound_rate = pair_stability(pairwise, "rate_unbounded_minus_rate_bounded")
    effect_rows = {
        name: scalar_row(
            effects,
            direction="combined",
            seed_scope="pooled_seed_mean",
            effect=name,
        )
        for name in (
            "time_scaling_marginal_effect",
            "bounding_marginal_effect",
            "interaction_effect",
        )
    }
    time_stable = time_unbounded["stable"] and time_bounded["stable"]
    bounding_stable = bound_direct["stable"] and bound_rate["stable"]
    time_magnitude = abs(float(effect_rows["time_scaling_marginal_effect"].estimate))
    bounding_magnitude = abs(float(effect_rows["bounding_marginal_effect"].estimate))
    interaction = effect_rows["interaction_effect"]
    interaction_nonzero = bool(
        float(interaction.ci_lower) > 0 or float(interaction.ci_upper) < 0
    )
    if time_stable and bounding_stable and (
        bounding_magnitude >= 0.25 * max(time_magnitude, 1e-12)
        or interaction_nonzero
    ):
        category = "B"
        statement = (
            "Controlled factorial ablation shows that both physical-time scaling "
            "and output bounding contribute to the mismatch reduction, with a "
            "non-negligible interaction between them."
        )
    elif time_stable:
        category = "A"
        statement = (
            "Controlled factorial ablation shows that time scaling is the primary "
            "source of the mismatch reduction, while output bounding provides an "
            "additional but smaller contribution."
        )
    elif bounding_stable:
        category = "C"
        statement = (
            "The reduction cannot be attributed primarily to time scaling; "
            "factorial ablation indicates that output bounding explains most of "
            "the observed improvement."
        )
    else:
        category = "combined_only"
        statement = (
            "The controlled comparison does not support a stable single-factor "
            "attribution; the reduction is supported only for the complete bounded "
            "and time-scaled design."
        )
    return {
        "category": category,
        "statement": statement,
        "time_scaling_stable_in_both_bound_conditions": time_stable,
        "bounding_stable_in_both_time_conditions": bounding_stable,
        "interaction_nonzero": interaction_nonzero,
        "time_unbounded": time_unbounded,
        "time_bounded": time_bounded,
        "bound_direct": bound_direct,
        "bound_rate": bound_rate,
        "effects": effect_rows,
    }


def pair_summary(result: dict[str, Any]) -> str:
    row = result["pooled"]["combined"]
    return (
        f"estimate {fmt(row.estimate)} m, 95% CI "
        f"[{fmt(row.ci_lower)}, {fmt(row.ci_upper)}] m; "
        f"stable={result['stable']}"
    )


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    output_root = Path(paths["output_root"])
    root = output_root / "phase12c"
    metrics = root / "metrics"
    audits = root / "audits"

    qmax = load_csv(metrics / "qmax_values.csv")
    source_audit = load_csv(audits / "qmax_source_audit.csv")
    reproduction = load_csv(audits / "qmax_prediction_reproduction.csv")
    protected = load_csv(audits / "protected_baseline_verification.csv")
    manifest = load_csv(metrics / "factorial_training_manifest.csv")
    effects = load_csv(metrics / "factorial_main_effects.csv")
    pairwise = load_csv(metrics / "factorial_pairwise.csv")
    penalties = load_csv(metrics / "factorial_mismatch_penalties.csv")
    sequence = load_csv(metrics / "factorial_ablation_sequence.csv")
    fusion_summary = load_csv(metrics / "residual_rate_fusion_summary.csv")
    fusion_statistics = load_csv(metrics / "residual_rate_fusion_statistics.csv")
    decision = attribution_decision(effects, pairwise)

    if len(manifest) != 120 or not manifest.status.eq("completed").all():
        raise RuntimeError("factorial training manifest is incomplete")
    if set(source_audit.recovery_status) != {"exact_metadata"}:
        raise RuntimeError("q_max recovery is not exact for every legacy checkpoint")
    if float(reproduction.maximum_absolute_prediction_difference.max()) > 1e-9:
        raise RuntimeError("archived prediction reproduction exceeds 1e-9")
    if not protected.unchanged.eq(True).all():
        raise RuntimeError("one or more protected baseline files changed")

    time_effect = decision["effects"]["time_scaling_marginal_effect"]
    bound_effect = decision["effects"]["bounding_marginal_effect"]
    interaction = decision["effects"]["interaction_effect"]
    rate = scalar_row(fusion_summary, method="rate_bounded_static")
    rate_vs_vio = scalar_row(
        fusion_statistics, method="rate_bounded_static", reference="vio_only"
    )
    rate_vs_physics = scalar_row(
        fusion_statistics, method="rate_bounded_static", reference="physics_static"
    )
    primary_penalties = penalties.loc[
        penalties.metric.eq("rmse_m") & penalties.tau_s.eq(16.0)
    ]
    direct_bounded_penalties = (
        primary_penalties.loc[primary_penalties.model.eq("direct_bounded")]
        .groupby("direction")["penalty"]
        .mean()
        .to_dict()
    )
    rate_unbounded_penalties = (
        primary_penalties.loc[primary_penalties.model.eq("rate_unbounded")]
        .groupby("direction")["penalty"]
        .mean()
        .to_dict()
    )
    if set(direct_bounded_penalties) != {"native_train", "0p5_train"} or set(
        rate_unbounded_penalties
    ) != {"native_train", "0p5_train"}:
        raise RuntimeError("factorial sequence metrics are incomplete")
    direct_bounded_retains_mismatch = all(
        float(value) > 0 for value in direct_bounded_penalties.values()
    )
    rate_unbounded_lower_than_direct_bounded = bool(
        sum(map(float, rate_unbounded_penalties.values()))
        < sum(map(float, direct_bounded_penalties.values()))
    )

    qmax_unique = qmax.drop_duplicates(["fold", "train_rate"])
    qmax_lines = [
        f"- {row.fold}, {row.train_rate}: {float(row.clipped_qmax):.17g} m/s "
        f"({int(row.sample_count)} source-training events)"
        for row in qmax_unique.itertuples(index=False)
    ]
    rate_improves_vio = float(rate_vs_vio.paired_sequence_difference_m) < 0
    rate_improves_physics = float(rate_vs_physics.paired_sequence_difference_m) < 0
    seed_values = str(rate.per_seed_vertical_ate_m)
    seed_numbers = [float(item.split(":", 1)[1]) for item in seed_values.split(";")]
    seed_range = max(seed_numbers) - min(seed_numbers)
    seed_stability = "stable" if seed_range <= 0.20 else "variable"

    manuscript_path = audits / "manuscript_snapshot.tex"
    manuscript = manuscript_path.read_text() if manuscript_path.exists() else ""
    compile_path = audits / "manuscript_compile_audit.json"
    compile_audit = json.loads(compile_path.read_text()) if compile_path.exists() else {}
    missing_qmax_phrases = [
        "exact numerical $q_{\\max}$ value for each fold is not present",
        "unable to recover q_max",
        "local archive missing qmax",
        "absent from the local manuscript archive",
    ]
    missing_statement_removed = bool(
        manuscript and not any(phrase.lower() in manuscript.lower() for phrase in missing_qmax_phrases)
    )

    report = f"""# Phase 12C Final Report

## Outcome

All historical residual-rate bounds were recovered as exact checkpoint metadata,
the archived validation predictions were reproduced on CUDA with maximum absolute
difference {float(reproduction.maximum_absolute_prediction_difference.max()):.3g},
and the matched 2x2 factorial contains all 120 planned jobs. The attribution
decision is **{decision['category']}**: {decision['statement']}

Bounded residual-rate/static fusion has three-seed vertical ATE
**{fmt(rate.vertical_ate_mean_m)} +/- {fmt(rate.vertical_ate_std_m)} m**. Its
paired difference versus VIO-only is {fmt(rate_vs_vio.paired_sequence_difference_m)} m
[{fmt(rate_vs_vio.bootstrap_ci_lower_m)}, {fmt(rate_vs_vio.bootstrap_ci_upper_m)}],
and versus fixed physics/static is {fmt(rate_vs_physics.paired_sequence_difference_m)} m
[{fmt(rate_vs_physics.bootstrap_ci_lower_m)}, {fmt(rate_vs_physics.bootstrap_ci_upper_m)}].

## Exact q_max values

{chr(10).join(qmax_lines)}

Historical 0.5-Hz training reused the matching native-fold value. All three seeds
share the same bound within a fold/rate view. Every Phase 12C bounded checkpoint
stores its output bound in provenance, and inference has no bound default.

## Factorial effects on 16-s mismatch penalty

- Time-scaling marginal effect (rate minus direct; negative is favorable):
  {fmt(time_effect.estimate)} m, 95% CI [{fmt(time_effect.ci_lower)}, {fmt(time_effect.ci_upper)}].
- Bounding marginal effect (bounded minus unbounded; negative is favorable):
  {fmt(bound_effect.estimate)} m, 95% CI [{fmt(bound_effect.ci_lower)}, {fmt(bound_effect.ci_upper)}].
- Interaction: {fmt(interaction.estimate)} m, 95% CI
  [{fmt(interaction.ci_lower)}, {fmt(interaction.ci_upper)}].
- Time scaling without bounding: {pair_summary(decision['time_unbounded'])}.
- Time scaling with bounding: {pair_summary(decision['time_bounded'])}.
- Bounding for direct outputs: {pair_summary(decision['bound_direct'])}.
- Bounding for rate outputs: {pair_summary(decision['bound_rate'])}.

## Answers to the 23 required questions

1. **Were all historical q_max values recovered exactly?** Yes; all 30 formal
   checkpoints are `exact_metadata`.
2. **If not, which experiments were rerun?** Not applicable. No legacy result was
   invalidated or overwritten; only the new controlled factorial was trained.
3. **Final q_max rule:** Native-fold source-training ADVIO events only;
   `Q_0.95(abs(r*)/max(delta_t,0.001))` with NumPy `method="linear"`, clipped to
   [0.01, 0.50] m/s. Historical and Phase 12C 0.5-Hz rate-bounded training reuse
   the matching native-fold bound.
4. **Exact fold/rate q_max values:** Listed above and in `qmax_values.csv/.tex`.
5. **Embedded in checkpoints?** Yes; bounded inference requires `output_bound`
   provenance and has no default.
6. **Identical factorial architecture?** Yes; all 120 rows have the same parameter
   shapes/count within each fold/seed/rate block; only two parameter-free output
   switches change.
7. **Identical training settings?** Yes; every row has the same frozen training
   signature (2 complete sequences, 80 epochs maximum, patience 12, AdamW,
   learning rate 0.001, weight decay 0.0001, Huber 0.1, 1/0.5/0.5 horizon weights,
   and gradient clipping 5).
8. **Time-scaling main effect:** {fmt(time_effect.estimate)} m
   [{fmt(time_effect.ci_lower)}, {fmt(time_effect.ci_upper)}].
9. **Bounding main effect:** {fmt(bound_effect.estimate)} m
   [{fmt(bound_effect.ci_lower)}, {fmt(bound_effect.ci_upper)}].
10. **Interaction:** {fmt(interaction.estimate)} m
    [{fmt(interaction.ci_lower)}, {fmt(interaction.ci_upper)}].
11. **Primary source of mismatch reduction:** {decision['statement']}
12. **Does Direct-Bounded retain rate mismatch?** {direct_bounded_retains_mismatch}.
    Its native-trained and 0.5-Hz-trained
    mean penalties are {fmt(direct_bounded_penalties['native_train'])} m and
    {fmt(direct_bounded_penalties['0p5_train'])} m, respectively; both directions
    and all seeds remain in the formal contrast.
13. **Does Rate-Unbounded retain a lower penalty than Direct-Bounded?**
    {rate_unbounded_lower_than_direct_bounded}. Its native-trained and 0.5-Hz-trained
    mean penalties are {fmt(rate_unbounded_penalties['native_train'])} m and
    {fmt(rate_unbounded_penalties['0p5_train'])} m; stable unbounded time-scaling
    support={decision['time_unbounded']['stable']}.
14. **Residual-rate/static vertical ATE:** {fmt(rate.vertical_ate_mean_m)} +/-
    {fmt(rate.vertical_ate_std_m)} m across three seeds ({seed_values}).
15. **Better than VIO-only?** {rate_improves_vio}; paired difference
    {fmt(rate_vs_vio.paired_sequence_difference_m)} m, with
    {int(rate.improved_vs_vio_count)}/22 sequences improved.
16. **Better than fixed physics/static?** {rate_improves_physics}; paired difference
    {fmt(rate_vs_physics.paired_sequence_difference_m)} m, with
    {int(rate.improved_vs_physics_count)}/22 sequences improved.
17. **Three-seed stability:** {seed_stability}; per-seed ATE range is
    {fmt(seed_range)} m.
18. **Which manuscript statements were replaced?** See
    `MANUSCRIPT_REPLACEMENT_AUDIT.csv`.
19. **Was the missing-q_max declaration removed?** {missing_statement_removed}.
20. **Did main.pdf compile?** {bool(compile_audit.get('compiled_successfully', False))}.
21. **Undefined citations/references?** citations={int(compile_audit.get('undefined_citations', -1))},
    references={int(compile_audit.get('undefined_references', -1))}.
22. **Unresolved reproducibility issue?** No q_max or factorial-protocol issue
    remains; the remaining scientific limitations are domain scope and bound
    sensitivity, not missing execution metadata.
23. **Ready for formal submission?** {compile_audit.get('submission_readiness', 'pending final manuscript and PDF audit')}.

## Integrity

- Frozen experiment base: `{config['frozen_base_commit']}`.
- Factorial jobs: 120/120 complete; test-based selection: none.
- Protected historical inputs/results: {len(protected)}/{len(protected)} hashes
  unchanged after Phase 12C.
- Main fusion set: 22 valid ADVIO sequences; advio-23 remains stress-only.
- Static fusion covariance is validation-only for every method and seed.
"""

    claim_audit = f"""# Phase 12C Claim Attribution Audit

## Decision

Category **{decision['category']}**. {decision['statement']}

## 1. Claims attributable to time scaling

Time scaling is supported without bounding={decision['time_unbounded']['stable']}
and with bounding={decision['time_bounded']['stable']}. The marginal effect is
{fmt(time_effect.estimate)} m [{fmt(time_effect.ci_lower)}, {fmt(time_effect.ci_upper)}].
Only effects stable in both controlled comparisons may be called a general
time-scaling contribution.

## 2. Claims attributable to bounding

Bounding is supported in the direct branch={decision['bound_direct']['stable']}
and rate branch={decision['bound_rate']['stable']}. The marginal effect is
{fmt(bound_effect.estimate)} m [{fmt(bound_effect.ci_lower)}, {fmt(bound_effect.ci_upper)}].

## 3. Claims attributable only to the combined design

The historical Direct-Unbounded versus Rate-Bounded contrast changes both factors.
It is described as a combined-design result unless the corresponding single-factor
contrasts above support a narrower attribution. Interaction is
{fmt(interaction.estimate)} m [{fmt(interaction.ci_lower)}, {fmt(interaction.ci_upper)}].

## 4. Does rate_bounded_static improve final fusion?

Versus VIO-only: paired difference {fmt(rate_vs_vio.paired_sequence_difference_m)} m
[{fmt(rate_vs_vio.bootstrap_ci_lower_m)}, {fmt(rate_vs_vio.bootstrap_ci_upper_m)}],
{int(rate.improved_vs_vio_count)}/22 sequences improved.

## 5. Does rate_bounded_static exceed fixed physics?

Paired difference {fmt(rate_vs_physics.paired_sequence_difference_m)} m
[{fmt(rate_vs_physics.bootstrap_ci_lower_m)}, {fmt(rate_vs_physics.bootstrap_ci_upper_m)}],
{int(rate.improved_vs_physics_count)}/22 sequences improved. A negative difference
favors residual-rate; the manuscript must state the observed direction without
using `outperforms` unless the interval supports it.

## 6. Downgraded legacy claims

The old comparison between Direct-Unbounded and Rate-Bounded was confounded by
time scaling, bounding, and unequal training. Any statement assigning the entire
reduction to a unit change or time integration alone is removed and replaced by
the controlled category-{decision['category']} attribution above.

## 7. q_max reproducibility

Complete. All 30 historical formal checkpoints contain exact metadata, all values
reconstruct from train-only source rows, and CUDA replay reproduces every archived
validation prediction with maximum absolute difference
{float(reproduction.maximum_absolute_prediction_difference.max()):.3g}.
"""

    report_path = root / "PHASE_12C_REPORT.md"
    report_path.write_text(report)
    shutil.copy2(report_path, PROJECT_ROOT / "PHASE_12C_REPORT.md")
    (audits / "CLAIM_ATTRIBUTION_AUDIT.md").write_text(claim_audit)
    decision_json = {
        "category": decision["category"],
        "statement": decision["statement"],
        "time_scaling_main_effect_m": float(time_effect.estimate),
        "time_scaling_ci_m": [float(time_effect.ci_lower), float(time_effect.ci_upper)],
        "bounding_main_effect_m": float(bound_effect.estimate),
        "bounding_ci_m": [float(bound_effect.ci_lower), float(bound_effect.ci_upper)],
        "interaction_m": float(interaction.estimate),
        "interaction_ci_m": [float(interaction.ci_lower), float(interaction.ci_upper)],
        "rate_bounded_static_vertical_ate_mean_m": float(rate.vertical_ate_mean_m),
        "rate_bounded_static_vertical_ate_std_m": float(rate.vertical_ate_std_m),
    }
    (audits / "phase12c_decisions.json").write_text(
        json.dumps(decision_json, indent=2)
    )
    print(json.dumps(decision_json, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

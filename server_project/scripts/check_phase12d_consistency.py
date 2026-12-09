#!/usr/bin/env python3
"""Fail-fast consistency checks for the final manuscript and Phase 12D data."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_METHODS = {
    "vio_only": "VIO-only",
    "fixed_physics_static": "Fixed physics/static",
    "historical_direct_static": "Historical-Direct/static",
    "factorial_du_static": "Factorial-DU/static",
    "factorial_db_qt_static": "Factorial-DB-QT/static",
    "factorial_ru_static": "Factorial-RU/static",
    "factorial_rb_qt_static": "Factorial-RB-QT/static",
    "full_static": "Full/static",
    "full_dynamic": "Full/dynamic",
    "full_shuffled": "Full/shuffled",
    "full_constant": "Full/constant",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript-root", type=Path, required=True)
    parser.add_argument("--phase12d-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def rendered_source(text: str) -> str:
    text = re.sub(r"\\(?:input|includegraphics)(?:\[[^]]*\])?\{[^}]+\}", "", text)
    text = re.sub(r"(?m)^\s*%.*$", "", text)
    return text


def main() -> int:
    args = parse_args()
    metrics = args.phase12d_root / "metrics"
    tables = args.phase12d_root / "tables"
    main_tex = (args.manuscript_root / "main.tex").read_text()
    supplement_tex = (args.manuscript_root / "supplement.tex").read_text()
    rendered = rendered_source(main_tex + "\n" + supplement_tex)
    table_text = "\n".join(path.read_text() for path in sorted(tables.glob("*.tex")))

    seed_sequence = pd.read_csv(metrics / "phase12d_fusion_seed_sequence.csv")
    macro = pd.read_csv(metrics / "phase12d_fusion_sequence_macro.csv")
    summary = pd.read_csv(metrics / "phase12d_fusion_summary.csv")
    confirm = pd.read_csv(metrics / "phase12d_confirmatory_tests.csv")
    exploratory = pd.read_csv(metrics / "phase12d_exploratory_tests.csv")

    checks: list[str] = []

    # 1. Complete fusion coverage.
    require(set(summary["method"]) == set(EXPECTED_METHODS), "unexpected method set")
    require(summary["valid_seed_sequence_count"].eq(66).all(), "fusion coverage is not 66/66")
    require(summary["expected_seed_sequence_count"].eq(66).all(), "coverage denominator differs")
    require(summary["sequence_count"].eq(22).all(), "sequence count differs from 22")
    require(summary["seed_count"].eq(3).all(), "seed count differs from three")
    require(len(seed_sequence) == 11 * 66, "row-level fusion file is incomplete")
    checks.append("all fusion methods have 66/66 valid rows")

    # 2. One paired sequence estimand for ATE and Delta.
    physics = macro.loc[
        macro["method"].eq("fixed_physics_static"), ["sequence_id", "vertical_ate_m"]
    ].rename(columns={"vertical_ate_m": "physics_ate_m"})
    for item in summary.itertuples(index=False):
        values = macro.loc[
            macro["method"].eq(item.method), ["sequence_id", "vertical_ate_m"]
        ].merge(physics, on="sequence_id", validate="one_to_one")
        require(len(values) == 22, f"{item.method} is not paired on 22 sequences")
        require(
            np.isclose(values["vertical_ate_m"].mean(), item.vertical_ate_mean_m),
            f"ATE estimand mismatch for {item.method}",
        )
        require(
            np.isclose(
                (values["vertical_ate_m"] - values["physics_ate_m"]).mean(),
                item.delta_ate_vs_physics_m,
            ),
            f"Delta estimand mismatch for {item.method}",
        )
    checks.append("Table VIII ATE and Delta use the same paired sequence estimand")

    # 3. Repeated manuscript numbers agree with the generated artifacts.
    indexed = summary.set_index("method")
    repeated = {
        "fixed physics ATE": f"{indexed.loc['fixed_physics_static', 'vertical_ate_mean_m']:.4f}",
        "R-QT ATE": f"{indexed.loc['factorial_rb_qt_static', 'vertical_ate_mean_m']:.4f}",
        "R-QT population SD": f"{indexed.loc['factorial_rb_qt_static', 'vertical_ate_seed_macro_sd_m']:.4f}",
        "dynamic ATE": f"{indexed.loc['full_dynamic', 'vertical_ate_mean_m']:.4f}",
        "dynamic population SD": f"{indexed.loc['full_dynamic', 'vertical_ate_seed_macro_sd_m']:.4f}",
    }
    for label, value in repeated.items():
        require(value in main_tex, f"main manuscript is missing {label}={value}")
        require(value in table_text, f"generated tables are missing {label}={value}")
    checks.append("shared fusion numbers agree across manuscript and tables")

    # 4. Each display name maps to one unique method/checkpoint family.
    actual_map = dict(zip(summary["method"], summary["method_display"], strict=True))
    require(actual_map == EXPECTED_METHODS, "method display mapping is ambiguous")
    require(len(set(actual_map.values())) == len(actual_map), "display names are not unique")
    for name in [
        "Historical-Direct",
        "Historical-Rate-QT",
        "Factorial-DU",
        "Factorial-DB-QT",
        "Factorial-RU",
        "Factorial-RB-QT",
    ]:
        require(name in rendered, f"formal model name is not defined: {name}")
    checks.append("formal model names map uniquely to checkpoint families")

    # 5. Every p value records a family and multiplicity status.
    require(len(confirm) == 3, "confirmatory family size is not three")
    require(confirm["family_size"].eq(3).all(), "confirmatory family_size field differs")
    require(confirm["multiplicity_adjustment"].eq("holm").all(), "confirmatory tests are not Holm adjusted")
    require(confirm["wilcoxon_p_adjusted"].notna().all(), "confirmatory adjusted p is missing")
    require(exploratory["family_id"].notna().all(), "exploratory family ID is missing")
    require(exploratory["multiplicity_adjustment"].eq("none").all(), "exploratory status is wrong")
    require(exploratory["wilcoxon_p_adjusted"].isna().all(), "exploratory p was adjusted")
    checks.append("confirmatory and exploratory p values retain family metadata")

    # 6. Every fusion CI uses the complete-sequence cluster unit.
    expected_cluster = "complete_ADVIO_sequence_after_seed_average"
    require(confirm["cluster_unit"].eq(expected_cluster).all(), "confirmatory CI unit differs")
    require(exploratory["cluster_unit"].eq(expected_cluster).all(), "exploratory CI unit differs")
    checks.append("all fusion CIs use seed-averaged complete sequences")

    # 7. Final LaTeX logs have complete citations and cross-references.
    for name in ["main_phase12d.log", "supplement_phase12d.log"]:
        path = args.manuscript_root / name
        require(path.exists(), f"missing final LaTeX log: {name}")
        log = path.read_text(errors="replace")
        require("undefined references" not in log.lower(), f"undefined references in {name}")
        require("citation" not in "\n".join(
            line.lower() for line in log.splitlines() if "undefined" in line.lower()
        ), f"undefined citation in {name}")
        require("! LaTeX Error" not in log, f"LaTeX error in {name}")
    checks.append("bibliography and cross-references are complete")

    # 8--12. Textual regression checks.
    require("0p5 train" not in rendered.lower(), "engineering rate label remains")
    require("worse than Full/static in 0/3 seeds" not in rendered, "reversed covariance wording remains")
    required_equation_sentence = (
        "predicts $u_k$ in \\eqref{eq:rate-head}, which is transformed and integrated "
        "according to \\eqref{eq:rate}"
    )
    require(required_equation_sentence in main_tex, "rate-head equation references are inconsistent")
    for phrase in [
        "Phase~12C",
        "Phase~12D",
        "Phase 12C",
        "Phase 12D",
        "legacy result",
        "historical formal checkpoints",
        "frozen evidence boundary",
    ]:
        require(phrase.lower() not in rendered.lower(), f"internal phrase remains: {phrase}")
    for phrase in ["output bounding", "bounding effect", "pure bounding", "bounded head"]:
        require(phrase not in rendered.lower(), f"inaccurate head terminology remains: {phrase}")
    checks.extend(
        [
            "no 0p5-train label remains",
            "dynamic-covariance seed direction is correct",
            "rate-head equation references are correct",
            "formal prose contains no internal phase language",
            "formal prose contains no pure-bounding attribution",
        ]
    )

    result = {"status": "pass", "check_count": len(checks), "checks": checks}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

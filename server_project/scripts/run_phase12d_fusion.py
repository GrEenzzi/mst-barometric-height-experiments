#!/usr/bin/env python3
"""Repair Phase 12D fusion coverage and rebuild sequence-first statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_advio_height_fusion as fusion_backend
import run_phase12c_fusion as phase12c_fusion

DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs/experiments/phase12d_confirmatory_tests.yaml"
)

RAW_TO_METHOD = {
    "vio_only": "vio_only",
    "physics_static": "fixed_physics_static",
    "direct_baseline_static": "historical_direct_static",
    "direct_unbounded_static": "factorial_du_static",
    "direct_bounded_static": "factorial_db_qt_static",
    "rate_unbounded_static": "factorial_ru_static",
    "rate_bounded_static": "factorial_rb_qt_static",
    "full_static": "full_static",
    "full_dynamic_calibrated": "full_dynamic",
    "full_dynamic_shuffled": "full_shuffled",
    "full_dynamic_constant": "full_constant",
}

DISPLAY_NAMES = {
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

METHOD_ORDER = list(DISPLAY_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--skip-repair-run",
        action="store_true",
        help="Reuse the existing isolated Phase 12D repair run.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paths() -> tuple[Path, Path]:
    values = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    return Path(values["processed_root"]), Path(values["output_root"])


def run_repair(config: dict[str, Any], *, output_root: Path, device: str) -> Path:
    source = yaml.safe_load(
        (PROJECT_ROOT / "configs/experiments/phase10a_advio_fusion.yaml").read_text()
    )
    factorial = yaml.safe_load(
        (PROJECT_ROOT / "configs/experiments/phase12c_factorial.yaml").read_text()
    )
    repair = config["solver_repair"]
    seed = int(repair["seed"])
    source["source_seed"] = seed
    source["seed"] = seed
    source["seed_count"] = 1
    source["methods"] = phase12c_fusion.methods()
    source["full_variance_type"] = "heteroscedastic"
    source["phase7_prediction_template"] = (
        "outputs/predictions/phase7/screening__{backbone}__{variance}"
        f"__frozen_mean__{{fold}}__seed_{seed}__{{role}}_events.csv"
    )
    source["phase8_5_checkpoint_template"] = (
        f"outputs/checkpoints/phase8_5/bounded_residual_rate/{{fold}}/seed_{seed}"
    )
    source["phase12c_factorial_means"] = list(factorial["conditions"])
    source["artifact_output_root"] = "phase12d"
    source["artifact_namespace"] = f"fusion_repair/seed_{seed}"
    source["metric_prefix"] = f"phase12d_repair_seed_{seed}"
    source["write_figures"] = False
    source["write_phase10a_report"] = False
    source["record_solver_trace"] = bool(repair["record_iteration_trace"])
    source["solver"]["maximum_iterations"] = int(
        repair["phase12d_maximum_iterations"]
    )
    if float(source["solver"]["huber_delta"]) != float(
        repair["unchanged_huber_delta"]
    ):
        raise RuntimeError("Huber delta differs from the frozen solver")
    if float(source["solver"]["tolerance"]) != float(
        repair["unchanged_solution_tolerance"]
    ):
        raise RuntimeError("solver tolerance differs from the frozen solver")
    fusion_backend.run(source, device)
    return (
        output_root
        / "phase12d/metrics"
        / f"phase12d_repair_seed_{seed}_sequence_metrics.csv"
    )


def bootstrap_mean(
    values: np.ndarray, *, repetitions: int, seed: int
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("bootstrap requires a finite one-dimensional array")
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        draws[index] = float(
            rng.choice(values, size=len(values), replace=True).mean()
        )
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def holm_adjust(values: list[float]) -> list[float]:
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * float(values[index])))
        adjusted[index] = running
    return adjusted.tolist()


def validate_and_prepare(
    frame: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    expected_sequences = int(config["estimand"]["sequence_count"])
    seeds = list(map(int, config["estimand"]["seeds"]))
    selected = frame.loc[
        frame["main_eligible"].fillna(False)
        & frame["method"].isin(RAW_TO_METHOD)
    ].copy()
    selected["seed"] = selected["seed"].astype(int)
    selected["method_raw"] = selected["method"]
    selected["method"] = selected["method_raw"].map(RAW_TO_METHOD)
    selected["method_display"] = selected["method"].map(DISPLAY_NAMES)
    keys = ["method", "seed", "sequence_id"]
    if selected.duplicated(keys).any():
        raise RuntimeError("duplicate method/seed/sequence fusion rows")
    coverage = selected.groupby(["method", "seed"]).agg(
        sequence_count=("sequence_id", "nunique"),
        row_count=("sequence_id", "size"),
        valid_count=("failure_rate", lambda values: int(values.eq(0).sum())),
        finite_ate_count=("vertical_ate_m", lambda values: int(values.notna().sum())),
    )
    expected_index = pd.MultiIndex.from_product(
        [METHOD_ORDER, seeds], names=["method", "seed"]
    )
    coverage = coverage.reindex(expected_index, fill_value=0)
    invalid = coverage.loc[
        (coverage["sequence_count"] != expected_sequences)
        | (coverage["row_count"] != expected_sequences)
        | (coverage["valid_count"] != expected_sequences)
        | (coverage["finite_ate_count"] != expected_sequences)
    ]
    if len(invalid):
        raise RuntimeError(f"incomplete Phase 12D fusion coverage:\n{invalid}")
    if not selected["solver_converged"].fillna(False).all():
        raise RuntimeError("nonconverged rows remain after the Phase 12D repair")
    sequence_set = selected.groupby("method")["sequence_id"].apply(set)
    if any(len(values) != expected_sequences for values in sequence_set):
        raise RuntimeError("method sequence sets differ from the frozen 22")
    return selected.sort_values(keys).reset_index(drop=True)


def sequence_macro(seed_sequence: pd.DataFrame) -> pd.DataFrame:
    macro = seed_sequence.groupby(
        ["method", "method_display", "fold", "sequence_id"], as_index=False
    ).agg(
        seed_count=("seed", "nunique"),
        vertical_ate_m=("vertical_ate_m", "mean"),
        vertical_rmse_m=("vertical_rmse_m", "mean"),
        endpoint_height_error_m=("endpoint_height_error_m", "mean"),
        maximum_absolute_height_error_m=("maximum_absolute_height_error_m", "mean"),
    )
    if not macro["seed_count"].eq(3).all():
        raise RuntimeError("sequence-level seed aggregation did not use all three seeds")
    return macro


def summarize(
    seed_sequence: pd.DataFrame,
    macro: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    ddof = int(config["estimand"]["standard_deviation_ddof"])
    vio = macro.loc[
        macro["method"].eq("vio_only"), ["sequence_id", "vertical_ate_m"]
    ].rename(columns={"vertical_ate_m": "vio_ate_m"})
    physics = macro.loc[
        macro["method"].eq("fixed_physics_static"),
        ["sequence_id", "vertical_ate_m"],
    ].rename(columns={"vertical_ate_m": "physics_ate_m"})
    paired = macro.merge(vio, on="sequence_id", validate="many_to_one").merge(
        physics, on="sequence_id", validate="many_to_one"
    )
    rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        group = paired.loc[paired["method"].eq(method)].sort_values("sequence_id")
        seeds = seed_sequence.loc[seed_sequence["method"].eq(method)].groupby(
            "seed", as_index=False
        ).agg(
            vertical_ate_m=("vertical_ate_m", "mean"),
            endpoint_height_error_m=("endpoint_height_error_m", "mean"),
        )
        rows.append(
            {
                "method": method,
                "method_display": DISPLAY_NAMES[method],
                "valid_seed_sequence_count": len(
                    seed_sequence.loc[seed_sequence["method"].eq(method)]
                ),
                "expected_seed_sequence_count": 66,
                "sequence_count": len(group),
                "seed_count": len(seeds),
                "vertical_ate_mean_m": float(group["vertical_ate_m"].mean()),
                "vertical_ate_seed_macro_sd_m": float(
                    seeds["vertical_ate_m"].std(ddof=ddof)
                ),
                "sd_ddof": ddof,
                "per_seed_vertical_ate_m": ";".join(
                    f"{int(row.seed)}:{row.vertical_ate_m:.9f}"
                    for row in seeds.itertuples(index=False)
                ),
                "improved_vs_vio_count": int(
                    (group["vertical_ate_m"] < group["vio_ate_m"]).sum()
                ),
                "improved_vs_physics_count": int(
                    (group["vertical_ate_m"] < group["physics_ate_m"]).sum()
                ),
                "delta_ate_vs_physics_m": float(
                    (group["vertical_ate_m"] - group["physics_ate_m"]).mean()
                ),
                "terminal_height_error_mean_m": float(
                    group["endpoint_height_error_m"].mean()
                ),
                "catastrophic_degradation_vs_vio_count": int(
                    (
                        group["vertical_ate_m"] - group["vio_ate_m"]
                        >= 2.0
                    ).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def pairwise_row(
    macro: pd.DataFrame,
    *,
    test_id: str,
    method: str,
    reference: str,
    config: dict[str, Any],
    family_id: str,
    adjustment: str,
) -> dict[str, Any]:
    first = macro.loc[
        macro["method"].eq(method), ["sequence_id", "vertical_ate_m"]
    ].rename(columns={"vertical_ate_m": "method_ate_m"})
    second = macro.loc[
        macro["method"].eq(reference), ["sequence_id", "vertical_ate_m"]
    ].rename(columns={"vertical_ate_m": "reference_ate_m"})
    paired = first.merge(second, on="sequence_id", validate="one_to_one").sort_values(
        "sequence_id"
    )
    if len(paired) != int(config["estimand"]["sequence_count"]):
        raise RuntimeError(f"comparison {test_id} is not paired on 22 sequences")
    differences = (
        paired["method_ate_m"].to_numpy(float)
        - paired["reference_ate_m"].to_numpy(float)
    )
    statistics = config["statistics"]
    estimate, lower, upper = bootstrap_mean(
        differences,
        repetitions=int(statistics["bootstrap_repetitions"]),
        seed=int(statistics["bootstrap_seed"]),
    )
    try:
        p_raw = float(
            wilcoxon(
                differences,
                alternative=str(statistics["wilcoxon_alternative"]),
            ).pvalue
        )
    except ValueError:
        p_raw = 1.0
    return {
        "test_id": test_id,
        "family_id": family_id,
        "multiplicity_adjustment": adjustment,
        "family_size": 0,
        "method": method,
        "method_display": DISPLAY_NAMES[method],
        "reference": reference,
        "reference_display": DISPLAY_NAMES[reference],
        "comparison_direction": "method_minus_reference; negative_favors_method",
        "paired_mean_difference_m": estimate,
        "bootstrap_ci_lower_m": lower,
        "bootstrap_ci_upper_m": upper,
        "wilcoxon_p_raw": p_raw,
        "wilcoxon_p_adjusted": float("nan"),
        "sequence_count": len(paired),
        "cluster_unit": config["statistics"]["bootstrap_unit"],
    }


def build_tests(
    macro: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    confirm_spec = config["confirmatory_family"]
    confirm_rows = [
        pairwise_row(
            macro,
            test_id=str(item["id"]),
            method=str(item["method"]),
            reference=str(item["reference"]),
            config=config,
            family_id=str(confirm_spec["family_id"]),
            adjustment=str(confirm_spec["multiplicity_adjustment"]),
        )
        for item in confirm_spec["tests"]
    ]
    adjusted = holm_adjust([float(row["wilcoxon_p_raw"]) for row in confirm_rows])
    for row, value in zip(confirm_rows, adjusted, strict=True):
        row["family_size"] = len(confirm_rows)
        row["wilcoxon_p_adjusted"] = value
    confirm = pd.DataFrame(confirm_rows)

    confirm_pairs = {
        (str(item["method"]), str(item["reference"]))
        for item in confirm_spec["tests"]
    }
    exploratory_spec = config["exploratory_family"]
    exploratory_rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        if method in {"vio_only", "fixed_physics_static"}:
            continue
        for reference in exploratory_spec["references"]:
            reference = str(reference)
            if (method, reference) in confirm_pairs:
                continue
            exploratory_rows.append(
                pairwise_row(
                    macro,
                    test_id=f"{method}_vs_{reference}",
                    method=method,
                    reference=reference,
                    config=config,
                    family_id=str(exploratory_spec["family_id"]),
                    adjustment="none",
                )
            )
    for row in exploratory_rows:
        row["family_size"] = len(exploratory_rows)
    return confirm, pd.DataFrame(exploratory_rows)


def table_tex(summary: pd.DataFrame) -> str:
    indexed = summary.set_index("method")
    lines = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Method & Seeds & Vertical ATE (m) & Better/VIO & $\\Delta$ vs. physics (m) \\\\",
        "\\midrule",
    ]
    for method in METHOD_ORDER:
        row = indexed.loc[method]
        seed_label = "--" if method in {"vio_only", "fixed_physics_static"} else "3"
        ate = f"{row.vertical_ate_mean_m:.4f}"
        if seed_label == "3":
            ate += f" $\\pm$ {row.vertical_ate_seed_macro_sd_m:.4f}"
        better = "--" if method == "vio_only" else f"{int(row.improved_vs_vio_count)}/22"
        lines.append(
            f"{DISPLAY_NAMES[method]} & {seed_label} & {ate} & {better} & "
            f"{row.delta_ate_vs_physics_m:+.4f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    _, output_root = paths()
    root = output_root / "phase12d"
    metric_root = root / "metrics"
    table_root = root / "tables"
    audit_root = root / "audits"
    for directory in (metric_root, table_root, audit_root):
        directory.mkdir(parents=True, exist_ok=True)

    seed = int(config["solver_repair"]["seed"])
    repair_path = (
        metric_root / f"phase12d_repair_seed_{seed}_sequence_metrics.csv"
    )
    if not args.skip_repair_run:
        repair_path = run_repair(config, output_root=output_root, device=args.device)
    if not repair_path.exists():
        raise FileNotFoundError(repair_path)

    base_path = output_root / "phase12c/metrics/residual_rate_fusion_all.csv"
    base = pd.read_csv(base_path)
    repair = pd.read_csv(repair_path)
    repair["seed"] = seed
    combined = pd.concat(
        [base.loc[base["seed"].astype(int).ne(seed)], repair],
        ignore_index=True,
        sort=False,
    )
    seed_sequence = validate_and_prepare(combined, config)
    macro = sequence_macro(seed_sequence)
    summary = summarize(seed_sequence, macro, config)
    confirmatory, exploratory = build_tests(macro, config)

    seed_sequence.to_csv(metric_root / "phase12d_fusion_seed_sequence.csv", index=False)
    macro.to_csv(metric_root / "phase12d_fusion_sequence_macro.csv", index=False)
    summary.to_csv(metric_root / "phase12d_fusion_summary.csv", index=False)
    confirmatory.to_csv(
        metric_root / "phase12d_confirmatory_tests.csv", index=False
    )
    exploratory.to_csv(
        metric_root / "phase12d_exploratory_tests.csv", index=False
    )
    shutil.copyfile(args.config, metric_root / "phase12d_holm_config.yaml")
    summary.to_csv(table_root / "table_viii_phase12d.csv", index=False)
    (table_root / "table_viii_phase12d.tex").write_text(table_tex(summary))

    repair_pairs = (
        base["method"].eq("rate_unbounded_static")
        & base["sequence_id"].eq("advio-11")
    ) | (
        base["method"].eq("full_dynamic_calibrated")
        & base["sequence_id"].eq("advio-14")
    )
    original_problem = base.loc[
        base["seed"].astype(int).eq(seed) & repair_pairs,
        [
            "method",
            "sequence_id",
            "vertical_ate_m",
            "failure_rate",
            "failure_reason",
            "solver_iterations",
        ],
    ]
    repaired_pairs = (
        repair["method"].eq("rate_unbounded_static")
        & repair["sequence_id"].eq("advio-11")
    ) | (
        repair["method"].eq("full_dynamic_calibrated")
        & repair["sequence_id"].eq("advio-14")
    )
    repaired_problem = repair.loc[
        repaired_pairs,
        [
            "method",
            "sequence_id",
            "vertical_ate_m",
            "failure_rate",
            "failure_reason",
            "solver_iterations",
        ],
    ]
    direct = macro.loc[
        macro["method"].isin(
            ["historical_direct_static", "factorial_du_static"]
        ),
        ["method", "sequence_id", "vertical_ate_m"],
    ].pivot(index="sequence_id", columns="method", values="vertical_ate_m")
    payload = {
        "analysis_id": config["analysis_id"],
        "estimand": config["estimand"],
        "statistics": config["statistics"],
        "coverage_requirement_satisfied": True,
        "all_three_seed_methods_valid_seed_sequence_count": 66,
        "repair_original_rows": original_problem.to_dict("records"),
        "repair_final_rows": repaired_problem.to_dict("records"),
        "historical_direct_vs_factorial_du_max_abs_sequence_ate_difference_m": float(
            np.max(
                np.abs(
                    direct["historical_direct_static"]
                    - direct["factorial_du_static"]
                )
            )
        ),
        "historical_direct_and_factorial_du_identical": False,
        "confirmatory_family": confirmatory.to_dict("records"),
        "exploratory_comparisons": exploratory.to_dict("records"),
        "summary": summary.to_dict("records"),
        "source_files": {
            "phase12c_rows": str(base_path),
            "phase12c_rows_sha256": sha256_file(base_path),
            "phase12d_repair_rows": str(repair_path),
            "phase12d_repair_rows_sha256": sha256_file(repair_path),
            "confirmatory_config": str(args.config),
            "confirmatory_config_sha256": sha256_file(args.config),
        },
        "git_commit_at_run": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip(),
        "git_dirty_at_run": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain=v1"],
                cwd=PROJECT_ROOT,
                text=True,
            ).strip()
        ),
    }
    (metric_root / "phase12d_fusion_statistics.json").write_text(
        json.dumps(payload, indent=2)
    )
    print(
        json.dumps(
            {
                "seed_sequence_rows": len(seed_sequence),
                "sequence_macro_rows": len(macro),
                "methods": len(summary),
                "confirmatory_tests": len(confirmatory),
                "exploratory_tests": len(exploratory),
                "repair": repaired_problem.to_dict("records"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

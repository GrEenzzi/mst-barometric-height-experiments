#!/usr/bin/env python3
"""Run all principal Phase 12C means through the unchanged fusion backend."""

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
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_advio_height_fusion as fusion_backend

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase12c_factorial.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def methods() -> list[dict[str, Any]]:
    return [
        {"name": "vio_only", "mean": "none", "covariance": "none", "robust": True, "main": True},
        {"name": "physics_static", "mean": "fixed_physics", "covariance": "validation_static", "robust": True, "main": True},
        {"name": "direct_baseline_static", "mean": "barometer_mlp", "covariance": "validation_static", "robust": True, "main": True},
        {"name": "direct_unbounded_static", "mean": "direct_unbounded", "covariance": "validation_static", "robust": True, "main": False},
        {"name": "direct_bounded_static", "mean": "direct_bounded", "covariance": "validation_static", "robust": True, "main": False},
        {"name": "rate_unbounded_static", "mean": "rate_unbounded", "covariance": "validation_static", "robust": True, "main": False},
        {"name": "rate_bounded_static", "mean": "rate_bounded", "covariance": "validation_static", "robust": True, "main": True},
        {"name": "full_static", "mean": "full_tcn_gru", "covariance": "validation_static", "robust": True, "main": True},
        {"name": "full_dynamic_calibrated", "mean": "full_tcn_gru", "covariance": "dynamic_validation_calibrated", "robust": True, "main": True},
        {"name": "full_dynamic_shuffled", "mean": "full_tcn_gru", "covariance": "dynamic_validation_calibrated_shuffled", "robust": True, "main": False},
        {"name": "full_dynamic_constant", "mean": "full_tcn_gru", "covariance": "validation_dynamic_constant_mean", "robust": True, "main": False},
    ]


def bootstrap_mean(values: np.ndarray, *, repetitions: int, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, float)
    for index in range(repetitions):
        draws[index] = float(rng.choice(values, size=len(values), replace=True).mean())
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), float)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * float(p_values[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def fusion_statistics(
    main: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = main.loc[main.method.eq("vio_only"), ["seed", "sequence_id", "vertical_ate_m"]].rename(columns={"vertical_ate_m": "vio_ate_m"})
    physics = main.loc[main.method.eq("physics_static"), ["seed", "sequence_id", "vertical_ate_m"]].rename(columns={"vertical_ate_m": "physics_ate_m"})
    paired = main.merge(baseline, on=["seed", "sequence_id"], validate="many_to_one").merge(physics, on=["seed", "sequence_id"], validate="many_to_one")
    summary_rows = []
    statistics_rows = []
    raw_p = []
    statistical_indexes = []
    repetitions = int(config["statistics"]["bootstrap_repetitions"])
    bootstrap_seed = int(config["statistics"]["bootstrap_seed"])
    for method, group in paired.groupby("method"):
        per_seed = group.groupby("seed", as_index=False).agg(
            vertical_ate_m=("vertical_ate_m", "mean"),
            endpoint_height_error_m=("endpoint_height_error_m", "mean"),
        )
        sequence_mean = group.groupby("sequence_id", as_index=False).agg(
            vertical_ate_m=("vertical_ate_m", "mean"),
            vio_ate_m=("vio_ate_m", "mean"),
            physics_ate_m=("physics_ate_m", "mean"),
            endpoint_height_error_m=("endpoint_height_error_m", "mean"),
        )
        summary_rows.append(
            {
                "method": method,
                "seeds": len(per_seed),
                "vertical_ate_mean_m": float(per_seed.vertical_ate_m.mean()),
                # Match the frozen Phase 11 three-seed reporting convention.
                "vertical_ate_std_m": float(per_seed.vertical_ate_m.std(ddof=0)),
                "per_seed_vertical_ate_m": ";".join(f"{row.seed}:{row.vertical_ate_m:.9f}" for row in per_seed.itertuples(index=False)),
                "improved_vs_vio_count": int((sequence_mean.vertical_ate_m < sequence_mean.vio_ate_m).sum()),
                "improved_vs_physics_count": int((sequence_mean.vertical_ate_m < sequence_mean.physics_ate_m).sum()),
                "delta_ate_vs_physics_m": float((sequence_mean.vertical_ate_m - sequence_mean.physics_ate_m).mean()),
                "terminal_height_error_mean_m": float(per_seed.endpoint_height_error_m.mean()),
                "catastrophic_degradation_count": int(((sequence_mean.vertical_ate_m - sequence_mean.vio_ate_m) >= float(config["evaluation"]["catastrophic_error_threshold_m"])).sum()),
            }
        )
        if method in {"vio_only", "physics_static"}:
            continue
        for reference, reference_column in [("vio_only", "vio_ate_m"), ("physics_static", "physics_ate_m")]:
            differences = sequence_mean.vertical_ate_m.to_numpy(float) - sequence_mean[reference_column].to_numpy(float)
            estimate, lower, upper = bootstrap_mean(differences, repetitions=repetitions, seed=bootstrap_seed)
            try:
                p_value = float(wilcoxon(differences, alternative="two-sided").pvalue)
            except ValueError:
                p_value = 1.0
            statistical_indexes.append(len(statistics_rows))
            raw_p.append(p_value)
            statistics_rows.append(
                {
                    "method": method,
                    "reference": reference,
                    "paired_sequence_difference_m": estimate,
                    "bootstrap_ci_lower_m": lower,
                    "bootstrap_ci_upper_m": upper,
                    "wilcoxon_p_raw": p_value,
                    "wilcoxon_p_holm": float("nan"),
                    "independent_unit": "complete_ADVIO_sequence_after_seed_average",
                    "sequence_count": len(sequence_mean),
                }
            )
    adjusted = holm_adjust(raw_p)
    for index, value in zip(statistical_indexes, adjusted, strict=True):
        statistics_rows[index]["wilcoxon_p_holm"] = value
    return pd.DataFrame(summary_rows), pd.DataFrame(statistics_rows)


def table_tex(summary: pd.DataFrame, statistics: pd.DataFrame) -> str:
    order = [item["name"] for item in methods()]
    labels = {
        "vio_only": "VIO only",
        "physics_static": "Fixed physics/static",
        "direct_baseline_static": "Direct baseline/static",
        "direct_unbounded_static": "Direct-Unbounded/static",
        "direct_bounded_static": "Direct-Bounded/static",
        "rate_unbounded_static": "Rate-Unbounded/static",
        "rate_bounded_static": "Rate-Bounded/static",
        "full_static": "Full TCN+GRU/static",
        "full_dynamic_calibrated": "Full/dynamic",
        "full_dynamic_shuffled": "Full/shuffled",
        "full_dynamic_constant": "Full/constant",
    }
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Method & Seeds & Vertical ATE (m) & Better/VIO & $\\Delta$ vs. physics (m) \\\\",
        "\\midrule",
    ]
    indexed = summary.set_index("method")
    for method in order:
        row = indexed.loc[method]
        seed_label = "--" if method in {"vio_only", "physics_static"} else str(int(row.seeds))
        ate = f"{row.vertical_ate_mean_m:.4f}"
        if method not in {"vio_only", "physics_static"}:
            ate += f" $\\pm$ {row.vertical_ate_std_m:.4f}"
        improved = "--" if method == "vio_only" else f"{int(row.improved_vs_vio_count)}/22"
        lines.append(
            f"{labels[method]} & {seed_label} & {ate} & "
            f"{improved} & "
            f"{row.delta_ate_vs_physics_m:+.4f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def fusion_figure(summary: pd.DataFrame, destination: Path) -> None:
    selected_names = [
        "vio_only",
        "physics_static",
        "direct_unbounded_static",
        "direct_bounded_static",
        "rate_unbounded_static",
        "rate_bounded_static",
        "full_static",
        "full_dynamic_calibrated",
    ]
    selected = summary.set_index("method").loc[selected_names]
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    x = np.arange(len(selected))
    ax.bar(x, selected.vertical_ate_mean_m, yerr=selected.vertical_ate_std_m, capsize=3, color="#4C78A8")
    ax.set_xticks(x, [name.replace("_", " ") for name in selected.index], rotation=28, ha="right")
    ax.set_ylabel("macro vertical ATE (m)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = machine_paths()
    output_root = Path(paths["output_root"])
    root = output_root / "phase12c"
    metric_root = root / "metrics"
    table_root = root / "tables"
    figure_root = root / "figures"
    audit_root = root / "audits"
    for path in (metric_root, table_root, figure_root, audit_root):
        path.mkdir(parents=True, exist_ok=True)
    phase10 = yaml.safe_load((PROJECT_ROOT / config["fusion"]["source_config"]).read_text())
    rows = []
    backend_hash = sha256_file(PROJECT_ROOT / "scripts/run_advio_height_fusion.py")
    run_manifests = []
    for seed in map(int, config["seeds"]):
        resolved = dict(phase10)
        resolved["source_seed"] = seed
        resolved["seed"] = seed
        resolved["seed_count"] = 1
        resolved["methods"] = methods()
        resolved["full_variance_type"] = "heteroscedastic"
        resolved["phase7_prediction_template"] = (
            "outputs/predictions/phase7/screening__{backbone}__{variance}"
            f"__frozen_mean__{{fold}}__seed_{seed}__{{role}}_events.csv"
        )
        resolved["phase8_5_checkpoint_template"] = (
            "outputs/checkpoints/phase8_5/bounded_residual_rate/{fold}"
            f"/seed_{seed}"
        )
        resolved["phase12c_factorial_means"] = list(config["conditions"])
        resolved["artifact_output_root"] = "phase12c"
        resolved["artifact_namespace"] = f"fusion/seed_{seed}"
        resolved["metric_prefix"] = f"phase12c_residual_rate_fusion_seed_{seed}"
        resolved["write_figures"] = False
        resolved["write_phase10a_report"] = False
        fusion_backend.run(resolved, args.device)
        path = root / "metrics" / f"phase12c_residual_rate_fusion_seed_{seed}_sequence_metrics.csv"
        frame = pd.read_csv(path)
        frame["seed"] = seed
        rows.append(frame)
        run_manifests.append(
            {
                "seed": seed,
                "backend": "scripts/run_advio_height_fusion.py",
                "backend_sha256": backend_hash,
                "sequence_metric_path": str(path),
                "sequence_metric_sha256": sha256_file(path),
                "test_reference_covariance_fit": False,
                "test_tuning": False,
            }
        )
    all_frame = pd.concat(rows, ignore_index=True, sort=False)
    main = all_frame.loc[
        all_frame.main_eligible.fillna(False)
        & all_frame.failure_rate.eq(0)
        & all_frame.vertical_ate_m.notna()
    ].copy()
    if main.sequence_id.eq("advio-23").any() or main.sequence_id.nunique() != 22:
        raise RuntimeError("Phase 12C fusion main sequence set is not the frozen 22")
    all_frame.to_csv(metric_root / "residual_rate_fusion_all.csv", index=False)
    main.to_csv(metric_root / "residual_rate_fusion_sequence.csv", index=False)
    summary, statistics = fusion_statistics(main, config)
    summary.to_csv(metric_root / "residual_rate_fusion_summary.csv", index=False)
    statistics.to_csv(metric_root / "residual_rate_fusion_statistics.csv", index=False)
    summary.to_csv(table_root / "vertical_fusion_complete.csv", index=False)
    (table_root / "vertical_fusion_complete.tex").write_text(table_tex(summary, statistics))
    fusion_figure(summary, figure_root / "residual_rate_fusion.pdf")
    audit = {
        "phase": "12C",
        "backend_sha256": backend_hash,
        "same_backend_for_every_method": True,
        "same_folds": True,
        "same_22_main_sequences": True,
        "validation_only_static_covariance": True,
        "test_tuning": False,
        "run_manifests": run_manifests,
    }
    (audit_root / "residual_rate_fusion_backend_audit.json").write_text(json.dumps(audit, indent=2))
    rate = summary.loc[summary.method.eq("rate_bounded_static")].iloc[0].to_dict()
    rate_stats = statistics.loc[
        statistics.method.eq("rate_bounded_static")
    ].to_dict("records")
    print(json.dumps({"rate_bounded_static": rate, "statistics": rate_stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

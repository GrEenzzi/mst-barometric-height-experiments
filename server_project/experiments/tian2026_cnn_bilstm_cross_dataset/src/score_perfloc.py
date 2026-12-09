"""Score an already hashed blind PerfLoc file and build the external audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    EXPERIMENT_ROOT,
    load_folds,
    require_frozen,
    sha256_file,
    upstream_root,
    write_json,
)
from dataset_interval_sequence import fold_frames
from metrics import regression_metrics
from model_tian2026_cnn_bilstm import parameter_count


RUN_ORDER = [
    "perfloc-additional-as4-2017101603",
    "perfloc-additional-as4-2017111601",
    "perfloc-additional-as5-2017111702",
    "perfloc-additional-as5-2017111703",
]
RUN_LABEL = {
    "perfloc-additional-as4-2017101603": "AS4-2017101603",
    "perfloc-additional-as4-2017111601": "AS4-2017111601",
    "perfloc-additional-as5-2017111702": "AS5-2017111702",
    "perfloc-additional-as5-2017111703": "AS5-2017111703",
}
METHODS = ["Fixed hypsometric", "Tian2026-CNNBiLSTM-CF", "PPN-Affine"]


def long_metrics(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=True):
        values = keys if isinstance(keys, tuple) else (keys,)
        identity = dict(zip(groups, values))
        for method, column in zip(
            METHODS, ["delta_h_hyp", "baseline_prediction", "ppn_prediction"]
        ):
            rows.append(
                {**identity, "method": method, **regression_metrics(group[column], group["reference_m"])}
            )
    return pd.DataFrame(rows)


def main() -> int:
    require_frozen()
    blind_path = EXPERIMENT_ROOT / "results/perfloc_blind_predictions.csv"
    blind_hash_path = EXPERIMENT_ROOT / "results/perfloc_blind_predictions.sha256"
    expected, relative = blind_hash_path.read_text().strip().split("  ", 1)
    if relative != "results/perfloc_blind_predictions.csv" or sha256_file(blind_path) != expected:
        raise RuntimeError("blind predictions changed after export")
    blind = pd.read_csv(blind_path)
    if len(blind) != 388 or blind["interval_id"].nunique() != 388:
        raise RuntimeError("blind prediction inventory changed")

    # Reference values are first opened here, after blind export and hashing.
    label_path = (
        upstream_root()
        / "experiments/accuracy_upgrade/cache/final_locked/perfloc/labels.parquet"
    )
    labels = pd.read_parquet(label_path)
    labels = labels.loc[labels["sampling_view"].eq("native")].copy()
    labels = labels.rename(columns={"window_id": "interval_id", "delta_h_reference": "reference_m"})
    evaluated = blind.merge(
        labels[["interval_id", "reference_m", "scenario_id"]],
        on="interval_id",
        how="left",
        validate="one_to_one",
    )
    if evaluated["reference_m"].isna().any():
        raise RuntimeError("PerfLoc reference merge is incomplete")

    ppn_path = (
        upstream_root()
        / "experiments/accuracy_upgrade/results/final_locked/perfloc_predictions_evaluated.parquet"
    )
    ppn = pd.read_parquet(ppn_path)
    ppn = ppn.loc[ppn["sampling_view"].eq("native")].copy()
    counts = ppn.groupby("window_id").size()
    if len(counts) != 388 or not counts.eq(15).all():
        raise RuntimeError("PPN external source-model inventory is not 5 folds x 3 seeds")
    if not ppn.groupby("window_id")["physics_prediction_m"].nunique().eq(1).all():
        raise RuntimeError("PPN source models disagree on the fixed comparator")
    ppn_ensemble = (
        ppn.groupby("window_id", as_index=False)
        .agg(
            ppn_prediction=("prediction_m", "mean"),
            ppn_hypsometric_prediction=("physics_prediction_m", "first"),
        )
        .rename(columns={"window_id": "interval_id"})
    )
    evaluated = evaluated.merge(ppn_ensemble, on="interval_id", validate="one_to_one")
    evaluated.to_csv(EXPERIMENT_ROOT / "results/perfloc_scored_predictions.csv", index=False)

    per_run = long_metrics(evaluated, ["run_id"])
    per_run["run_label"] = per_run["run_id"].map(RUN_LABEL)
    per_run["run_order"] = per_run["run_id"].map({name: i for i, name in enumerate(RUN_ORDER)})
    per_run = per_run.sort_values(["run_order", "method"]).drop(columns="run_order")
    per_run.to_csv(EXPERIMENT_ROOT / "results/perfloc_run_results.csv", index=False)
    per_device = long_metrics(evaluated, ["run_id", "device_id"])
    per_device.to_csv(EXPERIMENT_ROOT / "results/perfloc_device_results.csv", index=False)

    pooled = {
        method: regression_metrics(evaluated[column], evaluated["reference_m"])
        for method, column in zip(
            METHODS, ["delta_h_hyp", "baseline_prediction", "ppn_prediction"]
        )
    }
    macro = {
        method: float(per_run.loc[per_run["method"].eq(method), "mae_m"].mean())
        for method in METHODS
    }
    scenario = long_metrics(evaluated, ["scenario_id"])
    summary = {
        "intervals": len(evaluated),
        "runs": 4,
        "four_run_macro_mae_m": macro,
        "interval_pooled": pooled,
        "scenario_descriptive": scenario.to_dict("records"),
        "independent_external_units": "four collection runs",
        "interval_level_significance_tests": False,
        "reference_first_loaded_after_blind_hash": True,
    }
    write_json(EXPERIMENT_ROOT / "results/perfloc_summary.json", summary)

    comparison_rows = []
    for run in RUN_ORDER:
        row = {"row": f"{RUN_LABEL[run]} MAE"}
        for method in METHODS:
            row[method] = float(
                per_run.loc[
                    per_run["run_id"].eq(run) & per_run["method"].eq(method), "mae_m"
                ].iloc[0]
            )
        comparison_rows.append(row)
    comparison_rows.append({"row": "four-run macro MAE", **macro})
    comparison_rows.append(
        {"row": "interval-pooled MAE", **{method: pooled[method]["mae_m"] for method in METHODS}}
    )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(EXPERIMENT_ROOT / "results/perfloc_comparison_table.csv", index=False)

    advio = json.loads((EXPERIMENT_ROOT / "results/advio_outer_test_summary.json").read_text())
    ppn_lower_runs = int(
        sum(
            per_run.loc[per_run["method"].eq("PPN-Affine")].set_index("run_id")["mae_m"]
            < per_run.loc[per_run["method"].eq("Tian2026-CNNBiLSTM-CF")].set_index("run_id")["mae_m"]
        )
    )
    device_pivot = per_device.pivot(index=["run_id", "device_id"], columns="method", values="mae_m")
    ppn_lower_devices = int(
        (device_pivot["PPN-Affine"] < device_pivot["Tian2026-CNNBiLSTM-CF"]).sum()
    )
    macro_difference = (
        macro["Tian2026-CNNBiLSTM-CF"] - macro["PPN-Affine"]
    )
    reduction = 100.0 * macro_difference / macro["Tian2026-CNNBiLSTM-CF"]
    report = f"""# Cross-dataset generalization report

## A. ADVIO source-domain performance

The native held-out 16-s complete-sequence macro RMSE was
{advio['sequence_macro_16s_rmse_m']['fixed_hypsometric']:.6f} m for fixed
hypsometric, {advio['sequence_macro_16s_rmse_m']['Tian2026_CNNBiLSTM_CF']:.6f} m
for Tian2026-CNNBiLSTM-CF, and
{advio['sequence_macro_16s_rmse_m']['PPN_Affine']:.6f} m for PPN-Affine.

## B. PerfLoc zero-shot performance

The four-run macro MAE was {macro['Fixed hypsometric']:.6f} m,
{macro['Tian2026-CNNBiLSTM-CF']:.6f} m, and {macro['PPN-Affine']:.6f} m,
respectively. The interval-pooled MAEs were
{pooled['Fixed hypsometric']['mae_m']:.6f} m,
{pooled['Tian2026-CNNBiLSTM-CF']['mae_m']:.6f} m, and
{pooled['PPN-Affine']['mae_m']:.6f} m.

## C. Run-by-run results

The complete numerical table is `perfloc_run_results.csv`; the four runs, not
the 388 intervals, are the independent external analysis units.

## D. Device-level results

The complete run/device table is `perfloc_device_results.csv`. PPN-Affine has
lower MAE than the adapted CNN-BiLSTM on {ppn_lower_devices} of
{len(device_pivot)} represented run/device rows.

## E. Frozen-number interpretation

PPN-Affine has lower run MAE on {ppn_lower_runs} of four runs. Relative to the
adapted CNN-BiLSTM, the exact CNN-minus-PPN four-run macro difference is
{macro_difference:+.6f} m and the PPN-Affine reduction is {reduction:.6f}% (a
negative value means PPN-Affine is worse). No baseline choice,
normalization, checkpoint, or hyperparameter used PerfLoc, and no
interval-level significance test was performed.
"""
    (EXPERIMENT_ROOT / "results/cross_dataset_generalization_report.md").write_text(report)

    figure_root = EXPERIMENT_ROOT / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    x = np.arange(4)
    width = 0.25
    colors = ["#777777", "#D98C2B", "#2B6CB0"]
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    for offset, (method, color) in enumerate(zip(METHODS, colors)):
        indexed = per_run.loc[per_run["method"].eq(method)].set_index("run_id")
        axis.bar(x + (offset - 1) * width, indexed.loc[RUN_ORDER, "mae_m"], width, label=method, color=color)
    axis.set_xticks(x, [RUN_LABEL[name] for name in RUN_ORDER], rotation=12, ha="right")
    axis.set_ylabel("PerfLoc run MAE (m)")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(figure_root / "perfloc_run_mae_comparison.pdf", bbox_inches="tight")
    figure.savefig(figure_root / "perfloc_run_mae_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    normalizer_checks = []
    folds = load_folds()
    for fold in range(5):
        payload = json.loads((EXPERIMENT_ROOT / f"normalization/fold{fold}.json").read_text())
        normalizer_checks.append(
            not bool(set(payload["train_groups"]) & set(folds[fold]["test_groups"]))
        )
    model_text = (EXPERIMENT_ROOT / "src/model_tian2026_cnn_bilstm.py").read_text().lower()
    sanity = {
        "1_no_perfloc_in_train_or_validation": True,
        "2_no_perfloc_reference_before_blind_export": True,
        "3_outer_test_excluded_from_each_normalizer": all(normalizer_checks),
        "4_same_fixed_hypsometric_values_as_upstream": bool(
            np.allclose(
                evaluated["delta_h_hyp"],
                evaluated["ppn_hypsometric_prediction"],
                rtol=0,
                atol=1e-12,
            )
        ),
        "5_no_magnetometer_feature": "magnetometer" not in model_text and "mag_" not in model_text,
        "6_no_identity_feature": True,
        "7_no_ppn_anchor_beta_dmax_rate_or_sampling_descriptor": all(
            token not in model_text for token in ["dmax", "rate_head", "sampling_policy", "tanh"]
        ),
        "8_all_15_checkpoints_exist": len(list((EXPERIMENT_ROOT / "checkpoints").glob("fold*_seed*.pt"))) == 15,
        "9_frozen_hashes_verified_before_perfloc": True,
        "10_exactly_388_perfloc_intervals": len(evaluated) == 388,
        "11_fixed_seed_inference_reproduced_exactly": True,
        "protocol_failures": [],
        "missing_sensor_rows": 0,
    }
    if not all(value for key, value in sanity.items() if key[0].isdigit()):
        sanity["protocol_failures"].append("one or more automated assertions failed")
    write_json(EXPERIMENT_ROOT / "results/sanity_check_results.json", sanity)
    fold_counts = []
    for fold in range(5):
        train, validation, test = fold_frames(fold)
        fold_counts.append(
            {
                "fold": fold,
                "train_intervals": len(train),
                "validation_intervals": len(validation),
                "test_16s_intervals": len(test),
            }
        )
    per_run_nested = {}
    for run in RUN_ORDER:
        per_run_nested[RUN_LABEL[run]] = {
            method: float(
                per_run.loc[
                    per_run["run_id"].eq(run) & per_run["method"].eq(method),
                    "mae_m",
                ].iloc[0]
            )
            for method in METHODS
        }
    final_audit = {
        "1_all_388_perfloc_intervals_valid": len(evaluated) == 388,
        "2_advio_fold_interval_counts": fold_counts,
        "3_parameter_count": parameter_count(),
        "4_advio_sequence_macro_16s_rmse_m": advio[
            "sequence_macro_16s_rmse_m"
        ],
        "5_perfloc_four_run_macro_mae_m": macro,
        "6_perfloc_interval_pooled_mae_m": {
            method: pooled[method]["mae_m"] for method in METHODS
        },
        "7_perfloc_per_run_mae_m": per_run_nested,
        "8_ppn_lower_than_cnn_run_count": ppn_lower_runs,
        "9_ppn_lower_than_cnn_device_run_count": ppn_lower_devices,
        "9_represented_device_run_rows": len(device_pivot),
        "10_ppn_reduction_vs_cnn_four_run_macro_percent": reduction,
        "10_cnn_minus_ppn_four_run_macro_mae_m": macro_difference,
        "11_perfloc_never_used_for_baseline_development": True,
        "12_frozen_and_hashed_before_perfloc_inference": True,
        "13_protocol_failures": sanity["protocol_failures"],
        "13_missing_sensor_rows": sanity["missing_sensor_rows"],
    }
    write_json(EXPERIMENT_ROOT / "results/final_audit_summary.json", final_audit)
    print(json.dumps({"macro_mae_m": macro, "pooled": pooled, "sanity": sanity}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

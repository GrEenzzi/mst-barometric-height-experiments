"""Evaluate the 15 frozen candidates on matching held-out ADVIO outer folds."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import EXPERIMENT_ROOT, SEEDS, checkpoint_path, normalization_path, upstream_root, write_json
from dataset_interval_sequence import ChannelNormalizer, SequenceDataset, fold_frames, load_advio_cache
from metrics import paired_bootstrap_difference, regression_metrics
from model_tian2026_cnn_bilstm import Tian2026CNNBiLSTMCF


@torch.no_grad()
def predict(model, dataset, device: torch.device) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    values = []
    model.eval()
    for imu, physics, _, _ in loader:
        values.append((physics.to(device) + model(imu.to(device))).cpu().numpy())
    return np.concatenate(values)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    (EXPERIMENT_ROOT / "results").mkdir(parents=True, exist_ok=True)
    _, sequences = load_advio_cache()
    prediction_rows = []
    for fold in range(5):
        _, _, test = fold_frames(fold)
        normalizer = ChannelNormalizer.from_json(normalization_path(fold))
        dataset = SequenceDataset(test, sequences, normalizer)
        for seed in SEEDS:
            path = checkpoint_path(fold, seed)
            if not path.is_file():
                raise FileNotFoundError(path)
            checkpoint = torch.load(path, map_location=device, weights_only=False)
            if checkpoint["fold"] != fold or checkpoint["seed"] != seed:
                raise RuntimeError("checkpoint provenance mismatch")
            model = Tian2026CNNBiLSTMCF().to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            predicted = predict(model, dataset, device)
            part = test[
                [
                    "window_id",
                    "sequence_id",
                    "window_start",
                    "window_end",
                    "delta_h_physics",
                    "delta_h_reference",
                ]
            ].copy()
            part["fold"] = fold
            part["seed"] = seed
            part["baseline_prediction_m"] = predicted
            prediction_rows.append(part)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions.to_csv(EXPERIMENT_ROOT / "results/advio_outer_test_predictions.csv", index=False)

    rows = []
    for (seed, sequence), group in predictions.groupby(["seed", "sequence_id"], sort=True):
        candidate = regression_metrics(group["baseline_prediction_m"], group["delta_h_reference"])
        physics = regression_metrics(group["delta_h_physics"], group["delta_h_reference"])
        rows.append(
            {
                "aggregation": "single_seed",
                "seed": str(seed),
                "sequence_id": sequence,
                "n_intervals": candidate["n"],
                "cnn_bilstm_rmse_m": candidate["rmse_m"],
                "cnn_bilstm_mae_m": candidate["mae_m"],
                "fixed_hyp_rmse_m": physics["rmse_m"],
                "fixed_hyp_mae_m": physics["mae_m"],
            }
        )

    keys = [
        "window_id",
        "sequence_id",
        "window_start",
        "window_end",
        "delta_h_physics",
        "delta_h_reference",
        "fold",
    ]
    ensemble = predictions.groupby(keys, as_index=False).agg(
        baseline_prediction_m=("baseline_prediction_m", "mean")
    )
    for sequence, group in ensemble.groupby("sequence_id", sort=True):
        candidate = regression_metrics(group["baseline_prediction_m"], group["delta_h_reference"])
        physics = regression_metrics(group["delta_h_physics"], group["delta_h_reference"])
        rows.append(
            {
                "aggregation": "three_seed_prediction_ensemble",
                "seed": "ensemble",
                "sequence_id": sequence,
                "n_intervals": candidate["n"],
                "cnn_bilstm_rmse_m": candidate["rmse_m"],
                "cnn_bilstm_mae_m": candidate["mae_m"],
                "fixed_hyp_rmse_m": physics["rmse_m"],
                "fixed_hyp_mae_m": physics["mae_m"],
            }
        )
    result = pd.DataFrame(rows)
    seed_mean = (
        result.loc[result["aggregation"].eq("single_seed")]
        .groupby("sequence_id", as_index=False)
        .agg(
            n_intervals=("n_intervals", "first"),
            cnn_bilstm_rmse_m=("cnn_bilstm_rmse_m", "mean"),
            cnn_bilstm_mae_m=("cnn_bilstm_mae_m", "mean"),
            fixed_hyp_rmse_m=("fixed_hyp_rmse_m", "first"),
            fixed_hyp_mae_m=("fixed_hyp_mae_m", "first"),
        )
    )
    seed_mean["aggregation"] = "three_seed_mean_metric"
    seed_mean["seed"] = "mean_metric"
    result = pd.concat([result, seed_mean[result.columns]], ignore_index=True)

    ppn_path = upstream_root() / "experiments/accuracy_upgrade/accuracy_upgrade_per_sequence.csv"
    ppn = pd.read_csv(ppn_path)
    ppn = ppn.loc[
        ppn["seed"].eq("three_seed_mean_metric")
        & ppn["sampling_view"].eq("native")
        & ppn["horizon"].eq("16s"),
        ["sequence_id", "rmse_m", "mae_m"],
    ].rename(columns={"rmse_m": "ppn_affine_rmse_m", "mae_m": "ppn_affine_mae_m"})
    result = result.merge(ppn, on="sequence_id", how="left", validate="many_to_one")
    if result["ppn_affine_rmse_m"].isna().any():
        raise RuntimeError("PPN-Affine per-sequence comparison is incomplete")
    result.to_csv(EXPERIMENT_ROOT / "results/advio_outer_test_results.csv", index=False)

    primary = result.loc[result["aggregation"].eq("three_seed_mean_metric")].copy()
    prediction_ensemble = result.loc[
        result["aggregation"].eq("three_seed_prediction_ensemble")
    ].copy()
    seed_macro = (
        result.loc[result["aggregation"].eq("single_seed")]
        .groupby("seed", as_index=False)
        .agg(
            sequence_macro_rmse_m=("cnn_bilstm_rmse_m", "mean"),
            sequence_macro_mae_m=("cnn_bilstm_mae_m", "mean"),
        )
        .to_dict("records")
    )
    summary = {
        "estimand": "ADVIO held-out native 16-s interval, complete-sequence macro",
        "sequences": int(len(primary)),
        "intervals": int(len(ensemble)),
        "sequence_macro_16s_rmse_m": {
            "fixed_hypsometric": float(primary["fixed_hyp_rmse_m"].mean()),
            "Tian2026_CNNBiLSTM_CF": float(primary["cnn_bilstm_rmse_m"].mean()),
            "PPN_Affine": float(primary["ppn_affine_rmse_m"].mean()),
        },
        "sequence_macro_16s_mae_m": {
            "fixed_hypsometric": float(primary["fixed_hyp_mae_m"].mean()),
            "Tian2026_CNNBiLSTM_CF": float(primary["cnn_bilstm_mae_m"].mean()),
            "PPN_Affine": float(primary["ppn_affine_mae_m"].mean()),
        },
        "interval_pooled_16s_mae_m": {
            "fixed_hypsometric": regression_metrics(
                ensemble["delta_h_physics"], ensemble["delta_h_reference"]
            )["mae_m"],
            "Tian2026_CNNBiLSTM_CF": regression_metrics(
                ensemble["baseline_prediction_m"], ensemble["delta_h_reference"]
            )["mae_m"],
        },
        "three_seed_prediction_ensemble_descriptive": {
            "sequence_macro_16s_rmse_m": float(
                prediction_ensemble["cnn_bilstm_rmse_m"].mean()
            ),
            "sequence_macro_16s_mae_m": float(
                prediction_ensemble["cnn_bilstm_mae_m"].mean()
            ),
        },
        "per_seed_sequence_macro": seed_macro,
        "paired_rmse_difference_vs_fixed_hypsometric": paired_bootstrap_difference(
            primary["fixed_hyp_rmse_m"].to_numpy(), primary["cnn_bilstm_rmse_m"].to_numpy()
        ),
        "paired_rmse_difference_vs_PPN_Affine": paired_bootstrap_difference(
            primary["ppn_affine_rmse_m"].to_numpy(), primary["cnn_bilstm_rmse_m"].to_numpy()
        ),
        "selection_data": "inner validation only",
        "outer_test_changes_after_observation": False,
        "perfLoc_used": False,
    }
    write_json(EXPERIMENT_ROOT / "results/advio_outer_test_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

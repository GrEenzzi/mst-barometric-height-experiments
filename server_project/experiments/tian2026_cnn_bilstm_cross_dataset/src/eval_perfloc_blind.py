"""Generate target-label-blind PerfLoc predictions after the baseline freeze."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import (
    EXPERIMENT_ROOT,
    SEEDS,
    checkpoint_path,
    normalization_path,
    require_frozen,
    sha256_file,
    upstream_root,
    write_json,
)
from dataset_interval_sequence import ChannelNormalizer, SensorStore, interval_sequence
from model_tian2026_cnn_bilstm import Tian2026CNNBiLSTMCF


@torch.no_grad()
def model_prediction(
    model: Tian2026CNNBiLSTMCF,
    raw_sequences: np.ndarray,
    normalizer: ChannelNormalizer,
    physics: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    normalized = normalizer.transform(raw_sequences)
    values = []
    for start in range(0, len(normalized), 128):
        stop = min(start + 128, len(normalized))
        imu = torch.from_numpy(normalized[start:stop]).to(device)
        residual = model(imu).cpu().numpy()
        values.append(physics[start:stop] + residual)
    return np.concatenate(values)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    require_frozen()
    output = EXPERIMENT_ROOT / "results/perfloc_blind_predictions.csv"
    hash_path = EXPERIMENT_ROOT / "results/perfloc_blind_predictions.sha256"
    if output.exists() or hash_path.exists():
        raise FileExistsError("blind prediction artifact already exists")

    # This is intentionally the first PerfLoc read in this baseline workflow.
    feature_path = (
        upstream_root()
        / "experiments/accuracy_upgrade/cache/final_locked/perfloc/features.parquet"
    )
    features = pd.read_parquet(feature_path)
    forbidden = {
        column
        for column in features.columns
        if "reference" in column.lower() or column == "residual_target"
    }
    if forbidden:
        raise RuntimeError(f"blind feature file unexpectedly contains labels: {sorted(forbidden)}")
    features = features.loc[features["sampling_view"].eq("native")].copy()
    if len(features) != 388 or features["window_id"].nunique() != 388:
        raise RuntimeError("frozen native PerfLoc inventory is not exactly 388 intervals")
    expected_runs = {
        "perfloc-additional-as4-2017101603",
        "perfloc-additional-as4-2017111601",
        "perfloc-additional-as5-2017111702",
        "perfloc-additional-as5-2017111703",
    }
    if set(features["collection_run_id"].astype(str)) != expected_runs:
        raise RuntimeError("PerfLoc run inventory changed")

    store = SensorStore(upstream_root() / "experiments/accuracy_upgrade/cache/sensors")
    arrays = []
    invalid = []
    for row in features.itertuples(index=False):
        sequence, reason = interval_sequence(
            store,
            str(row.sequence_id),
            float(row.window_start),
            float(row.window_end),
        )
        if sequence is None:
            invalid.append(
                {
                    "interval_id": row.window_id,
                    "run_id": row.collection_run_id,
                    "device_id": row.device_id,
                    "t_a": row.window_start,
                    "t_b": row.window_end,
                    "reason": reason,
                }
            )
        else:
            arrays.append(sequence)
    invalid_path = EXPERIMENT_ROOT / "results/perfloc_invalid_intervals.csv"
    pd.DataFrame(
        invalid, columns=["interval_id", "run_id", "device_id", "t_a", "t_b", "reason"]
    ).to_csv(invalid_path, index=False)
    if invalid or len(arrays) != 388:
        raise RuntimeError(
            f"PerfLoc sequence audit failed ({len(invalid)} invalid); stopped before inference"
        )
    raw = np.stack(arrays).astype(np.float32)
    physics = features["delta_h_physics"].to_numpy(np.float32)
    device = torch.device(args.device)
    source_predictions = []
    provenance = []
    for fold in range(5):
        normalizer = ChannelNormalizer.from_json(normalization_path(fold))
        for seed in SEEDS:
            checkpoint = torch.load(
                checkpoint_path(fold, seed), map_location=device, weights_only=False
            )
            model = Tian2026CNNBiLSTMCF().to(device)
            model.load_state_dict(checkpoint["model_state_dict"])
            first = model_prediction(model, raw, normalizer, physics, device)
            second = model_prediction(model, raw, normalizer, physics, device)
            if not np.array_equal(first, second):
                raise RuntimeError("fixed-checkpoint inference was not exactly reproducible")
            source_predictions.append(first)
            provenance.append({"fold": fold, "seed": seed})
    ensemble = np.mean(np.stack(source_predictions), axis=0)
    blind = pd.DataFrame(
        {
            "run_id": features["collection_run_id"].astype(str).to_numpy(),
            "device_id": features["device_id"].astype(str).to_numpy(),
            "interval_id": features["window_id"].astype(str).to_numpy(),
            "t_a": features["window_start"].to_numpy(float),
            "t_b": features["window_end"].to_numpy(float),
            "delta_h_hyp": physics.astype(float),
            "baseline_prediction": ensemble.astype(float),
        }
    ).sort_values(["run_id", "device_id", "t_a", "interval_id"])
    output.parent.mkdir(parents=True, exist_ok=True)
    blind.to_csv(output, index=False)
    digest = sha256_file(output)
    hash_path.write_text(f"{digest}  results/perfloc_blind_predictions.csv\n")
    write_json(
        EXPERIMENT_ROOT / "results/perfloc_blind_export_audit.json",
        {
            "rows": len(blind),
            "unique_intervals": int(blind["interval_id"].nunique()),
            "runs": sorted(blind["run_id"].unique().tolist()),
            "source_models": provenance,
            "aggregation": "equal arithmetic mean of 15 source predictions",
            "reference_file_opened": False,
            "reference_value_loaded": False,
            "blind_sha256": digest,
        },
    )
    print(json.dumps({"rows": len(blind), "sha256": digest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


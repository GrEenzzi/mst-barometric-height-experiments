"""Train one ADVIO-only fold/seed checkpoint under the frozen protocol."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import (
    EXPERIMENT_ROOT,
    IMU_CHANNELS,
    SEEDS,
    checkpoint_path,
    load_folds,
    normalization_path,
    seed_everything,
    sha256_strings,
    write_json,
)
from dataset_interval_sequence import ChannelNormalizer, SequenceDataset, fold_frames, load_advio_cache
from model_tian2026_cnn_bilstm import Tian2026CNNBiLSTMCF, parameter_count


def fit_normalizer(fold: int, train_frame, sequences: np.ndarray) -> ChannelNormalizer:
    path = normalization_path(fold)
    expected_ids = train_frame["window_id"].astype(str).tolist()
    expected_groups = sorted(train_frame["sequence_id"].astype(str).unique().tolist())
    if path.is_file():
        payload = json.loads(path.read_text())
        if payload["training_window_id_sha256"] != sha256_strings(expected_ids):
            raise RuntimeError("cached normalizer was not fitted on this inner-training inventory")
        if payload["train_groups"] != expected_groups:
            raise RuntimeError("cached normalizer group provenance mismatch")
        return ChannelNormalizer.from_json(path)

    values = sequences[train_frame["cache_index"].to_numpy(np.int64)].astype(np.float64)
    mean = values.mean(axis=(0, 1))
    raw_std = values.std(axis=(0, 1), ddof=0)
    zero = raw_std < 1e-6
    std = raw_std.copy()
    std[zero] = 1.0
    payload = {
        "schema_version": 1,
        "fold": fold,
        "channels": list(IMU_CHANNELS),
        "mean": mean.tolist(),
        "raw_population_std": raw_std.tolist(),
        "std_for_transform": std.tolist(),
        "sigma_below_1e-6": zero.tolist(),
        "fit_samples": int(values.shape[0] * values.shape[1]),
        "fit_intervals": int(values.shape[0]),
        "train_groups": expected_groups,
        "training_window_id_sha256": sha256_strings(expected_ids),
        "outer_test_groups_excluded": sorted(load_folds()[fold]["test_groups"]),
        "perfloc_used": False,
    }
    write_json(path, payload)
    return ChannelNormalizer.from_json(path)


@torch.no_grad()
def validate_16s(model: nn.Module, loader: DataLoader, frame, device: torch.device) -> dict[str, float]:
    model.eval()
    predictions: list[np.ndarray] = []
    references: list[np.ndarray] = []
    indexes: list[np.ndarray] = []
    for imu, physics, target, index in loader:
        imu = imu.to(device, non_blocking=True)
        prediction = physics.to(device, non_blocking=True) + model(imu)
        predictions.append(prediction.cpu().numpy())
        references.append(target.numpy())
        indexes.append(index.numpy())
    order = np.concatenate(indexes).astype(int)
    evaluated = frame.iloc[order].copy()
    evaluated["prediction_m"] = np.concatenate(predictions)
    evaluated["reference_m"] = np.concatenate(references)
    per_sequence = []
    for _, group in evaluated.groupby("sequence_id"):
        error = group["prediction_m"].to_numpy(float) - group["reference_m"].to_numpy(float)
        per_sequence.append(float(np.sqrt(np.mean(np.square(error)))))
    return {
        "sequence_macro_16s_rmse_m": float(np.mean(per_sequence)),
        "interval_pooled_16s_rmse_m": float(
            np.sqrt(np.mean(np.square(evaluated["prediction_m"] - evaluated["reference_m"])))
        ),
        "interval_pooled_16s_mae_m": float(
            np.mean(np.abs(evaluated["prediction_m"] - evaluated["reference_m"]))
        ),
    }


def train(args: argparse.Namespace) -> dict[str, object]:
    if args.fold not in range(5) or args.seed not in SEEDS:
        raise ValueError("fold/seed is outside the frozen protocol")
    destination = (
        EXPERIMENT_ROOT / "checkpoints/smoke" / f"fold{args.fold}_seed{args.seed}.pt"
        if args.smoke
        else checkpoint_path(args.fold, args.seed)
    )
    if destination.exists() and not args.force:
        raise FileExistsError(destination)
    seed_everything(args.seed)
    frame, sequences = load_advio_cache()
    train_frame, validation_frame, _ = fold_frames(args.fold)
    validation_16 = validation_frame.loc[
        validation_frame["requested_duration_s"].eq(16.0)
    ].copy()
    normalizer = fit_normalizer(args.fold, train_frame, sequences)
    train_dataset = SequenceDataset(train_frame, sequences, normalizer)
    validation_dataset = SequenceDataset(validation_16, sequences, normalizer)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=args.device.startswith("cuda"),
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=args.device.startswith("cuda"),
    )
    device = torch.device(args.device)
    model = Tian2026CNNBiLSTMCF().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
    )
    loss_function = nn.SmoothL1Loss(beta=0.10)
    best_score = math.inf
    best_epoch = -1
    bad_epochs = 0
    history = []
    start = time.perf_counter()
    destination.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.max_epochs):
        model.train()
        losses = []
        for imu, physics, target, _ in train_loader:
            imu = imu.to(device, non_blocking=True)
            physics = physics.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = physics + model(imu)
            loss = loss_function(prediction, target)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("nonfinite gradient norm")
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = validate_16s(model, validation_loader, validation_16, device)
        score = metrics["sequence_macro_16s_rmse_m"]
        scheduler.step(score)
        improved = score < best_score - 1e-12
        if improved:
            best_score = score
            best_epoch = epoch + 1
            bad_epochs = 0
            torch.save(
                {
                    "schema_version": 1,
                    "internal_name": "Tian2026-CNNBiLSTM-CF",
                    "fold": args.fold,
                    "seed": args.seed,
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "validation_sequence_macro_16s_rmse_m": best_score,
                    "normalization_file": f"normalization/fold{args.fold}.json",
                    "parameter_count": parameter_count(model),
                    "perfLoc_used": False,
                },
                destination,
            )
        else:
            bad_epochs += 1
        history.append(
            {
                "epoch": epoch + 1,
                "train_smooth_l1": float(np.mean(losses)),
                **metrics,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "best": bool(improved),
            }
        )
        print(
            f"fold={args.fold} seed={args.seed} epoch={epoch + 1} "
            f"train={np.mean(losses):.6f} val_macro16={score:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} bad={bad_epochs}",
            flush=True,
        )
        if bad_epochs >= 20:
            break

    summary = {
        "fold": args.fold,
        "seed": args.seed,
        "train_intervals": len(train_frame),
        "validation_intervals": len(validation_frame),
        "validation_16s_intervals": len(validation_16),
        "best_epoch": best_epoch,
        "best_validation_sequence_macro_16s_rmse_m": best_score,
        "epochs_completed": len(history),
        "early_stopping_patience": 20,
        "elapsed_s": float(time.perf_counter() - start),
        "parameter_count": parameter_count(model),
        "checkpoint": destination.name,
        "perfLoc_used": False,
        "history": history,
    }
    log_root = EXPERIMENT_ROOT / "training_logs"
    if args.smoke:
        log_root = log_root / "smoke"
    write_json(log_root / f"fold{args.fold}_seed{args.seed}.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(train(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

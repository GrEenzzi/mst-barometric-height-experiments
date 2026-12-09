#!/usr/bin/env python3
"""Train one leakage-controlled ADVIO Phase 7 uncertainty experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barofusion.datasets.sequence_dataset import (
    ADVIOSequenceDataset,
    PHASE6_EVENT_FEATURE_NAMES,
    collate_advio_sequences,
)
from barofusion.models.event_residual_model import EventResidualMeanModel
from barofusion.models.uncertainty_heads import EventResidualUncertaintyModel
from barofusion.preprocessing.normalization import NormalizerState
from barofusion.training.probabilistic_losses import ProbabilisticLossWeights
from barofusion.training.probabilistic_trainer import Phase7Trainer
from barofusion.training.trainer import move_batch_to_device
from barofusion.utils.config import load_config_files, save_config_snapshot
from barofusion.utils.reproducibility import seed_everything


BACKBONE_SPECS: dict[str, dict[str, str]] = {
    "barometer_mlp": {"network": "barometer_mlp", "imu_mode": "real"},
    "independent_event": {"network": "independent_event", "imu_mode": "real"},
    "full": {"network": "full", "imu_mode": "real"},
    "full_zero_imu": {"network": "full", "imu_mode": "zero"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=PROJECT_ROOT / "configs/experiments/phase7_uncertainty.yaml",
    )
    parser.add_argument("--fold-id")
    parser.add_argument("--backbone")
    parser.add_argument("--variance-type", choices=("fixed", "heteroscedastic"))
    parser.add_argument(
        "--strategy", choices=("joint_scratch", "frozen_mean", "staged_finetune")
    )
    parser.add_argument("--stage")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def make_mean_model(config: dict[str, Any], backbone: str) -> EventResidualMeanModel:
    settings = config["model"]
    return EventResidualMeanModel(
        event_feature_dim=len(PHASE6_EVENT_FEATURE_NAMES),
        variant=BACKBONE_SPECS[backbone]["network"],
        imu_channels=tuple(settings["imu_channels"]),
        imu_kernel_size=int(settings["imu_kernel_size"]),
        imu_dropout=float(settings["imu_dropout"]),
        barometer_hidden=int(settings["barometer_hidden"]),
        event_gru_hidden=int(settings["event_gru_hidden"]),
        head_hidden=int(settings["head_hidden"]),
    )


def make_dataset(
    groups: list[str],
    *,
    events: pd.DataFrame,
    event_horizons: pd.DataFrame,
    time_horizons: pd.DataFrame,
    processed_root: Path,
    normalizer: NormalizerState,
    imu_mode: str,
    seed: int,
) -> ADVIOSequenceDataset:
    return ADVIOSequenceDataset(
        events,
        event_horizons,
        time_horizons,
        processed_root,
        allowed_sequence_ids=groups,
        normalizer=normalizer,
        cache_size=max(2, len(groups)),
        imu_mode=imu_mode,
        imu_transform_seed=seed,
    )


def _mean_rmse(model: EventResidualMeanModel, loader: DataLoader, device: torch.device) -> float:
    model.to(device).eval()
    errors = []
    with torch.inference_mode():
        for original in loader:
            batch = move_batch_to_device(original, device)
            output = model(
                imu_values=batch["imu_values"],
                imu_mask=batch["imu_mask"],
                event_features=batch["event_features"],
                event_mask=batch["event_mask"],
            )
            valid = batch["event_mask"]
            errors.append(
                (output.residual_mean[valid] - batch["target_residual"][valid])
                .detach()
                .cpu()
                .numpy()
            )
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))


def predict_loader(
    model: EventResidualUncertaintyModel,
    loader: DataLoader,
    *,
    device: torch.device,
    fold_id: str,
    seed: int,
    experiment: str,
    split_role: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    event_rows: list[dict[str, object]] = []
    horizon_rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for original in loader:
            batch = move_batch_to_device(original, device)
            output = model(
                imu_values=batch["imu_values"],
                imu_mask=batch["imu_mask"],
                event_features=batch["event_features"],
                event_mask=batch["event_mask"],
            )
            event_direct = model.direct_horizon_variances(
                output.event_representation, original["event_horizons"], family_index=0
            )
            time_direct = model.direct_horizon_variances(
                output.event_representation, original["time_horizons"], family_index=1
            )
            for batch_index, sequence in enumerate(original["sequence_id"]):
                count = int(original["event_mask"][batch_index].sum())
                interval_imu = original["imu_values"][batch_index, :count]
                interval_mask = original["imu_mask"][batch_index, :count]
                for position in range(count):
                    values = interval_imu[position]
                    mask = interval_mask[position]
                    acc_mask = mask[:, :3].all(dim=1)
                    gyro_mask = mask[:, 3:].all(dim=1)
                    acc_mag = torch.linalg.vector_norm(values[acc_mask, :3], dim=1)
                    gyro_mag = torch.linalg.vector_norm(values[gyro_mask, 3:], dim=1)
                    event_rows.append(
                        {
                            "fold": fold_id,
                            "seed": seed,
                            "experiment": experiment,
                            "split_role": split_role,
                            "sequence_id": sequence,
                            "event_index": int(original["event_index"][batch_index, position]),
                            "timestamp_s": float(original["timestamp_s"][batch_index, position]),
                            "delta_t_s": float(original["delta_t_s"][batch_index, position]),
                            "physical_delta_height_m": float(original["physical_delta_height"][batch_index, position]),
                            "reference_delta_height_m": float(original["reference_delta_height"][batch_index, position]),
                            "target_residual_m": float(original["target_residual"][batch_index, position]),
                            "predicted_residual_mean_m": float(output.residual_mean[batch_index, position].cpu()),
                            "event_variance_uncalibrated_m2": float(output.event_variance_m2[batch_index, position].cpu()),
                            "unconstrained_log_variance": float(output.unconstrained_log_variance[batch_index, position].cpu()),
                            "pressure_anomaly_flag": bool(original["pressure_anomaly_flag"][batch_index, position]),
                            "quality_flags": str(original["quality_flags"][batch_index][position]),
                            "imu_acc_magnitude_mean": float(acc_mag.mean()) if len(acc_mag) else np.nan,
                            "imu_gyro_magnitude_mean": float(gyro_mag.mean()) if len(gyro_mag) else np.nan,
                            "imu_mode": str(original["imu_mode"][batch_index]),
                        }
                    )
                for family, records, direct in (
                    ("event_count", original["event_horizons"][batch_index], event_direct[batch_index]),
                    ("time_duration", original["time_horizons"][batch_index], time_direct[batch_index]),
                ):
                    for record_index, record in enumerate(records):
                        start, end = int(record["start_position"]), int(record["end_position"])
                        horizon_rows.append(
                            {
                                "fold": fold_id,
                                "seed": seed,
                                "experiment": experiment,
                                "split_role": split_role,
                                "sequence_id": sequence,
                                "horizon_family": family,
                                "horizon": float(record["group"]),
                                "start_position": start,
                                "end_position": end,
                                "actual_delta_t_s": float(record["actual_delta_t_s"]),
                                "target_residual_m": float(record["target_residual"]),
                                "predicted_residual_mean_m": float(output.residual_mean[batch_index, start:end].sum().cpu()),
                                "independent_variance_uncalibrated_m2": float(output.event_variance_m2[batch_index, start:end].sum().cpu()),
                                "direct_variance_uncalibrated_m2": float(direct[record_index].cpu()),
                            }
                        )
    return pd.DataFrame(event_rows), pd.DataFrame(horizon_rows)


def main() -> int:
    args = parse_args()
    config = load_config_files([args.experiment_config])
    model_config = load_config_files([PROJECT_ROOT / "configs/models/residual_mean.yaml"])
    stage = args.stage or str(config["stage"])
    fold_id = args.fold_id or str(config["fold_ids"][0])
    backbone = args.backbone or str(config["backbones"][0])
    variance_type = args.variance_type or str(config["variance_types"][0])
    strategy = args.strategy or str(config["screening_strategy"])
    seed = int(args.seed if args.seed is not None else config["seeds"][0])
    epochs = int(args.epochs if args.epochs is not None else config["epochs"])
    if backbone not in BACKBONE_SPECS:
        raise ValueError(f"unknown backbone: {backbone}")

    paths = machine_paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    index_root = processed_root / "indexes"
    split_path = PROJECT_ROOT / "splits/advio_grouped_cv.yaml"
    split_hash = sha256_file(split_path)
    split = yaml.safe_load(split_path.read_text())
    fold = next(item for item in split["folds"] if item["fold_id"] == fold_id)
    normalizer_path = output_root / "audits/normalizers" / f"{fold_id}.json"
    normalizer = NormalizerState.load(normalizer_path)
    if set(normalizer.train_groups) != set(fold["train_groups"]):
        raise ValueError("normalizer does not belong to frozen training groups")
    events = pd.read_parquet(index_root / "baro_events.parquet")
    event_horizons = pd.read_parquet(index_root / "advio_event_horizons.parquet")
    time_horizons = pd.read_parquet(index_root / "advio_time_horizons.parquet")
    imu_mode = BACKBONE_SPECS[backbone]["imu_mode"]
    datasets = {
        role: make_dataset(
            fold[f"{role}_groups"],
            events=events,
            event_horizons=event_horizons,
            time_horizons=time_horizons,
            processed_root=processed_root,
            normalizer=normalizer,
            imu_mode=imu_mode,
            seed=seed,
        )
        for role in ("train", "validation", "test")
        if role != "test" or not args.skip_test
    }
    loaders = {
        role: DataLoader(
            dataset,
            batch_size=int(config["batch_size_sequences"]),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_advio_sequences,
            pin_memory=True,
        )
        for role, dataset in datasets.items()
    }
    device = torch.device(str(config["device"]))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 7 requires the configured CUDA device")
    seed_metadata = seed_everything(seed, deterministic=bool(config["deterministic"]))
    mean_model = make_mean_model(model_config, backbone)
    phase6_backbone = "full" if backbone == "full_zero_imu" else backbone
    mean_checkpoint = output_root / "checkpoints/phase6/screening" / phase6_backbone / fold_id / f"seed_{seed}" / "best_checkpoint.pt"
    if strategy != "joint_scratch":
        checkpoint = torch.load(mean_checkpoint, map_location="cpu", weights_only=False)
        mean_model.load_state_dict(checkpoint["model_state"])
    mean_reference_rmse = _mean_rmse(mean_model, loaders["validation"], device)
    uncertainty = config["uncertainty"]
    model = EventResidualUncertaintyModel(
        mean_model,
        variance_type=variance_type,
        variance_hidden=int(uncertainty["variance_hidden"]),
        horizon_hidden=int(uncertainty["horizon_hidden"]),
        sigma_min_m=float(uncertainty["sigma_min_m"]),
        log_variance_min=float(uncertainty["log_variance_min"]),
        log_variance_max=float(uncertainty["log_variance_max"]),
    )
    if strategy in {"frozen_mean", "staged_finetune"}:
        model.set_mean_trainable(False)
    mean_parameters = list(model.mean_model.parameters())
    other_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("mean_model.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": mean_parameters, "lr": float(config["learning_rate"]) * (float(config["staged_mean_lr_multiplier"]) if strategy == "staged_finetune" else 1.0)},
            {"params": other_parameters, "lr": float(config["learning_rate"])},
        ],
        weight_decay=float(config["weight_decay"]),
    )
    experiment = f"{backbone}__{variance_type}__{strategy}__{fold_id}__seed_{seed}"
    run_dir = output_root / "checkpoints/phase7" / stage / backbone / variance_type / strategy / fold_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    provenance = {
        "git_commit": git_commit,
        "split_sha256": split_hash,
        "fold_id": fold_id,
        "train_groups": fold["train_groups"],
        "validation_groups": fold["validation_groups"],
        "test_groups": fold["test_groups"],
        "normalizer_state_hash": normalizer.state_hash,
        "seed": seed,
        "seed_metadata": seed_metadata,
        "backbone": backbone,
        "variance_type": variance_type,
        "training_strategy": strategy,
        "phase6_mean_checkpoint": str(mean_checkpoint) if strategy != "joint_scratch" else None,
        "variance_unit": "m^2",
        "test_labels_used_for_training_selection_or_calibration": False,
        "imu_mode": imu_mode,
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    save_config_snapshot({"phase7": config, "mean_model": model_config, "resolved": provenance}, run_dir / "config_snapshot.yaml")
    trainer = Phase7Trainer(
        model,
        optimizer,
        device=device,
        loss_weights=ProbabilisticLossWeights(**config["loss"]),
        output_dir=run_dir,
        provenance=provenance,
        strategy=strategy,
        staged_frozen_epochs=int(config["staged_frozen_epochs"]),
        mean_rmse_reference_m=mean_reference_rmse,
        mean_rmse_tolerance_relative=float(config["mean_rmse_tolerance_relative"]),
        gradient_clip_norm=float(config["gradient_clip_norm"]),
    )
    if args.resume:
        trainer.resume(run_dir / "last_checkpoint.pt")
    history = trainer.fit(
        loaders["train"],
        loaders["validation"],
        max_epochs=epochs,
        patience=int(config["patience"]),
        max_train_batches=config.get("max_train_batches"),
        max_validation_batches=config.get("max_validation_batches"),
    )
    resume_verified = False
    if stage == "smoke" and bool(config.get("resume_validation")):
        probe_mean = make_mean_model(model_config, backbone)
        probe = EventResidualUncertaintyModel(probe_mean, variance_type=variance_type)
        probe_optimizer = torch.optim.AdamW(
            [
                {"params": list(probe.mean_model.parameters()), "lr": float(config["learning_rate"])},
                {
                    "params": [
                        parameter
                        for name, parameter in probe.named_parameters()
                        if not name.startswith("mean_model.")
                    ],
                    "lr": float(config["learning_rate"]),
                },
            ],
            weight_decay=float(config["weight_decay"]),
        )
        recovery = Phase7Trainer(
            probe,
            probe_optimizer,
            device=device,
            loss_weights=ProbabilisticLossWeights(**config["loss"]),
            output_dir=run_dir / "resume_probe",
            provenance=provenance,
            strategy=strategy,
        )
        recovery.resume(run_dir / "last_checkpoint.pt")
        resume_verified = recovery.start_epoch == len(history)
    best = torch.load(run_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    prediction_root = output_root / "predictions/phase7"
    prediction_root.mkdir(parents=True, exist_ok=True)
    for role in ("validation", "test"):
        if role not in loaders:
            continue
        event_prediction, horizon_prediction = predict_loader(
            model,
            loaders[role],
            device=device,
            fold_id=fold_id,
            seed=seed,
            experiment=experiment,
            split_role=role,
        )
        stem = f"{stage}__{experiment}__{role}"
        event_prediction.to_csv(prediction_root / f"{stem}_events.csv", index=False)
        horizon_prediction.to_csv(prediction_root / f"{stem}_horizons.csv", index=False)
    summary = {
        "experiment": experiment,
        "epochs_completed": len(history),
        "best_epoch": trainer.best_epoch,
        "best_validation_composite": trainer.best_score,
        "pre_heteroscedastic_validation_mean_rmse_m": mean_reference_rmse,
        "post_training_validation_mean_rmse_m": float(history[trainer.best_epoch]["validation_mean_rmse_m"]),
        "checkpoint_resume_load_verified": resume_verified,
        "parameter_count": model.parameter_count,
        "test_split_loaded": not args.skip_test,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

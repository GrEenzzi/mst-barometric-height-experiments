#!/usr/bin/env python3
"""Train one leakage-controlled ADVIO residual-mean experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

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
from barofusion.models.event_residual_model import (
    EventResidualMeanModel,
    combine_physics_and_residual,
)
from barofusion.preprocessing.normalization import NormalizerState
from barofusion.training.losses import Phase6LossWeights
from barofusion.training.trainer import (
    Phase6Trainer,
    load_model_checkpoint,
    move_batch_to_device,
)
from barofusion.utils.config import load_config_files, save_config_snapshot
from barofusion.utils.reproducibility import seed_everything


VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "full": {"network": "full", "imu_mode": "real", "feature_ablation": ()},
    "barometer_mlp": {
        "network": "barometer_mlp",
        "imu_mode": "real",
        "feature_ablation": (),
    },
    "independent_event": {
        "network": "independent_event",
        "imu_mode": "real",
        "feature_ablation": (),
    },
    "full_no_multihorizon": {
        "network": "full",
        "imu_mode": "real",
        "feature_ablation": (),
    },
    "full_zero_imu": {
        "network": "full",
        "imu_mode": "zero",
        "feature_ablation": (),
    },
    "full_shuffle_within": {
        "network": "full",
        "imu_mode": "shuffle_within_sequence",
        "feature_ablation": (),
    },
    "full_shuffle_across": {
        "network": "full",
        "imu_mode": "shuffle_across_sequences",
        "feature_ablation": (),
    },
    "imu_only": {
        "network": "imu_only",
        "imu_mode": "real",
        "feature_ablation": (),
    },
    "barometer_gru": {
        "network": "barometer_gru",
        "imu_mode": "real",
        "feature_ablation": (),
    },
    "full_no_elapsed": {
        "network": "full",
        "imu_mode": "real",
        "feature_ablation": ("elapsed_time_scaled",),
    },
    "full_no_rolling": {
        "network": "full",
        "imu_mode": "real",
        "feature_ablation": (
            "rolling_relative_pressure_mean",
            "rolling_relative_pressure_std",
            "rolling_relative_pressure_range",
        ),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=PROJECT_ROOT / "configs/experiments/phase6_smoke.yaml",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=PROJECT_ROOT / "configs/models/residual_mean.yaml",
    )
    parser.add_argument("--stage")
    parser.add_argument("--fold-id")
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def make_model(model_config: dict[str, Any], variant: str) -> EventResidualMeanModel:
    network_variant = str(VARIANT_SPECS[variant]["network"])
    settings = model_config["model"]
    model = EventResidualMeanModel(
        event_feature_dim=len(PHASE6_EVENT_FEATURE_NAMES),
        variant=network_variant,
        imu_channels=tuple(settings["imu_channels"]),
        imu_kernel_size=int(settings["imu_kernel_size"]),
        imu_dropout=float(settings["imu_dropout"]),
        barometer_hidden=int(settings["barometer_hidden"]),
        event_gru_hidden=int(settings["event_gru_hidden"]),
        head_hidden=int(settings["head_hidden"]),
    )
    limit = int(settings["parameter_target_max"])
    if model.parameter_count > limit:
        raise ValueError(f"model has {model.parameter_count} parameters, limit {limit}")
    return model


def make_dataset(
    sequence_ids: list[str],
    *,
    events: pd.DataFrame,
    event_horizons: pd.DataFrame,
    time_horizons: pd.DataFrame,
    processed_root: Path,
    normalizer: NormalizerState,
    imu_mode: str = "real",
    imu_transform_seed: int = 0,
    feature_ablation: tuple[str, ...] = (),
) -> ADVIOSequenceDataset:
    return ADVIOSequenceDataset(
        events,
        event_horizons,
        time_horizons,
        processed_root,
        allowed_sequence_ids=sequence_ids,
        normalizer=normalizer,
        imu_mode=imu_mode,
        imu_transform_seed=imu_transform_seed,
        feature_ablation=feature_ablation,
    )


def predict_loader(
    model: EventResidualMeanModel,
    loader: DataLoader,
    *,
    device: torch.device,
    fold_id: str,
    seed: int,
    experiment: str,
) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.inference_mode():
        for original in loader:
            batch = move_batch_to_device(original, device)
            output = model(
                imu_values=batch["imu_values"],
                imu_mask=batch["imu_mask"],
                event_features=batch["event_features"],
                event_mask=batch["event_mask"],
            )
            final = combine_physics_and_residual(
                batch["physical_delta_height"], output.residual_mean
            )
            for batch_index, sequence in enumerate(original["sequence_id"]):
                count = int(original["event_mask"][batch_index].sum())
                for position in range(count):
                    rows.append(
                        {
                            "fold": fold_id,
                            "seed": seed,
                            "experiment": experiment,
                            "sequence_id": sequence,
                            "event_index": int(
                                original["event_index"][batch_index, position]
                            ),
                            "timestamp_s": float(
                                original["timestamp_s"][batch_index, position]
                            ),
                            "physical_delta_height": float(
                                original["physical_delta_height"][
                                    batch_index, position
                                ]
                            ),
                            "reference_delta_height": float(
                                original["reference_delta_height"][
                                    batch_index, position
                                ]
                            ),
                            "target_residual": float(
                                original["target_residual"][batch_index, position]
                            ),
                            "predicted_residual": float(
                                output.residual_mean[
                                    batch_index, position
                                ].detach().cpu()
                            ),
                            "final_predicted_delta_height": float(
                                final[batch_index, position].detach().cpu()
                            ),
                            "delta_t_s": float(
                                original["delta_t_s"][batch_index, position]
                            ),
                            "pressure_anomaly_flag": bool(
                                original["pressure_anomaly_flag"][
                                    batch_index, position
                                ]
                            ),
                            "quality_flags": original["quality_flags"][
                                batch_index
                            ][position],
                            "imu_mode": original["imu_mode"][batch_index],
                            "imu_source_sequence_id": original[
                                "imu_source_sequences"
                            ][batch_index][position],
                            "feature_ablation": ",".join(
                                original["feature_ablation"][batch_index]
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    experiment_config = load_config_files([args.experiment_config])
    model_config = load_config_files([args.model_config])
    stage = args.stage or str(experiment_config["stage"])
    fold_id = args.fold_id or str(experiment_config["fold_ids"][0])
    variant = args.variant or str(experiment_config["variants"][0])
    seed = int(args.seed if args.seed is not None else experiment_config["seeds"][0])
    epochs = int(args.epochs if args.epochs is not None else experiment_config["epochs"])
    if variant not in VARIANT_SPECS:
        raise ValueError(f"unsupported residual-mean variant: {variant}")
    variant_spec = VARIANT_SPECS[variant]

    paths = machine_paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    index_root = processed_root / "indexes"
    split_path = PROJECT_ROOT / "splits/advio_grouped_cv.yaml"
    split_payload = yaml.safe_load(split_path.read_text())
    fold = next(item for item in split_payload["folds"] if item["fold_id"] == fold_id)
    normalizer_path = output_root / "audits/normalizers" / f"{fold_id}.json"
    normalizer = NormalizerState.load(normalizer_path)
    if set(normalizer.train_groups) != set(fold["train_groups"]):
        raise ValueError("normalizer groups do not equal frozen fold training groups")

    events = pd.read_parquet(index_root / "baro_events.parquet")
    event_horizons = pd.read_parquet(index_root / "advio_event_horizons.parquet")
    time_horizons = pd.read_parquet(index_root / "advio_time_horizons.parquet")
    train_dataset = make_dataset(
        fold["train_groups"],
        events=events,
        event_horizons=event_horizons,
        time_horizons=time_horizons,
        processed_root=processed_root,
        normalizer=normalizer,
        imu_mode=str(variant_spec["imu_mode"]),
        imu_transform_seed=seed,
        feature_ablation=tuple(variant_spec["feature_ablation"]),
    )
    validation_dataset = make_dataset(
        fold["validation_groups"],
        events=events,
        event_horizons=event_horizons,
        time_horizons=time_horizons,
        processed_root=processed_root,
        normalizer=normalizer,
        imu_mode=str(variant_spec["imu_mode"]),
        imu_transform_seed=seed,
        feature_ablation=tuple(variant_spec["feature_ablation"]),
    )
    batch_size = int(experiment_config["batch_size_sequences"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_advio_sequences,
        pin_memory=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_advio_sequences,
        pin_memory=True,
    )

    requested_device = str(experiment_config["device"])
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 6 configuration requires CUDA")
    device = torch.device(requested_device)
    seed_metadata = seed_everything(seed, deterministic=bool(experiment_config["deterministic"]))
    model = make_model(model_config, variant)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(experiment_config["learning_rate"]),
        weight_decay=float(experiment_config["weight_decay"]),
    )
    configured_loss = dict(experiment_config["loss"])
    if variant == "full_no_multihorizon":
        configured_loss["event_horizon"] = 0.0
        configured_loss["time_horizon"] = 0.0
    weights = Phase6LossWeights(**configured_loss)
    artifact_namespace = str(experiment_config.get("artifact_namespace", "phase6"))
    run_dir = (
        output_root
        / "checkpoints"
        / artifact_namespace
        / stage
        / variant
        / fold_id
        / f"seed_{seed}"
    )
    prediction_root = output_root / "predictions" / artifact_namespace
    prediction_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    resolved = {
        "experiment": experiment_config,
        "model": model_config,
        "resolved": {
            "stage": stage,
            "fold_id": fold_id,
            "variant": variant,
            "seed": seed,
            "epochs": epochs,
            "train_groups": fold["train_groups"],
            "validation_groups": fold["validation_groups"],
            "test_groups": fold["test_groups"],
            "imu_mode": variant_spec["imu_mode"],
            "feature_ablation": list(variant_spec["feature_ablation"]),
            "skip_test": bool(args.skip_test),
        },
    }
    save_config_snapshot(resolved, run_dir / "config_snapshot.yaml")
    provenance = {
        "git_commit": git_commit,
        "split_path": str(split_path),
        "split_sha256": sha256_file(split_path),
        "normalizer_path": str(normalizer_path),
        "normalizer_state_hash": normalizer.state_hash,
        "normalizer_train_groups": list(normalizer.train_groups),
        "seed": seed,
        "seed_metadata": seed_metadata,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "parameter_count": model.parameter_count,
        "outputs_variance": False,
        "test_labels_used_for_model_selection": False,
        "physics_calibration_used_for_target": False,
        "imu_mode": variant_spec["imu_mode"],
        "feature_ablation": list(variant_spec["feature_ablation"]),
        "imu_shuffle_scoped_to_each_split": True,
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    trainer = Phase6Trainer(
        model,
        optimizer,
        device=device,
        loss_weights=weights,
        output_dir=run_dir,
        provenance=provenance,
        gradient_clip_norm=float(experiment_config["gradient_clip_norm"]),
    )
    if args.resume:
        trainer.resume(run_dir / "last_checkpoint.pt")
    history = trainer.fit(
        train_loader,
        validation_loader,
        max_epochs=epochs,
        patience=int(experiment_config["patience"]),
        max_train_batches=experiment_config.get("max_train_batches"),
        max_validation_batches=experiment_config.get("max_validation_batches"),
    )

    recovery_verified = False
    if stage == "smoke" and experiment_config.get("resume_validation"):
        recovery_model = make_model(model_config, variant)
        recovery_optimizer = torch.optim.AdamW(recovery_model.parameters(), lr=1e-3)
        recovery = Phase6Trainer(
            recovery_model,
            recovery_optimizer,
            device=device,
            loss_weights=weights,
            output_dir=run_dir / "resume_probe",
            provenance=provenance,
        )
        recovery.resume(run_dir / "last_checkpoint.pt")
        recovery_verified = recovery.start_epoch == len(history)

    load_model_checkpoint(model, run_dir / "best_checkpoint.pt", device=device)
    if args.skip_test:
        summary = {
            "stage": stage,
            "fold_id": fold_id,
            "variant": variant,
            "seed": seed,
            "epochs_completed": len(history),
            "best_epoch": trainer.best_epoch,
            "best_validation_composite": trainer.best_score,
            "parameter_count": model.parameter_count,
            "checkpoint_resume_load_verified": recovery_verified,
            "prediction_rows": 0,
            "prediction_path": None,
            "test_split_loaded": False,
        }
        (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        return 0
    test_dataset = make_dataset(
        fold["test_groups"],
        events=events,
        event_horizons=event_horizons,
        time_horizons=time_horizons,
        processed_root=processed_root,
        normalizer=normalizer,
        imu_mode=str(variant_spec["imu_mode"]),
        imu_transform_seed=seed,
        feature_ablation=tuple(variant_spec["feature_ablation"]),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_advio_sequences,
        pin_memory=True,
    )
    experiment_name = f"{variant}__{fold_id}__seed_{seed}"
    predictions = predict_loader(
        model,
        test_loader,
        device=device,
        fold_id=fold_id,
        seed=seed,
        experiment=experiment_name,
    )
    prediction_path = prediction_root / f"{stage}__{experiment_name}.csv"
    predictions.to_csv(prediction_path, index=False)
    summary = {
        "stage": stage,
        "fold_id": fold_id,
        "variant": variant,
        "seed": seed,
        "epochs_completed": len(history),
        "best_epoch": trainer.best_epoch,
        "best_validation_composite": trainer.best_score,
        "parameter_count": model.parameter_count,
        "checkpoint_resume_load_verified": recovery_verified,
        "prediction_rows": len(predictions),
        "prediction_path": str(prediction_path),
        "test_labels_used_after_selection_only": True,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

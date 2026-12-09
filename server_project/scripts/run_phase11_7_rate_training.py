#!/usr/bin/env python3
"""Manifest-driven 0.5 Hz training for the two preregistered models only."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import train_advio_residual as direct_train
import train_phase8_5_models as rate_train
from barofusion.datasets.sequence_dataset import (
    ADVIOSequenceDataset,
    collate_advio_sequences,
)
from barofusion.preprocessing.normalization import NormalizerState
from barofusion.training.losses import Phase6LossWeights
from barofusion.training.trainer import Phase6Trainer, load_model_checkpoint
from barofusion.utils.reproducibility import seed_everything

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_7_rate_transfer.yaml"
MANIFEST_COLUMNS = [
    "job_id",
    "model",
    "fold",
    "seed",
    "train_rate",
    "test_rate",
    "resampling_strategy",
    "data_manifest_hash",
    "new_training_job",
    "status",
    "command",
    "git_commit",
    "required_start_commit",
    "config_sha256",
    "source_training_config_sha256",
    "split_sha256",
    "normalizer_state_hash",
    "normalizer_file_sha256",
    "architecture_sha256",
    "source_checkpoint_path",
    "source_checkpoint_sha256",
    "checkpoint_path",
    "checkpoint_sha256",
    "prediction_path",
    "prediction_sha256",
    "stdout_path",
    "stderr_path",
    "start_time_utc",
    "end_time_utc",
    "exit_code",
    "test_loaded_for_selection",
    "q_max_policy",
    "failure_reason",
]


def _sha256(path: Path) -> str:
    if not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--job-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-jobs", type=int)
    return parser.parse_args()


def _artifact_paths(output_root: Path, model: str, fold: str, seed: int) -> tuple[Path, Path]:
    run = (
        output_root
        / "checkpoints/phase11_7/causal_0p5hz"
        / model
        / fold
        / f"seed_{seed}"
    )
    return run / "best_checkpoint.pt", run / "validation_predictions.parquet"


def _native_paths(output_root: Path, model: str, fold: str, seed: int) -> tuple[Path, Path]:
    if model == "barometer_mlp_direct":
        return (
            output_root
            / "checkpoints/phase6/screening/barometer_mlp"
            / fold
            / f"seed_{seed}/best_checkpoint.pt",
            output_root
            / "predictions/phase6"
            / f"screening__barometer_mlp__{fold}__seed_{seed}.csv",
        )
    return (
        output_root
        / "checkpoints/phase8_5/bounded_residual_rate"
        / fold
        / f"seed_{seed}/best_checkpoint.pt",
        output_root
        / "predictions/phase11"
        / f"bounded_residual_rate__{fold}__seed_{seed}.csv",
    )


def _architecture_hash(model: str) -> str:
    config = PROJECT_ROOT / "configs/models/residual_mean.yaml"
    payload = f"{model}|{_sha256(config)}|barometer_mlp".encode()
    return hashlib.sha256(payload).hexdigest()


def prepare_manifest(config: dict[str, Any], config_path: Path) -> pd.DataFrame:
    paths = _paths()
    output_root = Path(paths["output_root"])
    manifest_path = output_root / "manifests/phase11_7_experiment_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    split_path = PROJECT_ROOT / config["frozen_split"]
    if _sha256(split_path) != config["frozen_split_sha256"]:
        raise RuntimeError("frozen split hash mismatch")
    previous = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    phase11 = pd.read_csv(output_root / "manifests/phase11_experiment_manifest.csv")
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    if git_commit != str(config["required_start_commit"]):
        raise RuntimeError(
            f"Phase 11.7 must start at {config['required_start_commit']}; got {git_commit}"
        )
    rows = []
    for train_rate in ("native", "causal_0p5hz"):
        for model in config["models"]:
            for fold in config["folds"]:
                normalizer_path = (
                    output_root / "audits/normalizers" / f"{fold}.json"
                    if train_rate == "native"
                    else output_root
                    / "audits/normalizers_phase11_7/causal_0p5hz"
                    / f"{fold}.json"
                )
                normalizer = NormalizerState.load(normalizer_path)
                for seed in map(int, config["seeds"]):
                    native_checkpoint, native_prediction = _native_paths(
                        output_root, model, fold, seed
                    )
                    if not native_checkpoint.exists() or not native_prediction.exists():
                        raise RuntimeError(f"required native artifact missing: {model}/{fold}/{seed}")
                    if train_rate == "native":
                        checkpoint, prediction = native_checkpoint, native_prediction
                        status, new = "reused", False
                        phase11_model = (
                            "barometer_mlp" if model == "barometer_mlp_direct" else model
                        )
                        source = phase11.loc[
                            phase11["model"].eq(phase11_model)
                            & phase11["fold"].eq(fold)
                            & phase11["seed"].eq(seed)
                            & phase11["family"].eq("mean")
                        ]
                        if len(source) != 1 or source.iloc[0]["checkpoint_sha256"] != _sha256(checkpoint):
                            raise RuntimeError("native checkpoint does not match Phase 11 manifest")
                        source_config_hash = str(source.iloc[0]["source_training_config_sha256"])
                    else:
                        checkpoint, prediction = _artifact_paths(output_root, model, fold, seed)
                        status = "completed" if checkpoint.exists() and prediction.exists() else "pending"
                        new = True
                        source_key = "phase6" if model == "barometer_mlp_direct" else "phase8_5"
                        source_config_hash = _sha256(PROJECT_ROOT / config["source_configs"][source_key])
                    job_id = f"{train_rate}__{model}__{fold}__seed_{seed}"
                    log_root = output_root / "logs/phase11_7/jobs"
                    command = (
                        f"{PROJECT_ROOT / '.venv/bin/python'} scripts/run_phase11_7_rate_training.py "
                        f"--config {config_path} --job-id {job_id} --resume"
                    )
                    rows.append(
                        {
                            "job_id": job_id,
                            "model": model,
                            "fold": fold,
                            "seed": seed,
                            "train_rate": train_rate,
                            "test_rate": "not_applicable",
                            "resampling_strategy": (
                                "native"
                                if train_rate == "native"
                                else "causal_last_observation"
                            ),
                            "data_manifest_hash": config["native_reuse"][
                                "canonical_signature_sha256"
                            ],
                            "new_training_job": new,
                            "status": status,
                            "command": command,
                            "git_commit": git_commit,
                            "required_start_commit": config["required_start_commit"],
                            "config_sha256": _sha256(config_path),
                            "source_training_config_sha256": source_config_hash,
                            "split_sha256": _sha256(split_path),
                            "normalizer_state_hash": normalizer.state_hash,
                            "normalizer_file_sha256": _sha256(normalizer_path),
                            "architecture_sha256": _architecture_hash(model),
                            "source_checkpoint_path": str(native_checkpoint),
                            "source_checkpoint_sha256": _sha256(native_checkpoint),
                            "checkpoint_path": str(checkpoint),
                            "checkpoint_sha256": _sha256(checkpoint),
                            "prediction_path": str(prediction),
                            "prediction_sha256": _sha256(prediction),
                            "stdout_path": str(log_root / f"{job_id}.out"),
                            "stderr_path": str(log_root / f"{job_id}.err"),
                            "start_time_utc": "",
                            "end_time_utc": "",
                            "exit_code": 0 if status in {"reused", "completed"} else "",
                            "test_loaded_for_selection": False,
                            "q_max_policy": (
                                "not_applicable"
                                if model == "barometer_mlp_direct"
                                else "fixed_from_matching_native_fold_checkpoint"
                            ),
                            "failure_reason": "",
                        }
                    )
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if len(previous):
        preserved_columns = [
            "start_time_utc",
            "end_time_utc",
            "exit_code",
            "failure_reason",
        ]
        completed = previous.loc[
            previous["status"].isin(["completed", "reused"]),
            ["job_id", "status", *preserved_columns],
        ].set_index("job_id")
        for index, row in manifest.iterrows():
            if row["job_id"] not in completed.index or row["status"] not in {
                "completed",
                "reused",
            }:
                continue
            old = completed.loc[row["job_id"]]
            manifest.loc[index, "status"] = old["status"]
            for column in preserved_columns:
                manifest.loc[index, column] = old[column]
    new_jobs = manifest.loc[manifest["new_training_job"]]
    cap = int(config["budget"]["maximum_new_fold_seed_jobs"])
    if len(new_jobs) > cap or len(new_jobs) != 30:
        raise RuntimeError(f"new training plan has {len(new_jobs)} jobs; cap={cap}")
    if set(new_jobs["seed"]) != set(config["seeds"]):
        raise RuntimeError("three-seed training plan is incomplete")
    manifest.to_csv(manifest_path, index=False)
    reuse = manifest.loc[~manifest["new_training_job"]].copy()
    reuse.to_csv(output_root / "audits/phase11_7_checkpoint_reuse.csv", index=False)
    return manifest


def _datasets(
    config: dict[str, Any], fold: dict[str, Any], normalizer: NormalizerState
) -> tuple[ADVIOSequenceDataset, ADVIOSequenceDataset]:
    paths = _paths()
    output_root = Path(paths["output_root"])
    processed_root = Path(paths["processed_root"])
    root = output_root / "phase11_7/rate_views"
    events = pd.read_parquet(root / "causal_0p5hz_events.parquet")
    event_horizons = pd.read_parquet(root / "causal_0p5hz_event_horizons.parquet")
    time_horizons = pd.read_parquet(root / "causal_0p5hz_time_horizons.parquet")
    arguments = {
        "events": events,
        "event_horizons": event_horizons,
        "time_horizons": time_horizons,
        "processed_root": processed_root,
        "normalizer": normalizer,
        "barometer_only": True,
        "cache_items": True,
    }
    return (
        ADVIOSequenceDataset(allowed_sequence_ids=fold["train_groups"], **arguments),
        ADVIOSequenceDataset(allowed_sequence_ids=fold["validation_groups"], **arguments),
    )


def _train_direct(
    config: dict[str, Any], fold: dict[str, Any], seed: int, *, resume: bool
) -> None:
    paths = _paths()
    output_root = Path(paths["output_root"])
    fold_id = str(fold["fold_id"])
    normalizer_path = (
        output_root / "audits/normalizers_phase11_7/causal_0p5hz" / f"{fold_id}.json"
    )
    normalizer = NormalizerState.load(normalizer_path)
    train_dataset, validation_dataset = _datasets(config, fold, normalizer)
    settings = config["training"]["direct"]
    loader_args = {
        "batch_size": int(settings["batch_size_sequences"]),
        "shuffle": False,
        "num_workers": 0,
        "collate_fn": collate_advio_sequences,
    }
    train_loader = DataLoader(train_dataset, **loader_args)
    validation_loader = DataLoader(validation_dataset, **loader_args)
    seed_metadata = seed_everything(seed, deterministic=True)
    model_config = yaml.safe_load(
        (PROJECT_ROOT / config["source_configs"]["residual_model"]).read_text()
    )
    model = direct_train.make_model(model_config, "barometer_mlp")
    device = torch.device("cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    checkpoint_path, prediction_path = _artifact_paths(
        output_root, "barometer_mlp_direct", fold_id, seed
    )
    run_dir = checkpoint_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "phase": "11.7",
        "model": "barometer_mlp_direct",
        "train_rate": "causal_0p5hz",
        "sampling_strategy": "causal_last_observation",
        "fold_id": fold_id,
        "train_groups": fold["train_groups"],
        "validation_groups": fold["validation_groups"],
        "test_groups_not_loaded": True,
        "test_labels_used_for_model_selection": False,
        "split_sha256": config["frozen_split_sha256"],
        "normalizer_state_hash": normalizer.state_hash,
        "normalizer_train_groups": list(normalizer.train_groups),
        "seed": seed,
        "seed_metadata": seed_metadata,
        "parameter_count": model.parameter_count,
        "architecture_sha256": _architecture_hash("barometer_mlp_direct"),
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump({"phase11_7": config, "provenance": provenance}, sort_keys=False)
    )
    trainer = Phase6Trainer(
        model,
        optimizer,
        device=device,
        loss_weights=Phase6LossWeights(**settings["loss"]),
        output_dir=run_dir,
        provenance=provenance,
        gradient_clip_norm=float(settings["gradient_clip_norm"]),
    )
    if resume and (run_dir / "last_checkpoint.pt").exists():
        trainer.resume(run_dir / "last_checkpoint.pt")
    history = trainer.fit(
        train_loader,
        validation_loader,
        max_epochs=int(settings["epochs"]),
        patience=int(settings["patience"]),
    )
    load_model_checkpoint(model, checkpoint_path, device=device)
    prediction = direct_train.predict_loader(
        model,
        validation_loader,
        device=device,
        fold_id=fold_id,
        seed=seed,
        experiment="phase11_7_causal_0p5hz_barometer_mlp_direct",
    )
    prediction.to_parquet(prediction_path, index=False)
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "epochs_completed": len(history),
                "best_epoch": trainer.best_epoch,
                "best_validation_composite": trainer.best_score,
                "validation_prediction_rows": len(prediction),
                "test_split_loaded": False,
            },
            indent=2,
        )
    )


def _train_rate(
    config: dict[str, Any], fold: dict[str, Any], seed: int, *, resume: bool
) -> None:
    paths = _paths()
    output_root = Path(paths["output_root"])
    fold_id = str(fold["fold_id"])
    normalizer = NormalizerState.load(
        output_root / "audits/normalizers_phase11_7/causal_0p5hz" / f"{fold_id}.json"
    )
    train_dataset, validation_dataset = _datasets(config, fold, normalizer)
    settings = config["training"]["bounded_residual_rate"]
    loader_args = {
        "batch_size": int(settings["batch_size_sequences"]),
        "shuffle": False,
        "num_workers": 0,
        "collate_fn": collate_advio_sequences,
    }
    train_loader = DataLoader(train_dataset, **loader_args)
    validation_loader = DataLoader(validation_dataset, **loader_args)
    seed_everything(seed, deterministic=True)
    native_path, _ = _native_paths(output_root, "bounded_residual_rate", fold_id, seed)
    native = torch.load(native_path, map_location="cpu", weights_only=False)["provenance"]
    alpha = float(native["alpha_source_only"])
    b_max = float(native["b_max_mps_source_only"])
    model = rate_train._make_model(
        spec={
            "name": "bounded_residual_rate",
            "kind": "bounded_residual_rate",
            "centered_target": False,
            "feature_ablation": [],
        },
        normalizer=normalizer,
        alpha=alpha,
        b_max=b_max,
        backbone="barometer_mlp",
    )
    device = torch.device("cuda")
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    checkpoint_path, prediction_path = _artifact_paths(
        output_root, "bounded_residual_rate", fold_id, seed
    )
    run_dir = checkpoint_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "phase": "11.7",
        "model": "bounded_residual_rate",
        "parameterization": "bounded_residual_rate",
        "backbone": "barometer_mlp",
        "train_rate": "causal_0p5hz",
        "sampling_strategy": "causal_last_observation",
        "fold_id": fold_id,
        "train_groups": fold["train_groups"],
        "validation_groups": fold["validation_groups"],
        "test_groups_not_loaded": True,
        "test_labels_used_for_model_selection": False,
        "split_sha256": config["frozen_split_sha256"],
        "normalizer_state_hash": normalizer.state_hash,
        "normalizer_train_groups": list(normalizer.train_groups),
        "seed": seed,
        "alpha_source_only": alpha,
        "b_max_mps_source_only": b_max,
        "q_max_policy": "fixed_from_matching_native_fold_checkpoint",
        "source_native_checkpoint_sha256": _sha256(native_path),
        "architecture_sha256": _architecture_hash("bounded_residual_rate"),
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump({"phase11_7": config, "provenance": provenance}, sort_keys=False)
    )
    history: list[dict[str, float | int]] = []
    best_score, best_epoch, bad_epochs, start_epoch = float("inf"), -1, 0, 0
    last = run_dir / "last_checkpoint.pt"
    if resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state["provenance"] != provenance:
            raise RuntimeError("resume provenance mismatch")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        history = list(state["history"])
        best_score = float(state["best_score"])
        best_epoch = int(np.argmin([row["validation_total"] for row in history]))
        bad_epochs = max(0, int(state["epoch"]) - best_epoch)
        start_epoch = int(state["epoch"]) + 1
        rate_train.restore_rng_state(state["rng_state"])
    weights = Phase6LossWeights(**settings["loss"])
    for epoch in range(start_epoch, int(settings["epochs"])):
        train_metric = rate_train._epoch(
            model,
            train_loader,
            device=device,
            weights=weights,
            optimizer=optimizer,
            centered_training_target=False,
            gradient_clip_norm=float(settings["gradient_clip_norm"]),
        )
        validation_metric = rate_train._epoch(
            model,
            validation_loader,
            device=device,
            weights=weights,
            optimizer=None,
            centered_training_target=False,
            gradient_clip_norm=float(settings["gradient_clip_norm"]),
        )
        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metric.items()},
            **{f"validation_{key}": value for key, value in validation_metric.items()},
        }
        history.append(row)
        if validation_metric["total"] < best_score:
            best_score, best_epoch, bad_epochs = validation_metric["total"], epoch, 0
            rate_train._save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                history=history,
                provenance=provenance,
                best_score=best_score,
            )
        else:
            bad_epochs += 1
        rate_train._save_checkpoint(
            last,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            history=history,
            provenance=provenance,
            best_score=best_score,
        )
        if bad_epochs >= int(settings["patience"]):
            break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    prediction = rate_train._predict(model, validation_loader, device=device)
    bias_raw = float(
        (prediction["target_residual_m"] - prediction["predicted_residual_m"]).sum()
        / prediction["delta_t_s"].sum()
    )
    bias = float(np.clip(bias_raw, -b_max, b_max))
    prediction["predicted_residual_val_bias_corrected_m"] = (
        prediction["predicted_residual_m"] + bias * prediction["delta_t_s"]
    )
    prediction.to_parquet(prediction_path, index=False)
    (run_dir / "validation_bias_correction.json").write_text(
        json.dumps(
            {
                "fit_split_role": "validation",
                "fit_groups": fold["validation_groups"],
                "global_bias_rate_raw_mps": bias_raw,
                "global_bias_rate_frozen_mps": bias,
                "clip_bound_from_matching_native_checkpoint_mps": b_max,
                "test_used": False,
            },
            indent=2,
        )
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "epochs_completed": len(history),
                "best_epoch": best_epoch,
                "best_validation_composite": best_score,
                "validation_prediction_rows": len(prediction),
                "test_split_loaded": False,
            },
            indent=2,
        )
    )


def run_job(config: dict[str, Any], job_id: str, *, resume: bool) -> None:
    parts = job_id.split("__")
    if len(parts) != 4 or parts[0] != "causal_0p5hz":
        raise ValueError("only registered 0.5 Hz jobs may be trained")
    _, model, fold_id, seed_text = parts
    if not seed_text.startswith("seed_"):
        raise ValueError("invalid job seed")
    seed = int(seed_text.removeprefix("seed_"))
    if model not in config["models"] or fold_id not in config["folds"] or seed not in config["seeds"]:
        raise ValueError("job is outside the preregistered grid")
    split = yaml.safe_load((PROJECT_ROOT / config["frozen_split"]).read_text())
    fold = next(item for item in split["folds"] if item["fold_id"] == fold_id)
    if model == "barometer_mlp_direct":
        _train_direct(config, fold, seed, resume=resume)
    elif model == "bounded_residual_rate":
        _train_rate(config, fold, seed, resume=resume)
    else:
        raise ValueError("unregistered model")


def run_all(config: dict[str, Any], config_path: Path, *, max_jobs: int | None) -> None:
    paths = _paths()
    output_root = Path(paths["output_root"])
    manifest_path = output_root / "manifests/phase11_7_experiment_manifest.csv"
    manifest = prepare_manifest(config, config_path)
    pending = manifest.loc[
        manifest["new_training_job"] & ~manifest["status"].eq("completed")
    ]
    if max_jobs is not None:
        pending = pending.head(max_jobs)
    for index, job in pending.iterrows():
        stdout = Path(job["stdout_path"])
        stderr = Path(job["stderr_path"])
        stdout.parent.mkdir(parents=True, exist_ok=True)
        manifest.loc[index, ["status", "start_time_utc", "failure_reason"]] = [
            "running",
            _now(),
            "",
        ]
        manifest.to_csv(manifest_path, index=False)
        command = [
            str(PROJECT_ROOT / ".venv/bin/python"),
            str(Path(__file__).resolve()),
            "--config",
            str(config_path),
            "--job-id",
            str(job["job_id"]),
            "--resume",
        ]
        with stdout.open("a") as out, stderr.open("a") as err:
            completed = subprocess.run(command, cwd=PROJECT_ROOT, stdout=out, stderr=err)
        checkpoint = Path(job["checkpoint_path"])
        prediction = Path(job["prediction_path"])
        success = completed.returncode == 0 and checkpoint.exists() and prediction.exists()
        manifest.loc[index, "status"] = "completed" if success else "failed"
        manifest.loc[index, "end_time_utc"] = _now()
        manifest.loc[index, "exit_code"] = completed.returncode
        manifest.loc[index, "checkpoint_sha256"] = _sha256(checkpoint)
        manifest.loc[index, "prediction_sha256"] = _sha256(prediction)
        manifest.loc[index, "failure_reason"] = "" if success else "see stderr log"
        manifest.to_csv(manifest_path, index=False)
        if not success:
            raise RuntimeError(f"training job failed: {job['job_id']}")


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.job_id:
        run_job(config, args.job_id, resume=args.resume)
    elif args.run_all:
        run_all(config, args.config, max_jobs=args.max_jobs)
    elif args.prepare:
        manifest = prepare_manifest(config, args.config)
        print(
            json.dumps(
                {
                    "logical_jobs": len(manifest),
                    "new_training_jobs": int(manifest["new_training_job"].sum()),
                    "native_reuse_jobs": int((~manifest["new_training_job"]).sum()),
                    "cap": config["budget"]["maximum_new_fold_seed_jobs"],
                },
                indent=2,
            )
        )
    else:
        raise SystemExit("choose --prepare, --run-all, or --job-id")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

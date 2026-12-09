#!/usr/bin/env python3
"""Train or import the matched Phase 12C factorial checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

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
from barofusion.models.factorial_residual import (
    FACTORIAL_SPECS,
    FactorialResidualModel,
)
from barofusion.preprocessing.normalization import NormalizerState
from barofusion.training.losses import Phase6LossWeights, phase6_residual_loss
from barofusion.training.trainer import (
    capture_rng_state,
    move_batch_to_device,
    restore_rng_state,
)
from barofusion.utils.reproducibility import seed_everything

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase12c_factorial.yaml"
MANIFEST_COLUMNS = [
    "job_id",
    "condition",
    "time_scaled",
    "bounded",
    "fold",
    "seed",
    "train_rate",
    "status",
    "checkpoint_path",
    "checkpoint_sha256",
    "validation_prediction_path",
    "validation_prediction_sha256",
    "output_bound",
    "output_bound_unit",
    "bound_source_hash",
    "normalizer_path",
    "normalizer_state_hash",
    "architecture_sha256",
    "training_signature_sha256",
    "legacy_source_checkpoint",
    "legacy_source_checkpoint_sha256",
    "reused_legacy_checkpoint",
    "test_loaded_for_selection",
    "start_time_utc",
    "end_time_utc",
    "failure_reason",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument("--job-id")
    parser.add_argument(
        "--artifact-only",
        action="store_true",
        help=(
            "Run one explicit job without touching the shared manifest; use for "
            "disjoint parallel workers, then rebuild once with --prepare."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def phase12c_root(output_root: Path) -> Path:
    root = output_root / "phase12c"
    for name in ("checkpoints", "metrics", "tables", "figures", "audits", "logs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def rate_view(
    output_root: Path, processed_root: Path, train_rate: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if train_rate == "native":
        root = processed_root / "indexes"
        return (
            pd.read_parquet(root / "baro_events.parquet"),
            pd.read_parquet(root / "advio_event_horizons.parquet"),
            pd.read_parquet(root / "advio_time_horizons.parquet"),
        )
    root = output_root / "phase11_7/rate_views"
    return (
        pd.read_parquet(root / "causal_0p5hz_events.parquet"),
        pd.read_parquet(root / "causal_0p5hz_event_horizons.parquet"),
        pd.read_parquet(root / "causal_0p5hz_time_horizons.parquet"),
    )


def normalizer_file(output_root: Path, train_rate: str, fold: str) -> Path:
    if train_rate == "native":
        return output_root / "audits/normalizers" / f"{fold}.json"
    return (
        output_root
        / "audits/normalizers_phase11_7/causal_0p5hz"
        / f"{fold}.json"
    )


def datasets(
    *,
    output_root: Path,
    processed_root: Path,
    train_rate: str,
    fold: dict[str, Any],
    normalizer: NormalizerState,
) -> tuple[ADVIOSequenceDataset, ADVIOSequenceDataset, pd.DataFrame]:
    events, event_horizons, time_horizons = rate_view(
        output_root, processed_root, train_rate
    )
    common = {
        "events": events,
        "event_horizons": event_horizons,
        "time_horizons": time_horizons,
        "processed_root": processed_root,
        "normalizer": normalizer,
        "barometer_only": True,
        "cache_items": True,
    }
    return (
        ADVIOSequenceDataset(allowed_sequence_ids=fold["train_groups"], **common),
        ADVIOSequenceDataset(allowed_sequence_ids=fold["validation_groups"], **common),
        events,
    )


def eligible_source(events: pd.DataFrame, train_groups: list[str]) -> pd.DataFrame:
    return events.loc[
        events["dataset_id"].eq("ADVIO")
        & events["event_training_valid"].fillna(False)
        & events["target_available"].fillna(False)
        & events["sequence_id"].isin(train_groups)
    ].copy()


def source_hash(frame: pd.DataFrame) -> str:
    columns = [
        "sequence_id",
        "baro_event_index",
        "delta_t_s",
        "residual_target_m",
    ]
    payload = (
        frame[columns]
        .sort_values(["sequence_id", "baro_event_index"])
        .to_csv(index=False, float_format="%.17g", lineterminator="\n")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def output_bound(
    *,
    condition: str,
    fold: str,
    train_rate: str,
    source: pd.DataFrame,
    config: dict[str, Any],
    qmax: pd.DataFrame,
) -> tuple[float | None, str, str, dict[str, Any]]:
    if not FACTORIAL_SPECS[condition]["bounded"]:
        return None, "not_applicable", source_hash(source), {"rule": "unbounded"}
    if condition == "direct_bounded":
        rule = config["bound_rules"]["direct_bounded"]
        values = np.abs(source["residual_target_m"].to_numpy(float))
        bound = float(
            np.quantile(
                values,
                float(rule["quantile"]),
                method=str(rule["quantile_method"]),
            )
        )
        return bound, "m/event-indexed increment", source_hash(source), dict(rule)
    selected = qmax.loc[
        qmax["fold"].eq(fold) & qmax["train_rate"].eq(train_rate)
    ]
    if len(selected) != len(config["seeds"]):
        raise RuntimeError(f"missing audited q_max rows for {fold}/{train_rate}")
    values = selected["clipped_qmax"].astype(float).unique()
    if len(values) != 1:
        raise RuntimeError("audited q_max is not seed-independent")
    return (
        float(values[0]),
        "m/s",
        str(selected.iloc[0]["source_hash"]),
        dict(config["bound_rules"]["rate_bounded"]),
    )


def model_settings(config: dict[str, Any]) -> dict[str, Any]:
    loaded = yaml.safe_load((PROJECT_ROOT / config["model_config"]).read_text())
    return {"event_feature_dim": len(PHASE6_EVENT_FEATURE_NAMES), **loaded["model"]}


def make_model(
    *,
    condition: str,
    bound: float | None,
    normalizer: NormalizerState,
    settings: dict[str, Any],
) -> FactorialResidualModel:
    delta_t = normalizer.statistics["delta_t_s"]
    return FactorialResidualModel(
        condition=condition,
        event_feature_dim=int(settings["event_feature_dim"]),
        delta_t_mean_s=float(delta_t.mean),
        delta_t_std_s=float(delta_t.std),
        output_bound=bound,
        imu_channels=tuple(settings["imu_channels"]),
        imu_kernel_size=int(settings["imu_kernel_size"]),
        imu_dropout=float(settings["imu_dropout"]),
        barometer_hidden=int(settings["barometer_hidden"]),
        event_gru_hidden=int(settings["event_gru_hidden"]),
        head_hidden=int(settings["head_hidden"]),
    )


class Phase12CTrainer:
    def __init__(
        self,
        model: FactorialResidualModel,
        optimizer: torch.optim.Optimizer,
        *,
        device: torch.device,
        weights: Phase6LossWeights,
        output_dir: Path,
        provenance: dict[str, Any],
        gradient_clip_norm: float,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.weights = weights
        self.output_dir = output_dir
        self.provenance = provenance
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.history: list[dict[str, Any]] = []
        self.best_score = float("inf")
        self.best_epoch = -1
        self.bad_epochs = 0
        self.start_epoch = 0

    def run_epoch(
        self, loader: Iterable[dict[str, Any]], *, training: bool
    ) -> dict[str, float]:
        self.model.train(training)
        totals = {name: [] for name in ("total", "event", "event_horizon", "time_horizon")}
        norms: list[float] = []
        clipped: list[bool] = []
        for original in loader:
            batch = move_batch_to_device(original, self.device)
            with torch.set_grad_enabled(training):
                output = self.model(
                    imu_values=batch["imu_values"],
                    imu_mask=batch["imu_mask"],
                    event_features=batch["event_features"],
                    event_mask=batch["event_mask"],
                )
                loss = phase6_residual_loss(
                    output.residual_mean,
                    batch["target_residual"],
                    batch["event_mask"],
                    original["event_horizons"],
                    original["time_horizons"],
                    self.weights,
                )
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.total.backward()
                    norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.gradient_clip_norm
                        ).detach().cpu()
                    )
                    norms.append(norm)
                    clipped.append(norm > self.gradient_clip_norm)
                    self.optimizer.step()
            for name in totals:
                totals[name].append(float(getattr(loss, name).detach().cpu()))
        result = {name: float(np.mean(values)) for name, values in totals.items()}
        if training:
            result["gradient_norm_mean"] = float(np.mean(norms))
            result["gradient_clipping_frequency"] = float(np.mean(clipped))
        return result

    def payload(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "history": self.history,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "rng_state": capture_rng_state(),
            "provenance": self.provenance,
        }

    def save(self, path: Path, epoch: int) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.payload(epoch), temporary)
        temporary.replace(path)

    def resume(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        saved_provenance = checkpoint["provenance"]
        if saved_provenance != self.provenance:
            ignored = {"code_commit", "resumed_from_code_commit"}
            saved_protocol = {
                key: value
                for key, value in saved_provenance.items()
                if key not in ignored
            }
            current_protocol = {
                key: value
                for key, value in self.provenance.items()
                if key not in ignored
            }
            if saved_protocol != current_protocol:
                raise RuntimeError("resume provenance mismatch")
            self.provenance["resumed_from_code_commit"] = saved_provenance.get(
                "code_commit"
            )
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.history = list(checkpoint["history"])
        self.best_score = float(checkpoint["best_score"])
        self.best_epoch = int(checkpoint["best_epoch"])
        self.bad_epochs = int(checkpoint["bad_epochs"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        restore_rng_state(checkpoint["rng_state"])

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        *,
        maximum_epochs: int,
        patience: int,
    ) -> None:
        for epoch in range(self.start_epoch, int(maximum_epochs)):
            train = self.run_epoch(train_loader, training=True)
            validation = self.run_epoch(validation_loader, training=False)
            row = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train.items()},
                **{f"validation_{key}": value for key, value in validation.items()},
            }
            self.history.append(row)
            if validation["total"] < self.best_score:
                self.best_score = validation["total"]
                self.best_epoch = epoch
                self.bad_epochs = 0
                self.save(self.output_dir / "best_checkpoint.pt", epoch)
            else:
                self.bad_epochs += 1
            self.save(self.output_dir / "last_checkpoint.pt", epoch)
            (self.output_dir / "validation_history.json").write_text(
                json.dumps(self.history, indent=2)
            )
            if self.bad_epochs >= int(patience):
                break


def predict(
    model: FactorialResidualModel, loader: DataLoader, *, device: torch.device
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for original in loader:
            batch = move_batch_to_device(original, device)
            output = model(
                imu_values=batch["imu_values"],
                imu_mask=batch["imu_mask"],
                event_features=batch["event_features"],
                event_mask=batch["event_mask"],
            )
            for batch_index, sequence in enumerate(original["sequence_id"]):
                count = int(original["event_mask"][batch_index].sum())
                for position in range(count):
                    rows.append(
                        {
                            "sequence_id": str(sequence),
                            "event_index": int(original["event_index"][batch_index, position]),
                            "timestamp_s": float(original["timestamp_s"][batch_index, position]),
                            "delta_t_s": float(original["delta_t_s"][batch_index, position]),
                            "physical_delta_height_m": float(original["physical_delta_height"][batch_index, position]),
                            "reference_delta_height_m": float(original["reference_delta_height"][batch_index, position]),
                            "target_residual_m": float(original["target_residual"][batch_index, position]),
                            "predicted_residual_m": float(output.residual_mean[batch_index, position].cpu()),
                            "raw_output": float(output.raw_output[batch_index, position].cpu()),
                            "normalized_output": float(output.normalized_output[batch_index, position].cpu()),
                            "saturation_90": bool(output.saturation_mask_90[batch_index, position].cpu()),
                        }
                    )
    return pd.DataFrame(rows)


def legacy_checkpoint(
    output_root: Path, config: dict[str, Any], train_rate: str, fold: str, seed: int
) -> Path:
    template = config["legacy_direct_reuse"][f"{train_rate}_template"]
    return output_root / str(template).format(fold=fold, seed=seed).removeprefix("outputs/")


def assert_legacy_training_match(snapshot: Path, config: dict[str, Any], train_rate: str) -> None:
    loaded = yaml.safe_load(snapshot.read_text())
    legacy = (
        loaded["experiment"]
        if train_rate == "native"
        else loaded["phase11_7"]["training"]["direct"]
    )
    current = config["training"]
    pairs = {
        "batch_size_sequences": current["batch_size_sequences"],
        "epochs": current["maximum_epochs"],
        "patience": current["patience"],
        "learning_rate": current["learning_rate"],
        "weight_decay": current["weight_decay"],
        "gradient_clip_norm": current["gradient_clip_norm"],
    }
    for key, value in pairs.items():
        if legacy[key] != value:
            raise RuntimeError(f"legacy direct training mismatch for {key}")
    if legacy["loss"] != current["loss"]:
        raise RuntimeError("legacy direct loss mismatch")


def import_legacy_direct(
    *,
    source: Path,
    destination: Path,
    model: FactorialResidualModel,
    provenance: dict[str, Any],
) -> None:
    legacy = torch.load(source, map_location="cpu", weights_only=False)
    mapped = {f"backbone.{key}": value for key, value in legacy["model_state"].items()}
    model.load_state_dict(mapped, strict=True)
    payload = {
        "epoch": int(legacy["epoch"]),
        "model_state": model.state_dict(),
        "optimizer_state": legacy.get("optimizer_state", {}),
        "history": legacy.get("history", []),
        "best_score": float(legacy["best_score"]),
        "best_epoch": int(legacy.get("best_epoch", legacy["epoch"])),
        "bad_epochs": int(legacy.get("bad_epochs", 0)),
        "rng_state": legacy.get("rng_state"),
        "provenance": provenance,
    }
    torch.save(payload, destination)


def prepare_manifest(
    *,
    output_root: Path,
    config: dict[str, Any],
    split: dict[str, Any],
    persist: bool = True,
) -> pd.DataFrame:
    root = phase12c_root(output_root)
    existing_path = root / "metrics/factorial_training_manifest.csv"
    previous = (
        pd.read_csv(existing_path)
        if persist and existing_path.exists()
        else pd.DataFrame()
    )
    rows = []
    for condition in config["conditions"]:
        for train_rate in config["train_rates"]:
            for fold in config["folds"]:
                for seed in map(int, config["seeds"]):
                    job_id = f"{condition}__{train_rate}__{fold}__seed_{seed}"
                    run_dir = root / "checkpoints" / condition / train_rate / fold / f"seed_{seed}"
                    checkpoint = run_dir / "best_checkpoint.pt"
                    prediction = run_dir / "validation_predictions.parquet"
                    source = legacy_checkpoint(output_root, config, train_rate, fold, seed) if condition == "direct_unbounded" else Path("")
                    artifact_complete = checkpoint.exists() and prediction.exists()
                    artifact_metadata: dict[str, Any] = {}
                    if artifact_complete:
                        saved = torch.load(
                            checkpoint, map_location="cpu", weights_only=False
                        )
                        saved_provenance = saved["provenance"]
                        artifact_metadata = {
                            "output_bound": saved_provenance.get("output_bound"),
                            "output_bound_unit": saved_provenance["output_bound_unit"],
                            "bound_source_hash": saved_provenance["bound_source_hash"],
                            "normalizer_path": saved_provenance["normalizer_path"],
                            "normalizer_state_hash": saved_provenance["normalizer_state_hash"],
                            "architecture_sha256": saved_provenance["architecture_sha256"],
                            "training_signature_sha256": saved_provenance[
                                "training_signature_sha256"
                            ],
                            "legacy_source_checkpoint_sha256": saved_provenance.get(
                                "legacy_source_checkpoint_sha256", ""
                            ),
                            "reused_legacy_checkpoint": bool(
                                saved_provenance["reused_legacy_checkpoint"]
                            ),
                            "test_loaded_for_selection": False,
                        }
                    row = {
                            "job_id": job_id,
                            "condition": condition,
                            **FACTORIAL_SPECS[condition],
                            "fold": fold,
                            "seed": seed,
                            "train_rate": train_rate,
                            "status": "completed" if artifact_complete else "pending",
                            "checkpoint_path": str(checkpoint),
                            "checkpoint_sha256": sha256_file(checkpoint),
                            "validation_prediction_path": str(prediction),
                            "validation_prediction_sha256": sha256_file(prediction),
                            "output_bound": np.nan,
                            "output_bound_unit": "",
                            "bound_source_hash": "",
                            "normalizer_path": "",
                            "normalizer_state_hash": "",
                            "architecture_sha256": "",
                            "training_signature_sha256": canonical_hash(config["training"]),
                            "legacy_source_checkpoint": str(source) if condition == "direct_unbounded" else "",
                            "legacy_source_checkpoint_sha256": sha256_file(source) if condition == "direct_unbounded" else "",
                            "reused_legacy_checkpoint": condition == "direct_unbounded",
                            "test_loaded_for_selection": False,
                            "start_time_utc": "",
                            "end_time_utc": "",
                            "failure_reason": "",
                        }
                    row.update(artifact_metadata)
                    rows.append(row)
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if len(previous):
        previous = previous.set_index("job_id")
        for index, row in manifest.iterrows():
            if row.job_id in previous.index and previous.loc[row.job_id, "status"] == "completed":
                for column in MANIFEST_COLUMNS:
                    if column == "job_id":
                        continue
                    manifest.loc[index, column] = previous.loc[row.job_id, column]
    if len(manifest) != 120:
        raise RuntimeError(f"factorial manifest must contain 120 jobs, got {len(manifest)}")
    if persist:
        manifest.to_csv(existing_path, index=False)
    return manifest


def run_job(
    *,
    row: pd.Series,
    config: dict[str, Any],
    split: dict[str, Any],
    output_root: Path,
    processed_root: Path,
    qmax: pd.DataFrame,
    device: torch.device,
    resume: bool,
) -> dict[str, Any]:
    condition = str(row.condition)
    train_rate = str(row.train_rate)
    fold_id = str(row.fold)
    seed = int(row.seed)
    fold = next(item for item in split["folds"] if item["fold_id"] == fold_id)
    normalizer_path = normalizer_file(output_root, train_rate, fold_id)
    normalizer = NormalizerState.load(normalizer_path)
    if set(normalizer.train_groups) != set(fold["train_groups"]):
        raise RuntimeError("normalizer/train fold mismatch")
    train_dataset, validation_dataset, events = datasets(
        output_root=output_root,
        processed_root=processed_root,
        train_rate=train_rate,
        fold=fold,
        normalizer=normalizer,
    )
    source = eligible_source(events, fold["train_groups"])
    bound, bound_unit, bound_hash, bound_rule = output_bound(
        condition=condition,
        fold=fold_id,
        train_rate=train_rate,
        source=source,
        config=config,
        qmax=qmax,
    )
    seed_metadata = seed_everything(seed, deterministic=True)
    settings = model_settings(config)
    model = make_model(
        condition=condition,
        bound=bound,
        normalizer=normalizer,
        settings=settings,
    )
    architecture_hash = canonical_hash(model.architecture_signature)
    run_dir = Path(row.checkpoint_path).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "phase": "12C",
        "condition": condition,
        **FACTORIAL_SPECS[condition],
        "fold_id": fold_id,
        "seed": seed,
        "train_rate": train_rate,
        "train_groups": fold["train_groups"],
        "validation_groups": fold["validation_groups"],
        "test_groups_not_loaded": True,
        "test_labels_used_for_selection": False,
        "output_bound": bound,
        "output_bound_unit": bound_unit,
        "bound_rule": bound_rule,
        "bound_source_hash": bound_hash,
        "normalizer_path": str(normalizer_path),
        "normalizer_state_hash": normalizer.state_hash,
        "architecture_sha256": architecture_hash,
        "parameter_count": model.parameter_count,
        "training_settings": config["training"],
        "training_signature_sha256": canonical_hash(config["training"]),
        "seed_metadata": seed_metadata,
        "frozen_base_commit": config["frozen_base_commit"],
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip(),
    }
    loader_args = {
        "batch_size": int(config["training"]["batch_size_sequences"]),
        "shuffle": bool(config["training"]["shuffle"]),
        "num_workers": 0,
        "collate_fn": collate_advio_sequences,
    }
    train_loader = DataLoader(train_dataset, **loader_args)
    validation_loader = DataLoader(validation_dataset, **loader_args)
    checkpoint_path = Path(row.checkpoint_path)
    legacy = Path(str(row.legacy_source_checkpoint)) if condition == "direct_unbounded" else None
    if condition == "direct_unbounded":
        if legacy is None or not legacy.exists():
            raise RuntimeError("required matched legacy direct checkpoint is missing")
        assert_legacy_training_match(legacy.parent / "config_snapshot.yaml", config, train_rate)
        provenance["reused_legacy_checkpoint"] = True
        provenance["legacy_source_checkpoint"] = str(legacy)
        provenance["legacy_source_checkpoint_sha256"] = sha256_file(legacy)
        import_legacy_direct(
            source=legacy,
            destination=checkpoint_path,
            model=model,
            provenance=provenance,
        )
    else:
        provenance["reused_legacy_checkpoint"] = False
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
        )
        trainer = Phase12CTrainer(
            model,
            optimizer,
            device=device,
            weights=Phase6LossWeights(**config["training"]["loss"]),
            output_dir=run_dir,
            provenance=provenance,
            gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
        )
        if resume and (run_dir / "last_checkpoint.pt").exists():
            trainer.resume(run_dir / "last_checkpoint.pt")
        trainer.fit(
            train_loader,
            validation_loader,
            maximum_epochs=int(config["training"]["maximum_epochs"]),
            patience=int(config["training"]["patience"]),
        )
        model = trainer.model
    loaded = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(loaded["model_state"])
    model = model.to(device).eval()
    validation_prediction = predict(model, validation_loader, device=device)
    validation_path = run_dir / "validation_predictions.parquet"
    validation_prediction.to_parquet(validation_path, index=False)
    summary = {
        "condition": condition,
        "train_rate": train_rate,
        "fold": fold_id,
        "seed": seed,
        "epochs_completed": len(loaded.get("history", [])),
        "best_epoch": int(loaded.get("best_epoch", loaded["epoch"])),
        "best_validation_total": float(loaded["best_score"]),
        "output_bound": bound,
        "output_bound_unit": bound_unit,
        "parameter_count": model.parameter_count,
        "validation_prediction_rows": len(validation_prediction),
        "test_loaded_for_selection": False,
        "reused_legacy_checkpoint": condition == "direct_unbounded",
    }
    (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump({"phase12c": config, "provenance": provenance}, sort_keys=False)
    )
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return {
        "status": "completed",
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "validation_prediction_sha256": sha256_file(validation_path),
        "output_bound": bound,
        "output_bound_unit": bound_unit,
        "bound_source_hash": bound_hash,
        "normalizer_path": str(normalizer_path),
        "normalizer_state_hash": normalizer.state_hash,
        "architecture_sha256": architecture_hash,
        "legacy_source_checkpoint_sha256": sha256_file(legacy) if legacy else "",
        "reused_legacy_checkpoint": condition == "direct_unbounded",
        "test_loaded_for_selection": False,
        "failure_reason": "",
    }


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = machine_paths()
    output_root = Path(paths["output_root"])
    processed_root = Path(paths["processed_root"])
    root = phase12c_root(output_root)
    split_path = PROJECT_ROOT / config["frozen_split"]
    if sha256_file(split_path) != config["frozen_split_sha256"]:
        raise RuntimeError("frozen split hash mismatch")
    split = yaml.safe_load(split_path.read_text())
    qmax_path = root / "metrics/qmax_values.csv"
    if not qmax_path.exists():
        raise RuntimeError("run q_max audit before factorial training")
    qmax = pd.read_csv(qmax_path)
    manifest_path = root / "metrics/factorial_training_manifest.csv"
    if args.artifact_only and not args.job_id:
        raise ValueError("--artifact-only requires one explicit --job-id")
    manifest = prepare_manifest(
        output_root=output_root,
        config=config,
        split=split,
        persist=not args.artifact_only,
    )
    if args.prepare and not args.run_all and not args.job_id:
        print(json.dumps({"jobs": len(manifest), "pending": int(manifest.status.ne("completed").sum())}, indent=2))
        return 0
    selected = manifest.loc[manifest.status.ne("completed")].copy()
    if args.job_id:
        selected = manifest.loc[manifest.job_id.eq(args.job_id)].copy()
    elif not args.run_all:
        raise ValueError("specify --prepare, --run-all, or --job-id")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA is unavailable")
    for selected_row in selected.itertuples(index=False):
        index = manifest.index[manifest.job_id.eq(selected_row.job_id)][0]
        manifest.loc[index, "start_time_utc"] = now()
        if not args.artifact_only:
            manifest.to_csv(manifest_path, index=False)
        try:
            updates = run_job(
                row=manifest.loc[index],
                config=config,
                split=split,
                output_root=output_root,
                processed_root=processed_root,
                qmax=qmax,
                device=device,
                resume=args.resume,
            )
            for key, value in updates.items():
                manifest.loc[index, key] = value
        except Exception as error:
            manifest.loc[index, "status"] = "failed"
            manifest.loc[index, "failure_reason"] = f"{type(error).__name__}: {error}"
            (root / "logs" / f"{selected_row.job_id}.traceback.txt").write_text(
                traceback.format_exc()
            )
            manifest.loc[index, "end_time_utc"] = now()
            if not args.artifact_only:
                manifest.to_csv(manifest_path, index=False)
            raise
        manifest.loc[index, "end_time_utc"] = now()
        if not args.artifact_only:
            manifest.to_csv(manifest_path, index=False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(
        json.dumps(
            {
                "jobs": len(manifest),
                "completed": int(manifest.status.eq("completed").sum()),
                "failed": int(manifest.status.eq("failed").sum()),
                "reused": int(
                    (
                        manifest.status.eq("completed")
                        & manifest.reused_legacy_checkpoint.fillna(False).astype(bool)
                    ).sum()
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

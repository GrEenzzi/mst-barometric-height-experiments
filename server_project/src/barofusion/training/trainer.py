"""Deterministic, resumable trainer for Phase 6 residual mean models."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

from barofusion.training.losses import Phase6LossWeights, phase6_residual_loss


TENSOR_BATCH_KEYS = (
    "imu_values",
    "imu_mask",
    "event_features",
    "event_mask",
    "physical_delta_height",
    "reference_delta_height",
    "target_residual",
    "delta_t_s",
    "timestamp_s",
    "event_index",
    "pressure_anomaly_flag",
)


def move_batch_to_device(
    batch: dict[str, Any], device: torch.device
) -> dict[str, Any]:
    moved = dict(batch)
    for key in TENSOR_BATCH_KEYS:
        moved[key] = batch[key].to(device, non_blocking=True)
    return moved


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(
            [cuda_state.cpu() for cuda_state in state["torch_cuda"]]
        )


class Phase6Trainer:
    """Train with validation-only early stopping and epoch-boundary recovery."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        device: torch.device,
        loss_weights: Phase6LossWeights,
        output_dir: str | Path,
        provenance: dict[str, Any],
        gradient_clip_norm: float = 5.0,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.loss_weights = loss_weights
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.provenance = copy.deepcopy(provenance)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.history: list[dict[str, float | int]] = []
        self.start_epoch = 0
        self.best_score = float("inf")
        self.best_epoch = -1
        self.bad_epochs = 0

    def _run_epoch(
        self,
        loader: Iterable[dict[str, Any]],
        *,
        training: bool,
        max_batches: int | None = None,
    ) -> dict[str, float]:
        self.model.train(training)
        totals: dict[str, list[float]] = {
            "total": [],
            "event": [],
            "event_horizon": [],
            "time_horizon": [],
        }
        for batch_index, original in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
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
                    self.loss_weights,
                )
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.total.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_norm
                    )
                    self.optimizer.step()
            for name in totals:
                totals[name].append(float(getattr(loss, name).detach().cpu()))
        if not totals["total"]:
            raise ValueError("training/evaluation loader produced no batches")
        return {name: float(np.mean(values)) for name, values in totals.items()}

    def _checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        return {
            "epoch": int(epoch),
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "history": self.history,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "rng_state": capture_rng_state(),
            "loss_weights": asdict(self.loss_weights),
            "provenance": self.provenance,
        }

    def save_checkpoint(self, path: str | Path, epoch: int) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(self._checkpoint_payload(epoch), temporary)
        temporary.replace(destination)

    def resume(self, path: str | Path) -> None:
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=False
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.history = checkpoint["history"]
        self.best_score = float(checkpoint["best_score"])
        self.best_epoch = int(checkpoint["best_epoch"])
        self.bad_epochs = int(checkpoint["bad_epochs"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        restore_rng_state(checkpoint["rng_state"])

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]],
        validation_loader: Iterable[dict[str, Any]],
        *,
        max_epochs: int,
        patience: int,
        max_train_batches: int | None = None,
        max_validation_batches: int | None = None,
    ) -> list[dict[str, float | int]]:
        """Fit without accepting any test loader or test label argument."""

        last_path = self.output_dir / "last_checkpoint.pt"
        best_path = self.output_dir / "best_checkpoint.pt"
        for epoch in range(self.start_epoch, int(max_epochs)):
            train = self._run_epoch(
                train_loader,
                training=True,
                max_batches=max_train_batches,
            )
            validation = self._run_epoch(
                validation_loader,
                training=False,
                max_batches=max_validation_batches,
            )
            row: dict[str, float | int] = {"epoch": epoch}
            row.update({f"train_{key}": value for key, value in train.items()})
            row.update(
                {f"validation_{key}": value for key, value in validation.items()}
            )
            self.history.append(row)
            score = validation["total"]
            if score < self.best_score:
                self.best_score = score
                self.best_epoch = epoch
                self.bad_epochs = 0
                self.save_checkpoint(best_path, epoch)
            else:
                self.bad_epochs += 1
            self.save_checkpoint(last_path, epoch)
            (self.output_dir / "validation_history.json").write_text(
                json.dumps(self.history, indent=2)
            )
            if self.bad_epochs >= int(patience):
                break
        return self.history


def load_model_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    device: torch.device,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint

"""Resumable Phase 7 trainer with validation-only model selection."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

from barofusion.training.probabilistic_losses import (
    ProbabilisticLossWeights,
    phase7_probabilistic_loss,
)
from barofusion.training.trainer import (
    capture_rng_state,
    move_batch_to_device,
    restore_rng_state,
)


class Phase7Trainer:
    """Train probabilistic models without accepting test data in the API."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        device: torch.device,
        loss_weights: ProbabilisticLossWeights,
        output_dir: str | Path,
        provenance: dict[str, Any],
        strategy: str,
        staged_frozen_epochs: int = 0,
        mean_rmse_reference_m: float | None = None,
        mean_rmse_tolerance_relative: float = 0.01,
        gradient_clip_norm: float = 5.0,
    ) -> None:
        if strategy not in {"joint_scratch", "frozen_mean", "staged_finetune"}:
            raise ValueError(f"unknown training strategy: {strategy}")
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.loss_weights = loss_weights
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.provenance = copy.deepcopy(provenance)
        self.strategy = strategy
        self.staged_frozen_epochs = int(staged_frozen_epochs)
        self.mean_rmse_reference_m = mean_rmse_reference_m
        self.mean_rmse_tolerance_relative = float(mean_rmse_tolerance_relative)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.history: list[dict[str, float | int]] = []
        self.start_epoch = 0
        self.best_score = float("inf")
        self.best_epoch = -1
        self.bad_epochs = 0

    def _configure_trainability(self, epoch: int, training: bool) -> None:
        if self.strategy == "frozen_mean":
            self.model.set_mean_trainable(False)
        elif self.strategy == "staged_finetune":
            self.model.set_mean_trainable(epoch >= self.staged_frozen_epochs)
        else:
            self.model.set_mean_trainable(True)
        self.model.train(training)
        if not training:
            self.model.eval()

    def _run_epoch(
        self,
        loader: Iterable[dict[str, Any]],
        *,
        training: bool,
        epoch: int,
        max_batches: int | None = None,
    ) -> dict[str, float]:
        self._configure_trainability(epoch, training)
        totals: dict[str, list[float]] = {
            "total": [],
            "event": [],
            "event_horizon": [],
            "time_horizon": [],
            "direct_horizon": [],
        }
        squared_errors: list[np.ndarray] = []
        coverage95: list[np.ndarray] = []
        for batch_index, original in enumerate(loader):
            if max_batches is not None and batch_index >= int(max_batches):
                break
            batch = move_batch_to_device(original, self.device)
            with torch.set_grad_enabled(training):
                output = self.model(
                    imu_values=batch["imu_values"],
                    imu_mask=batch["imu_mask"],
                    event_features=batch["event_features"],
                    event_mask=batch["event_mask"],
                )
                direct_event = self.model.direct_horizon_variances(
                    output.event_representation,
                    original["event_horizons"],
                    family_index=0,
                )
                direct_time = self.model.direct_horizon_variances(
                    output.event_representation,
                    original["time_horizons"],
                    family_index=1,
                )
                loss = phase7_probabilistic_loss(
                    output.residual_mean,
                    batch["target_residual"],
                    output.event_variance_m2,
                    batch["event_mask"],
                    original["event_horizons"],
                    original["time_horizons"],
                    self.loss_weights,
                    event_direct_variances_m2=direct_event,
                    time_direct_variances_m2=direct_time,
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
            valid = batch["event_mask"]
            error = (output.residual_mean - batch["target_residual"])[valid]
            variance = output.event_variance_m2[valid]
            squared_errors.append(error.detach().square().cpu().numpy())
            coverage95.append(
                (error.detach().abs() <= 1.959963984540054 * variance.sqrt())
                .cpu()
                .numpy()
            )
        if not totals["total"]:
            raise ValueError("training/evaluation loader produced no batches")
        result = {name: float(np.mean(values)) for name, values in totals.items()}
        result["mean_rmse_m"] = float(np.sqrt(np.mean(np.concatenate(squared_errors))))
        result["coverage_95"] = float(np.mean(np.concatenate(coverage95)))
        return result

    def _validation_score(self, metrics: dict[str, float]) -> float:
        score = metrics["total"] + 2.0 * abs(metrics["coverage_95"] - 0.95)
        if self.mean_rmse_reference_m is not None:
            limit = self.mean_rmse_reference_m * (1.0 + self.mean_rmse_tolerance_relative)
            score += 20.0 * max(0.0, metrics["mean_rmse_m"] - limit)
        return float(score)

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
            "strategy": self.strategy,
            "provenance": self.provenance,
        }

    def save_checkpoint(self, path: str | Path, epoch: int) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        torch.save(self._checkpoint_payload(epoch), temporary)
        temporary.replace(destination)

    def resume(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint["strategy"] != self.strategy:
            raise ValueError("checkpoint training strategy mismatch")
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
        last_path = self.output_dir / "last_checkpoint.pt"
        best_path = self.output_dir / "best_checkpoint.pt"
        for epoch in range(self.start_epoch, int(max_epochs)):
            train = self._run_epoch(
                train_loader,
                training=True,
                epoch=epoch,
                max_batches=max_train_batches,
            )
            validation = self._run_epoch(
                validation_loader,
                training=False,
                epoch=epoch,
                max_batches=max_validation_batches,
            )
            row: dict[str, float | int] = {"epoch": epoch}
            row.update({f"train_{key}": value for key, value in train.items()})
            row.update({f"validation_{key}": value for key, value in validation.items()})
            row["validation_composite"] = self._validation_score(validation)
            self.history.append(row)
            score = float(row["validation_composite"])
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

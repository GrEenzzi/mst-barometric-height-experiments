#!/usr/bin/env python3
"""Train one causal fixed-window model using inner train/validation only."""

from __future__ import annotations

import argparse
import copy
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import (
    EXPERIMENT_ROOT,
    git_commit,
    load_config,
    load_folds,
    seed_everything,
    sha256_file,
    utc_now,
    worker_seed,
    write_json,
)
from models import WindowOutput, build_model, parameter_count
from window_data import (
    EVENT_FEATURE_NAMES,
    SCALAR_FEATURE_NAMES,
    SensorStore,
    WindowDataset,
    WindowNormalizer,
    attach_feature_lookup,
    collate_windows,
    fit_window_normalizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=(
            "smoke",
            "screening",
            "focused_r1",
            "focused_r2",
            "focused_full",
            "ablation",
            "gate_oof",
        ),
        required=True,
    )
    parser.add_argument("--model", choices=tuple(load_config()["models"]), required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--loss-set", default="L1")
    parser.add_argument(
        "--loss-weights-json",
        help="explicit preregistered ablation weights stored in checkpoint provenance",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--force-linear-head", action="store_true")
    parser.add_argument("--no-imu", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help=(
            "store cached dataset rows compactly; "
            "this changes storage only, not batches or model arithmetic"
        ),
    )
    parser.add_argument(
        "--train-groups-json",
        help="JSON array restricting the fold's inner-training sequences",
    )
    parser.add_argument(
        "--prediction-groups-json",
        help="JSON array held out from a gate-OOF base learner",
    )
    parser.add_argument("--run-tag")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def move(values: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in values.items()
    }


def forward(model: nn.Module, batch: dict[str, Any]) -> WindowOutput:
    return model(
        batch["scalar"],
        batch["events"],
        batch["event_mask"],
        batch["physics"],
        batch["duration"],
    )


def huber(error: torch.Tensor, delta: float) -> torch.Tensor:
    return nn.functional.huber_loss(
        error, torch.zeros_like(error), delta=float(delta), reduction="mean"
    )


def zero_imu_features(batch: dict[str, Any]) -> None:
    scalar_imu_start = len(SCALAR_FEATURE_NAMES) - 3 * 6
    event_imu_start = len(EVENT_FEATURE_NAMES) - 2 * 6
    batch["scalar"][:, scalar_imu_start:] = 0.0
    batch["events"][:, :, event_imu_start:] = 0.0


def main_loss(
    output1: WindowOutput,
    output2: WindowOutput,
    batch1: dict[str, Any],
    *,
    weights: dict[str, float],
    delta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    window = huber(output1.prediction - batch1["target"], delta)
    consistency = huber(output1.prediction - output2.prediction, delta)
    physics = torch.mean(torch.square(output1.residual))
    total = (
        window
        + float(weights["consistency"]) * consistency
        + float(weights["physics"]) * physics
    )
    values = {
        "window": float(window.detach().cpu()),
        "consistency": float(consistency.detach().cpu()),
        "physics_deviation": float(physics.detach().cpu()),
        "total": float(total.detach().cpu()),
    }
    return total, values


def _greedy_chains(frame: pd.DataFrame) -> dict[str, list[str]]:
    selected = frame.loc[
        frame["sampling_view"].eq("native")
        & frame["window_kind"].eq("duration")
        & frame["requested_duration_s"].eq(16.0)
    ]
    chains: dict[str, list[str]] = {}
    for sequence, group in selected.groupby("sequence_id"):
        ordered = group.sort_values("start_source_event_index")
        by_start = {
            int(row.start_source_event_index): row for row in ordered.itertuples(index=False)
        }
        if not by_start:
            continue
        current = min(by_start)
        chain = []
        while current in by_start:
            row = by_start[current]
            chain.append(str(row.window_id))
            next_start = int(row.end_source_event_index)
            if next_start <= current:
                raise AssertionError("non-advancing long-horizon chain")
            current = next_start
        if chain:
            chains[str(sequence)] = chain
    return chains


def prepare_chain_batches(
    train_frame: pd.DataFrame,
    *,
    sensor_root: Path,
    normalizer: Any,
    seed: int,
    preload_features: bool = True,
    sensor_cache_size: int = 32,
    compact_rows: bool = False,
) -> list[dict[str, Any]]:
    native = train_frame.loc[train_frame["sampling_view"].eq("native")].copy()
    dataset = WindowDataset(
        native,
        sensor_root=sensor_root,
        normalizer=normalizer,
        seed=seed,
        training=False,
        view="native",
        duration_only=True,
        train_stride_only=False,
        preload_features=preload_features,
        sensor_cache_size=sensor_cache_size,
        compact_rows=compact_rows,
        paired_views=False,
    )
    index = {window: position for position, window in enumerate(dataset.window_ids)}
    batches = []
    for sequence, chain in sorted(_greedy_chains(native).items()):
        items = [dataset[index[window]] for window in chain]
        if items:
            batch = collate_windows(items)["view1"]
            order = torch.argsort(batch["window_start"])
            for key, value in list(batch.items()):
                if torch.is_tensor(value) and len(value) == len(order):
                    batch[key] = value[order]
                elif isinstance(value, list) and len(value) == len(order):
                    batch[key] = [value[int(item)] for item in order]
            batch["chain_sequence"] = sequence
            batches.append(batch)
    return batches


def chain_loss(
    output: WindowOutput,
    batch: dict[str, Any],
    *,
    weights: dict[str, float],
    delta: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    prediction = output.prediction
    target = batch["target"]
    long_terms = []
    for width in (1, 2, 4):
        for start in range(0, len(prediction) - width + 1, width):
            long_terms.append(
                nn.functional.huber_loss(
                    prediction[start : start + width].sum(),
                    target[start : start + width].sum(),
                    delta=delta,
                )
            )
    long_value = torch.stack(long_terms).mean()
    terminal = nn.functional.huber_loss(
        prediction.sum(), target.sum(), delta=delta
    )
    smooth_terms = []
    for parameter in output.parameters.values():
        if len(parameter) > 1:
            smooth_terms.append(torch.mean(torch.square(torch.diff(parameter))))
    smooth = (
        torch.stack(smooth_terms).mean()
        if smooth_terms
        else torch.zeros((), device=prediction.device)
    )
    total = (
        float(weights["long"]) * long_value
        + float(weights["terminal"]) * terminal
        + float(weights["smooth"]) * smooth
    )
    return total, {
        "long": float(long_value.detach().cpu()),
        "terminal": float(terminal.detach().cpu()),
        "smooth": float(smooth.detach().cpu()),
        "chain_total": float(total.detach().cpu()),
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    no_imu: bool,
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    rows = []
    for original in loader:
        batch = move(original["view1"], device)
        if no_imu:
            zero_imu_features(batch)
        output = forward(model, batch)
        for index, window in enumerate(batch["window_id"]):
            rows.append(
                {
                    "window_id": window,
                    "sequence_id": batch["sequence_id"][index],
                    "sampling_view": batch["sampling_view"][index],
                    "requested_duration_s": float(batch["requested_duration_s"][index].cpu()),
                    "duration_s": float(batch["duration"][index].cpu()),
                    "physics_prediction_m": float(batch["physics"][index].cpu()),
                    "prediction_m": float(output.prediction[index].cpu()),
                    "reference_m": float(batch["target"][index].cpu()),
                    "predicted_residual_m": float(output.residual[index].cpu()),
                    "predicted_variance_m2": float(output.variance[index].cpu()),
                }
            )
    frame = pd.DataFrame(rows)
    if frame.isna().any().any() or not np.isfinite(
        frame.select_dtypes(include=[np.number]).to_numpy(float)
    ).all():
        raise RuntimeError("validation produced a nonfinite result")
    error = frame["prediction_m"] - frame["reference_m"]
    metrics = {
        "rmse_all_m": float(np.sqrt(np.mean(np.square(error)))),
        "mae_all_m": float(np.mean(np.abs(error))),
    }
    for duration in (2, 4, 8, 16):
        selected = frame.loc[frame["requested_duration_s"].eq(float(duration))]
        residual = selected["prediction_m"] - selected["reference_m"]
        metrics[f"rmse_{duration}s_m"] = float(np.sqrt(np.mean(np.square(residual))))
        metrics[f"mae_{duration}s_m"] = float(np.mean(np.abs(residual)))
    return metrics, frame


def main() -> int:
    args = parse_args()
    config = load_config()
    if args.seed not in set(map(int, config["seeds"])):
        raise ValueError("seed is not in the frozen protocol")
    if args.loss_set not in config["loss_sets"]:
        raise ValueError("unknown preregistered loss set")
    seed_everything(args.seed)
    fold = load_folds(config)[args.fold]
    cache_root = EXPERIMENT_ROOT / "cache"
    fold_root = cache_root / "dev" / f"fold_{args.fold}"
    train_path = fold_root / "train_windows.parquet"
    validation_path = fold_root / "validation_windows.parquet"
    if not train_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError("development cache has not been built")
    train_frame = pd.read_parquet(train_path)
    validation_frame = pd.read_parquet(validation_path)
    if set(train_frame["sequence_id"].unique()) != set(fold["train_groups"]):
        raise RuntimeError("training cache role mismatch")
    if set(validation_frame["sequence_id"].unique()) != set(fold["validation_groups"]):
        raise RuntimeError("validation cache role mismatch")
    if set(train_frame["sequence_id"]) & set(validation_frame["sequence_id"]):
        raise RuntimeError("complete-sequence leakage between train and validation")
    effective_train_groups = list(map(str, fold["train_groups"]))
    prediction_groups: list[str] = []
    if args.train_groups_json is not None:
        effective_train_groups = list(map(str, json.loads(args.train_groups_json)))
        if not effective_train_groups:
            raise ValueError("restricted training group list is empty")
        if not set(effective_train_groups) < set(map(str, fold["train_groups"])):
            raise ValueError(
                "restricted training groups must be a strict subset of inner training"
            )
        train_frame = train_frame.loc[
            train_frame["sequence_id"].astype(str).isin(effective_train_groups)
        ].copy()
    if args.prediction_groups_json is not None:
        prediction_groups = list(map(str, json.loads(args.prediction_groups_json)))
        if set(prediction_groups) & set(effective_train_groups):
            raise ValueError("gate-OOF prediction groups leaked into base training")
        if set(prediction_groups) | set(effective_train_groups) != set(
            map(str, fold["train_groups"])
        ):
            raise ValueError("gate-OOF train/prediction groups do not partition inner train")
    if args.stage == "gate_oof" and (
        not args.run_tag or not prediction_groups or args.train_groups_json is None
    ):
        raise ValueError(
            "gate_oof requires run tag and explicit train/prediction group partitions"
        )
    lookup_path = cache_root / "dev/deployment_feature_lookup.parquet"
    if lookup_path.is_file():
        allowed = effective_train_groups + list(fold["validation_groups"])
        lookup = pd.read_parquet(
            lookup_path, filters=[("sequence_id", "in", allowed)]
        )
        train_frame = attach_feature_lookup(train_frame, lookup)
        validation_frame = attach_feature_lookup(validation_frame, lookup)

    run_root = (
        EXPERIMENT_ROOT
        / "checkpoints"
        / args.stage
        / args.model
        / str(fold["fold_id"])
        / f"seed_{args.seed}"
        / args.loss_set
    )
    if args.run_tag:
        run_root = run_root / str(args.run_tag)
    if run_root.exists() and any(run_root.iterdir()) and not args.force:
        raise FileExistsError(f"run exists; refusing overwrite: {run_root}")
    run_root.mkdir(parents=True, exist_ok=True)
    sensor_root = cache_root / "sensors"
    normalizer_path = (
        run_root / "normalizer.json"
        if effective_train_groups != list(map(str, fold["train_groups"]))
        else fold_root / "training_normalizer.json"
    )
    if normalizer_path.is_file():
        normalizer = WindowNormalizer.load(normalizer_path)
        if set(normalizer.train_groups) != set(effective_train_groups):
            raise RuntimeError("cached normalizer group provenance mismatch")
    else:
        normalizer = fit_window_normalizer(
            train_frame,
            SensorStore(sensor_root),
            train_groups=effective_train_groups,
        )
        normalizer.save(normalizer_path)
    source_target = train_frame.loc[
        train_frame["sampling_view"].eq("native")
        & train_frame["window_kind"].eq("duration")
        & train_frame["train_stride_eligible"].fillna(False),
        "residual_target",
    ].to_numpy(float)
    bound = max(
        float(config["heads"]["bounded_minimum_m"]),
        float(np.quantile(np.abs(source_target), float(config["heads"]["bounded_quantile"]))),
    )
    model_spec = copy.deepcopy(config["models"][args.model])
    model = build_model(
        model_spec,
        scalar_dim=len(SCALAR_FEATURE_NAMES),
        event_dim=len(EVENT_FEATURE_NAMES),
        bound_m=bound,
        ppn_config=config["ppn"],
        force_linear_head=args.force_linear_head,
    )
    count = parameter_count(model)
    family = str(model_spec["family"])
    if family in {"wr_tcn", "wr_gru", "w_e2e"} and not 20_000 <= count <= 100_000:
        raise RuntimeError(f"sequence model parameter count outside 20k--100k: {count}")
    device = torch.device(args.device)
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    settings = config["training"]
    epochs = int(
        args.epochs
        if args.epochs is not None
        else settings["smoke_epochs"]
        if args.stage == "smoke"
        else settings["screening_epochs"]
        if args.stage == "screening"
        else settings["focused_epochs"]
    )
    patience = int(
        args.patience
        if args.patience is not None
        else epochs + 1
        if args.stage == "smoke"
        else settings["screening_patience"]
        if args.stage == "screening"
        else settings["focused_patience"]
    )
    train_views = ("native",) if args.native_only else tuple(config["train_views"])
    weights = (
        {key: float(value) for key, value in json.loads(args.loss_weights_json).items()}
        if args.loss_weights_json is not None
        else dict(config["loss_sets"][args.loss_set])
    )
    if set(weights) != {"consistency", "long", "terminal", "physics", "smooth"}:
        raise ValueError("loss weight override has an invalid schema")
    preload_features = True
    sensor_cache_size = 32
    compact_rows = args.low_memory
    paired_training_views = not (
        args.low_memory
        and family.startswith("ppn_")
        and float(weights["consistency"]) == 0.0
    )
    train_dataset = WindowDataset(
        train_frame,
        sensor_root=sensor_root,
        normalizer=normalizer,
        seed=args.seed,
        training=True,
        train_views=train_views,
        keep_probability=tuple(config["thinning_keep_probability"]),
        preload_features=preload_features,
        sensor_cache_size=sensor_cache_size,
        compact_rows=compact_rows,
        paired_views=paired_training_views,
    )
    validation_dataset = WindowDataset(
        validation_frame,
        sensor_root=sensor_root,
        normalizer=normalizer,
        seed=args.seed,
        training=False,
        view="native",
        preload_features=preload_features,
        sensor_cache_size=sensor_cache_size,
        compact_rows=compact_rows,
        paired_views=False,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_windows,
        generator=generator,
        worker_init_fn=worker_seed,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_windows,
    )
    chain_batches = prepare_chain_batches(
        train_frame,
        sensor_root=sensor_root,
        normalizer=normalizer,
        seed=args.seed,
        preload_features=preload_features,
        sensor_cache_size=sensor_cache_size,
        compact_rows=compact_rows,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
    )
    delta = float(settings["huber_delta_m"])
    best_score = math.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0
    history = []
    gradient_norms = []
    clipping = []
    output_min = math.inf
    output_max = -math.inf
    started = utc_now()
    start_clock = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        train_dataset.set_epoch(epoch)
        epoch_losses: list[dict[str, float]] = []
        for original in train_loader:
            batch1 = move(original["view1"], device)
            batch2 = move(original["view2"], device)
            if args.no_imu:
                zero_imu_features(batch1)
                zero_imu_features(batch2)
            output1 = forward(model, batch1)
            output2 = forward(model, batch2) if paired_training_views else output1
            if not torch.isfinite(output1.prediction).all() or not torch.isfinite(
                output2.prediction
            ).all():
                raise FloatingPointError("nonfinite model output")
            loss, values = main_loss(
                output1, output2, batch1, weights=weights, delta=delta
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(settings["gradient_clip_norm"])
                ).detach().cpu()
            )
            if not np.isfinite(norm):
                raise FloatingPointError("nonfinite gradient norm")
            gradient_norms.append(norm)
            clipping.append(norm > float(settings["gradient_clip_norm"]))
            optimizer.step()
            output_min = min(output_min, float(output1.prediction.min().detach().cpu()))
            output_max = max(output_max, float(output1.prediction.max().detach().cpu()))
            epoch_losses.append(values)
        chain_values = []
        model.train()
        for original in chain_batches:
            batch = move(original, device)
            if args.no_imu:
                zero_imu_features(batch)
            output = forward(model, batch)
            loss, values = chain_loss(
                output, batch, weights=weights, delta=delta
            )
            if float(loss.detach().cpu()) > 0:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(settings["gradient_clip_norm"])
                    ).detach().cpu()
                )
                optimizer.step()
                gradient_norms.append(norm)
                clipping.append(norm > float(settings["gradient_clip_norm"]))
            chain_values.append(values)
        validation_metrics, validation_predictions = validate(
            model, validation_loader, device=device, no_imu=args.no_imu
        )
        score = validation_metrics["rmse_16s_m"]
        record = {"epoch": epoch, **validation_metrics}
        for name in epoch_losses[0]:
            record[f"train_{name}"] = float(np.mean([row[name] for row in epoch_losses]))
        if chain_values:
            for name in chain_values[0]:
                record[f"train_{name}"] = float(
                    np.mean([row[name] for row in chain_values])
                )
        history.append(record)
        if score < best_score - 1e-8:
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
            validation_predictions.to_parquet(
                run_root / "validation_predictions.parquet", index=False
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    train_evaluation_dataset = WindowDataset(
        train_frame,
        sensor_root=sensor_root,
        normalizer=normalizer,
        seed=args.seed,
        training=False,
        view="native",
        duration_only=True,
        train_stride_only=True,
        preload_features=preload_features,
        sensor_cache_size=sensor_cache_size,
        compact_rows=compact_rows,
        paired_views=False,
    )
    train_evaluation_loader = DataLoader(
        train_evaluation_dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_windows,
    )
    train_evaluation_metrics, _ = validate(
        model,
        train_evaluation_loader,
        device=device,
        no_imu=args.no_imu,
    )
    elapsed = time.perf_counter() - start_clock
    provenance = {
        "experiment": "accuracy_upgrade",
        "stage": args.stage,
        "model": args.model,
        "model_spec": model_spec,
        "fold": fold["fold_id"],
        "seed": args.seed,
        "loss_set": args.loss_set,
        "loss_weights": weights,
        "git_commit": git_commit(),
        "split_path": str(config["frozen_split"]),
        "split_sha256": config["frozen_split_sha256"],
        "inner_training_sequences": effective_train_groups,
        "inner_validation_sequences": list(fold["validation_groups"]),
        "crossfit_prediction_sequences": prediction_groups,
        "crossfit_base_learner": bool(args.stage == "gate_oof"),
        "outer_test_sequences_loaded": False,
        "perfloc_loaded": False,
        "normalizer_state_hash": normalizer.state_hash,
        "normalizer_path": str(normalizer_path),
        "scalar_features": list(SCALAR_FEATURE_NAMES),
        "event_features": list(EVENT_FEATURE_NAMES),
        "source_training_bound_m": bound,
        "force_linear_head": args.force_linear_head,
        "no_imu": args.no_imu,
        "native_only": args.native_only,
        "low_memory_storage": args.low_memory,
        "sensor_cache_size": sensor_cache_size,
        "compact_dataset_rows": compact_rows,
        "paired_training_views": paired_training_views,
        "parameter_count": count,
        "started_utc": started,
        "finished_utc": utc_now(),
        "training_time_s": elapsed,
        "best_checkpoint_train_rmse_16s_m": float(
            train_evaluation_metrics["rmse_16s_m"]
        ),
        "train_validation_gap_16s_m": float(
            best_score - train_evaluation_metrics["rmse_16s_m"]
        ),
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else 0.0
        ),
        "maximum_resident_set_mb": float(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        ),
        "device": str(device),
    }
    torch.save(
        {
            "model_state": best_state,
            "best_epoch": best_epoch,
            "best_validation_rmse_16s_m": best_score,
            "history": history,
            "normalizer": normalizer.to_dict(),
            "provenance": provenance,
        },
        run_root / "best_checkpoint.pt",
    )
    pd.DataFrame(history).to_csv(run_root / "training_history.csv", index=False)
    summary = {
        **provenance,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_rmse_16s_m": best_score,
        "gradient_norm_mean": float(np.mean(gradient_norms)),
        "gradient_norm_max": float(np.max(gradient_norms)),
        "gradient_clipping_frequency": float(np.mean(clipping)),
        "prediction_min_m": output_min,
        "prediction_max_m": output_max,
        "checkpoint_sha256": sha256_file(run_root / "best_checkpoint.pt"),
        "validation_prediction_sha256": sha256_file(
            run_root / "validation_predictions.parquet"
        ),
    }
    write_json(run_root / "run_summary.json", summary)
    if args.stage == "smoke":
        smoke_root = EXPERIMENT_ROOT / "results/dev/smoke"
        smoke_root.mkdir(parents=True, exist_ok=True)
        write_json(smoke_root / f"{args.model}_fold{args.fold}_seed{args.seed}.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

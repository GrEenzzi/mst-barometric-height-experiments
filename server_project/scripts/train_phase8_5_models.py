#!/usr/bin/env python3
"""ADVIO-only training and validation selection for Phase 8.5."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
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
    build_causal_event_features,
    collate_advio_sequences,
)
from barofusion.evaluation.domain_shift import ood_score, source_domain_statistics
from barofusion.models.rate_invariant_residual import RateInvariantResidualModel
from barofusion.preprocessing.normalization import NormalizerState
from barofusion.training.losses import Phase6LossWeights, phase6_residual_loss
from barofusion.training.trainer import (
    capture_rng_state,
    move_batch_to_device,
    restore_rng_state,
)
from barofusion.utils.reproducibility import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/experiments/phase8_5_domain_diagnostics.yaml",
    )
    parser.add_argument("--fold")
    parser.add_argument("--experiment")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument(
        "--backbone",
        choices=("barometer_mlp", "independent_event", "full"),
        default="barometer_mlp",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--phase11-final",
        action="store_true",
        help="Preserve the frozen Phase 8.5 selection and write held-out predictions.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _experiments(config: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for item in [*config["parameterizations"], *config["feature_diagnostics"]]:
        normalized = dict(item)
        normalized.setdefault("centered_target", False)
        normalized.setdefault("feature_ablation", [])
        result.append(normalized)
    return result


def _source_bounds(
    train: pd.DataFrame, rules: dict[str, Any]
) -> tuple[float, float]:
    residual = train["residual_target_m"].to_numpy(float)
    physical = train["physical_delta_height_m"].to_numpy(float)
    dt = train["delta_t_s"].to_numpy(float)
    usable_scale = np.abs(physical) >= 0.005
    ratio = np.abs(residual[usable_scale] / physical[usable_scale])
    alpha = float(np.quantile(ratio, float(rules["alpha_quantile"])))
    alpha = float(np.clip(alpha, rules["alpha_min"], rules["alpha_max"]))
    rate = np.abs(residual / np.maximum(dt, 1e-3))
    b_max = float(np.quantile(rate, float(rules["b_max_quantile"])))
    b_max = float(np.clip(b_max, rules["b_max_min_mps"], rules["b_max_max_mps"]))
    return alpha, b_max


def _make_model(
    *,
    spec: dict[str, Any],
    normalizer: NormalizerState,
    alpha: float,
    b_max: float,
    backbone: str,
) -> RateInvariantResidualModel:
    settings = yaml.safe_load(
        (PROJECT_ROOT / "configs/models/residual_mean.yaml").read_text()
    )["model"]
    dt = normalizer.statistics["delta_t_s"]
    return RateInvariantResidualModel(
        event_feature_dim=len(PHASE6_EVENT_FEATURE_NAMES),
        parameterization=str(spec["kind"]),
        delta_t_mean_s=dt.mean,
        delta_t_std_s=dt.std,
        alpha=alpha,
        b_max_mps=b_max,
        variant=backbone,
        imu_channels=tuple(settings["imu_channels"]),
        imu_kernel_size=int(settings["imu_kernel_size"]),
        imu_dropout=float(settings["imu_dropout"]),
        barometer_hidden=int(settings["barometer_hidden"]),
        event_gru_hidden=int(settings["event_gru_hidden"]),
        head_hidden=int(settings["head_hidden"]),
    )


def _dataset(
    sequence_ids: list[str],
    *,
    events: pd.DataFrame,
    event_horizons: pd.DataFrame,
    time_horizons: pd.DataFrame,
    processed_root: Path,
    normalizer: NormalizerState,
    feature_ablation: list[str],
    barometer_only: bool,
) -> ADVIOSequenceDataset:
    return ADVIOSequenceDataset(
        events,
        event_horizons,
        time_horizons,
        processed_root,
        allowed_sequence_ids=sequence_ids,
        normalizer=normalizer,
        feature_ablation=tuple(feature_ablation),
        barometer_only=barometer_only,
        cache_items=True,
    )


def _centered_targets(
    target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    count = mask.sum(dim=1, keepdim=True).clamp_min(1)
    mean = (target * mask).sum(dim=1, keepdim=True) / count
    return (target - mean) * mask


def _records_with_targets(
    records: list[list[dict[str, Any]]], target: torch.Tensor
) -> list[list[dict[str, Any]]]:
    transformed: list[list[dict[str, Any]]] = []
    for batch_index, sequence_records in enumerate(records):
        current = []
        for record in sequence_records:
            item = dict(record)
            start, end = int(item["start_position"]), int(item["end_position"])
            item["target_residual"] = float(target[batch_index, start:end].sum().detach().cpu())
            current.append(item)
        transformed.append(current)
    return transformed


def _epoch(
    model: RateInvariantResidualModel,
    loader: DataLoader,
    *,
    device: torch.device,
    weights: Phase6LossWeights,
    optimizer: torch.optim.Optimizer | None,
    centered_training_target: bool,
    gradient_clip_norm: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {name: [] for name in ("total", "event", "event_horizon", "time_horizon")}
    for original in loader:
        batch = move_batch_to_device(original, device)
        target = batch["target_residual"]
        event_records = original["event_horizons"]
        time_records = original["time_horizons"]
        if training and centered_training_target:
            target = _centered_targets(target, batch["event_mask"])
            event_records = _records_with_targets(event_records, target)
            time_records = _records_with_targets(time_records, target)
        with torch.set_grad_enabled(training):
            output = model(
                imu_values=batch["imu_values"],
                imu_mask=batch["imu_mask"],
                event_features=batch["event_features"],
                event_mask=batch["event_mask"],
            )
            loss = phase6_residual_loss(
                output.residual_mean,
                target,
                batch["event_mask"],
                event_records,
                time_records,
                weights,
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
        for name in totals:
            totals[name].append(float(getattr(loss, name).detach().cpu()))
    return {name: float(np.mean(values)) for name, values in totals.items()}


def _predict(
    model: RateInvariantResidualModel, loader: DataLoader, *, device: torch.device
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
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
                            "sequence_id": sequence,
                            "event_index": int(original["event_index"][batch_index, position]),
                            "timestamp_s": float(original["timestamp_s"][batch_index, position]),
                            "delta_t_s": float(original["delta_t_s"][batch_index, position]),
                            "physical_delta_height_m": float(original["physical_delta_height"][batch_index, position]),
                            "target_residual_m": float(original["target_residual"][batch_index, position]),
                            "predicted_residual_m": float(output.residual_mean[batch_index, position].cpu()),
                            "dynamic_scale": (
                                float(output.dynamic_scale[batch_index, position].cpu())
                                if output.dynamic_scale is not None
                                else np.nan
                            ),
                            "drift_rate_mps": (
                                float(output.drift_rate_mps[batch_index, position].cpu())
                                if output.drift_rate_mps is not None
                                else np.nan
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def _save_checkpoint(
    path: Path,
    *,
    model: RateInvariantResidualModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    history: list[dict[str, Any]],
    provenance: dict[str, Any],
    best_score: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "best_score": best_score,
            "provenance": provenance,
            "rng_state": capture_rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def _write_source_domain(
    *,
    fold: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    normalizer: NormalizerState,
    output_root: Path,
) -> None:
    train_parts, validation_parts = [], []
    for _, group in train.groupby("sequence_id"):
        train_parts.append(build_causal_event_features(group, normalizer))
    for _, group in validation.groupby("sequence_id"):
        validation_parts.append(build_causal_event_features(group, normalizer))
    train_features = np.concatenate(train_parts)
    validation_features = np.concatenate(validation_parts)
    statistics = source_domain_statistics(train_features)
    validation_scores = ood_score(validation_features, statistics)
    payload = {
        "fold": fold,
        "feature_names": list(PHASE6_EVENT_FEATURE_NAMES),
        **{key: value.tolist() for key, value in statistics.items()},
        "validation_ood_score_q95": max(float(np.quantile(validation_scores, 0.95)), 1e-3),
        "source_train_rows": int(len(train_features)),
        "source_validation_rows": int(len(validation_features)),
        "target_labels_used": False,
    }
    destination = output_root / "audits/phase8_5_source_domain" / f"{fold}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True))


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    paths = _paths()
    processed_root = Path(paths["processed_root"])
    output_root = Path(paths["output_root"])
    split_path = PROJECT_ROOT / str(config["frozen_split"])
    split = yaml.safe_load(split_path.read_text())
    folds = [item for item in split["folds"] if item["fold_id"] in config["source_folds"]]
    if args.fold:
        folds = [item for item in folds if item["fold_id"] == args.fold]
    specs = _experiments(config)
    if args.backbone != "barometer_mlp":
        selection_path = output_root / "metrics/phase8_5_source_selection.json"
        if not selection_path.exists():
            raise ValueError("run ADVIO-only Barometer MLP selection before limited backbone verification")
        selection = json.loads(selection_path.read_text())
        selected_name = str(selection["selected_experiment"])
        selected_spec = next(item for item in specs if item["name"] == selected_name)
        selected_spec = dict(selected_spec)
        selected_spec["name"] = f"{selected_name}__{args.backbone}"
        specs = [selected_spec]
        folds = [
            item
            for item in folds
            if item["fold_id"] in config["limited_backbone_folds"]
        ]
    if args.experiment:
        specs = [item for item in specs if item["name"] == args.experiment]
    if not folds or not specs:
        raise ValueError("requested fold/experiment not found")
    device = torch.device(args.device or config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 8.5 source training requires configured CUDA")
    seed = int(args.seed if args.seed is not None else config["seed"])
    seed_everything(seed, deterministic=True)
    index_root = processed_root / "indexes"
    events = pd.read_parquet(index_root / "baro_events.parquet")
    event_horizons = pd.read_parquet(index_root / "advio_event_horizons.parquet")
    time_horizons = pd.read_parquet(index_root / "advio_time_horizons.parquet")
    model_config_hash = _sha256(PROJECT_ROOT / "configs/models/residual_mean.yaml")
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    training = config["training"]
    weights = Phase6LossWeights(**training["loss"])
    summaries: list[dict[str, Any]] = []
    for fold_spec in folds:
        fold = str(fold_spec["fold_id"])
        normalizer_path = output_root / "audits/normalizers" / f"{fold}.json"
        normalizer = NormalizerState.load(normalizer_path)
        if set(normalizer.train_groups) != set(fold_spec["train_groups"]):
            raise ValueError("frozen normalizer/train-group mismatch")
        eligible = events.loc[
            (events["dataset_id"] == "ADVIO")
            & events["event_training_valid"].fillna(False)
            & events["target_available"].fillna(False)
        ]
        train_rows = eligible.loc[eligible["sequence_id"].isin(fold_spec["train_groups"])]
        validation_rows = eligible.loc[eligible["sequence_id"].isin(fold_spec["validation_groups"])]
        alpha, b_max = _source_bounds(train_rows, config["source_bound_rules"])
        _write_source_domain(
            fold=fold,
            train=train_rows,
            validation=validation_rows,
            normalizer=normalizer,
            output_root=output_root,
        )
        for spec in specs:
            feature_diagnostic_names = {
                str(item["name"]) for item in config["feature_diagnostics"]
            }
            if (
                str(spec["name"]) in feature_diagnostic_names
                and fold not in config["feature_diagnostic_folds"]
            ):
                continue
            train_dataset = _dataset(
                fold_spec["train_groups"],
                events=events,
                event_horizons=event_horizons,
                time_horizons=time_horizons,
                processed_root=processed_root,
                normalizer=normalizer,
                feature_ablation=list(spec["feature_ablation"]),
                barometer_only=args.backbone == "barometer_mlp",
            )
            validation_dataset = _dataset(
                fold_spec["validation_groups"],
                events=events,
                event_horizons=event_horizons,
                time_horizons=time_horizons,
                processed_root=processed_root,
                normalizer=normalizer,
                feature_ablation=list(spec["feature_ablation"]),
                barometer_only=args.backbone == "barometer_mlp",
            )
            loader_args = {
                "batch_size": int(training["batch_size_sequences"]),
                "shuffle": False,
                "num_workers": 0,
                "collate_fn": collate_advio_sequences,
            }
            train_loader = DataLoader(train_dataset, **loader_args)
            validation_loader = DataLoader(validation_dataset, **loader_args)
            model = _make_model(
                spec=spec,
                normalizer=normalizer,
                alpha=alpha,
                b_max=b_max,
                backbone=args.backbone,
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(training["learning_rate"]),
                weight_decay=float(training["weight_decay"]),
            )
            run_dir = output_root / "checkpoints/phase8_5" / str(spec["name"]) / fold / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            provenance = {
                "phase": "8.5",
                "git_commit_at_launch": git_commit,
                "fold_id": fold,
                "train_groups": fold_spec["train_groups"],
                "validation_groups": fold_spec["validation_groups"],
                "test_groups_not_loaded": True,
                "split_sha256": _sha256(split_path),
                "normalizer_state_hash": normalizer.state_hash,
                "normalizer_train_groups": list(normalizer.train_groups),
                "model_config_sha256": model_config_hash,
                "seed": seed,
                "seed_count": 1,
                "parameterization": spec["kind"],
                "backbone": args.backbone,
                "centered_training_target": bool(spec["centered_target"]),
                "feature_ablation": list(spec["feature_ablation"]),
                "alpha_source_only": alpha,
                "b_max_mps_source_only": b_max,
                "perfloc_data_read": False,
                "perfloc_labels_used": False,
                "eligible_for_main_selection": args.backbone == "barometer_mlp",
                "uses_multihorizon_loss": True,
                "phase11_final_repeat": bool(args.phase11_final),
            }
            (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
            history: list[dict[str, Any]] = []
            best_score, best_epoch, bad_epochs = float("inf"), -1, 0
            max_epochs = int(args.epochs or training["epochs"])
            start_epoch = 0
            last_checkpoint = run_dir / "last_checkpoint.pt"
            if args.resume and last_checkpoint.exists():
                resumed = torch.load(
                    last_checkpoint, map_location=device, weights_only=False
                )
                if resumed["provenance"]["seed"] != seed:
                    raise ValueError("resume checkpoint seed mismatch")
                model.load_state_dict(resumed["model_state"])
                optimizer.load_state_dict(resumed["optimizer_state"])
                history = list(resumed["history"])
                best_score = float(resumed["best_score"])
                best_epoch = int(
                    np.argmin([row["validation_total"] for row in history])
                )
                bad_epochs = max(0, int(resumed["epoch"]) - best_epoch)
                start_epoch = int(resumed["epoch"]) + 1
                restore_rng_state(resumed["rng_state"])
            for epoch in range(start_epoch, max_epochs):
                train_metric = _epoch(
                    model,
                    train_loader,
                    device=device,
                    weights=weights,
                    optimizer=optimizer,
                    centered_training_target=bool(spec["centered_target"]),
                    gradient_clip_norm=float(training["gradient_clip_norm"]),
                )
                validation_metric = _epoch(
                    model,
                    validation_loader,
                    device=device,
                    weights=weights,
                    optimizer=None,
                    centered_training_target=False,
                    gradient_clip_norm=float(training["gradient_clip_norm"]),
                )
                row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metric.items()}, **{f"validation_{k}": v for k, v in validation_metric.items()}}
                history.append(row)
                if validation_metric["total"] < best_score:
                    best_score, best_epoch, bad_epochs = validation_metric["total"], epoch, 0
                    _save_checkpoint(
                        run_dir / "best_checkpoint.pt",
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        history=history,
                        provenance=provenance,
                        best_score=best_score,
                    )
                else:
                    bad_epochs += 1
                _save_checkpoint(
                    run_dir / "last_checkpoint.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    history=history,
                    provenance=provenance,
                    best_score=best_score,
                )
                if bad_epochs >= int(training["patience"]):
                    break
            checkpoint = torch.load(run_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"])
            validation_prediction = _predict(model, validation_loader, device=device)
            bias_rate_raw = float(
                (validation_prediction["target_residual_m"] - validation_prediction["predicted_residual_m"]).sum()
                / validation_prediction["delta_t_s"].sum()
            )
            bias_rate = float(np.clip(bias_rate_raw, -b_max, b_max))
            calibration = {
                "fit_split_role": "validation",
                "fit_groups": fold_spec["validation_groups"],
                "global_bias_rate_raw_mps": bias_rate_raw,
                "global_bias_rate_frozen_mps": bias_rate,
                "clip_bound_from_training_mps": b_max,
                "perfloc_used": False,
            }
            (run_dir / "validation_bias_correction.json").write_text(json.dumps(calibration, indent=2))
            validation_prediction["predicted_residual_val_bias_corrected_m"] = (
                validation_prediction["predicted_residual_m"] + bias_rate * validation_prediction["delta_t_s"]
            )
            validation_prediction.to_parquet(run_dir / "validation_predictions.parquet", index=False)
            summary = {
                "fold": fold,
                "experiment": str(spec["name"]),
                "parameterization": str(spec["kind"]),
                "centered_training_target": bool(spec["centered_target"]),
                "feature_ablation": ",".join(spec["feature_ablation"]),
                "best_epoch": best_epoch,
                "epochs_completed": len(history),
                "validation_composite": best_score,
                "validation_event_mae_m": float(np.mean(np.abs(validation_prediction["predicted_residual_m"] - validation_prediction["target_residual_m"]))),
                "validation_event_mae_bias_corrected_m": float(np.mean(np.abs(validation_prediction["predicted_residual_val_bias_corrected_m"] - validation_prediction["target_residual_m"]))),
                "alpha": alpha,
                "b_max_mps": b_max,
                "validation_bias_rate_mps": bias_rate,
                "parameter_count": model.parameter_count,
                "seed": seed,
                "seed_count": 1,
                "backbone": args.backbone,
                "eligible_for_main_selection": args.backbone == "barometer_mlp",
                "perfloc_labels_used": False,
            }
            (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
            snapshot = {
                "experiment_config": config,
                "resolved_run": summary,
                "provenance": provenance,
            }
            (run_dir / "config_snapshot.yaml").write_text(
                yaml.safe_dump(snapshot, sort_keys=False)
            )
            if args.phase11_final:
                test_dataset = _dataset(
                    fold_spec["test_groups"],
                    events=events,
                    event_horizons=event_horizons,
                    time_horizons=time_horizons,
                    processed_root=processed_root,
                    normalizer=normalizer,
                    feature_ablation=list(spec["feature_ablation"]),
                    barometer_only=args.backbone == "barometer_mlp",
                )
                test_loader = DataLoader(test_dataset, **loader_args)
                test_prediction = _predict(model, test_loader, device=device)
                test_prediction["predicted_residual_val_bias_corrected_m"] = (
                    test_prediction["predicted_residual_m"]
                    + bias_rate * test_prediction["delta_t_s"]
                )
                test_prediction["final_predicted_delta_height"] = (
                    test_prediction["physical_delta_height_m"]
                    + test_prediction["predicted_residual_val_bias_corrected_m"]
                )
                test_prediction["fold"] = fold
                test_prediction["seed"] = seed
                prediction_root = output_root / "predictions/phase11"
                prediction_root.mkdir(parents=True, exist_ok=True)
                test_prediction.to_csv(
                    prediction_root
                    / f"bounded_residual_rate__{fold}__seed_{seed}.csv",
                    index=False,
                )
            summaries.append(summary)
            print(json.dumps(summary, sort_keys=True))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if args.phase11_final:
        print("Phase 11 repeat complete; frozen Phase 8.5 source selection unchanged")
        return 0
    metric_root = output_root / "metrics"
    metric_root.mkdir(parents=True, exist_ok=True)
    current_path = metric_root / "phase8_5_source_validation.csv"
    current = pd.read_csv(current_path) if current_path.exists() else pd.DataFrame()
    new = pd.DataFrame(summaries)
    if len(current):
        if "backbone" not in current:
            current["backbone"] = "barometer_mlp"
        else:
            current["backbone"] = current["backbone"].fillna("barometer_mlp")
        if "eligible_for_main_selection" not in current:
            current["eligible_for_main_selection"] = current["backbone"].eq("barometer_mlp")
        else:
            current["eligible_for_main_selection"] = current["eligible_for_main_selection"].fillna(
                current["backbone"].eq("barometer_mlp")
            )
        if "seed" not in current:
            current["seed"] = int(config["seed"])
        keys = set(zip(new["fold"], new["experiment"], new["seed"]))
        current_keys = pd.Series(
            list(zip(current["fold"], current["experiment"], current["seed"])),
            index=current.index,
        )
        current = current.loc[~current_keys.isin(keys)]
        new = pd.concat([current, new], ignore_index=True)
    new.sort_values(["experiment", "fold", "seed"]).to_csv(current_path, index=False)
    original_seed = new.loc[new["seed"].eq(int(config["seed"]))]
    if set(config["source_folds"]).issubset(set(original_seed["fold"])):
        complete = original_seed.groupby("experiment")["fold"].nunique()
        eligible_names = set(new.loc[new["eligible_for_main_selection"].fillna(False), "experiment"])
        candidates = [name for name in complete.loc[complete == len(config["source_folds"])].index if name in eligible_names]
        if not candidates:
            print("limited backbone verification complete; frozen Barometer MLP selection unchanged")
            return 0
        ranking = (
            original_seed.loc[original_seed["experiment"].isin(candidates)]
            .groupby("experiment", as_index=False)
            .agg(
                validation_composite=("validation_composite", "mean"),
                validation_event_mae_m=("validation_event_mae_m", "mean"),
                validation_event_mae_bias_corrected_m=("validation_event_mae_bias_corrected_m", "mean"),
            )
            .sort_values(["validation_composite", "validation_event_mae_m", "experiment"])
        )
        selected = str(ranking.iloc[0]["experiment"])
        selection = {
            "selection_domain": "ADVIO_validation_only",
            "selected_experiment": selected,
            "ranking": ranking.to_dict("records"),
            "perfloc_features_used_for_selection": False,
            "perfloc_labels_used_for_selection": False,
            "seed_count": 1,
        }
        (metric_root / "phase8_5_source_selection.json").write_text(json.dumps(selection, indent=2))
        print(json.dumps(selection, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

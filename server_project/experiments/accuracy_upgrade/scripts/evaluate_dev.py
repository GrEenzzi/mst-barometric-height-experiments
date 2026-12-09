#!/usr/bin/env python3
"""Inner-validation accuracy, rate stress, terminal drift, and fusion score."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, PROJECT_ROOT, load_config, load_folds, machine_paths, write_json

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusion_protocol import calibrate_static_covariances, evaluate_static_fusion
from models import build_model, parameter_count
from train_window import forward, move, zero_imu_features
from window_data import (
    EVENT_FEATURE_NAMES,
    SCALAR_FEATURE_NAMES,
    WindowDataset,
    WindowNormalizer,
    attach_feature_lookup,
    collate_windows,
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
        ),
        required=True,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--loss-set", default="L1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def run_root(args: argparse.Namespace, fold_id: str) -> Path:
    return (
        EXPERIMENT_ROOT
        / "checkpoints"
        / args.stage
        / args.model
        / fold_id
        / f"seed_{args.seed}"
        / args.loss_set
    )


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    *,
    normalizer: WindowNormalizer,
    sensor_root: Path,
    seed: int,
    view: str,
    device: torch.device,
    no_imu: bool,
) -> tuple[pd.DataFrame, float]:
    dataset = WindowDataset(
        frame,
        sensor_root=sensor_root,
        normalizer=normalizer,
        seed=seed,
        training=False,
        view=view,
        duration_only=False,
        train_stride_only=False,
    )
    loader = DataLoader(dataset, batch_size=512, shuffle=False, collate_fn=collate_windows)
    model.eval()
    rows = []
    elapsed = 0.0
    count = 0
    for original in loader:
        batch = move(original["view1"], device)
        if no_imu:
            zero_imu_features(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        output = forward(model, batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        count += len(batch["target"])
        for index, item in enumerate(batch["window_id"]):
            row = {
                    "window_id": item,
                    "sequence_id": batch["sequence_id"][index],
                    "sampling_view": view,
                    "requested_duration_s": float(batch["requested_duration_s"][index].cpu()),
                    "event_horizon": int(batch["event_horizon"][index].cpu()),
                    "duration_s": float(batch["duration"][index].cpu()),
                    "window_start_s": float(batch["window_start"][index].cpu()),
                    "window_end_s": float(batch["window_end"][index].cpu()),
                    "start_source_event_index": int(batch["start_source_event_index"][index].cpu()),
                    "end_source_event_index": int(batch["end_source_event_index"][index].cpu()),
                    "physics_prediction_m": float(batch["physics"][index].cpu()),
                    "prediction_m": float(output.prediction[index].cpu()),
                    "reference_m": float(batch["target"][index].cpu()),
                    "predicted_residual_m": float(output.residual[index].cpu()),
                    "predicted_variance_m2": float(output.variance[index].cpu()),
                }
            for name, values in output.parameters.items():
                row[name] = float(values[index].cpu())
            rows.append(row)
    result = pd.DataFrame(rows)
    required_finite = result[
        [
            "duration_s",
            "window_start_s",
            "window_end_s",
            "physics_prediction_m",
            "prediction_m",
            "reference_m",
            "predicted_residual_m",
            "predicted_variance_m2",
        ]
    ].to_numpy(float)
    if not np.isfinite(required_finite).all():
        raise RuntimeError("nonfinite validation prediction")
    return result, 1000.0 * elapsed / max(count, 1)


def macro_rmse(frame: pd.DataFrame, column: str) -> float:
    values = []
    for _, group in frame.groupby("sequence_id"):
        error = group[column] - group["reference_m"]
        values.append(float(np.sqrt(np.mean(np.square(error)))))
    return float(np.mean(values))


def terminal_errors(frame: pd.DataFrame, column: str) -> tuple[float, pd.DataFrame]:
    rows = []
    for sequence, group in frame.sort_values("end_source_event_index").groupby("sequence_id"):
        error = float((group[column] - group["reference_m"]).sum())
        rows.append(
            {
                "sequence_id": sequence,
                "terminal_signed_error_m": error,
                "terminal_absolute_error_m": abs(error),
            }
        )
    result = pd.DataFrame(rows)
    return float(result["terminal_absolute_error_m"].mean()), result


def fixed_window_terminal_errors(
    duration_predictions: pd.DataFrame,
    h1: pd.DataFrame,
    *,
    column: str,
) -> tuple[float, pd.DataFrame]:
    """Accumulate contiguous 16-s corrections and use physics on remainders."""

    rows = []
    sixteen = duration_predictions.loc[
        duration_predictions["requested_duration_s"].eq(16.0)
    ]
    for sequence, event_rows in h1.groupby("sequence_id"):
        windows = sixteen.loc[sixteen["sequence_id"].eq(sequence)].sort_values(
            "start_source_event_index"
        )
        by_start = {
            int(row.start_source_event_index): row for row in windows.itertuples(index=False)
        }
        first_event = int(event_rows["start_source_event_index"].min())
        current = first_event
        chosen = []
        while current in by_start:
            item = by_start[current]
            chosen.append(item)
            next_start = int(item.end_source_event_index)
            if next_start <= current:
                raise AssertionError("terminal chain does not advance")
            current = next_start
        total_reference = float(event_rows["reference_m"].sum())
        total_physics = float(event_rows["physics_prediction_m"].sum())
        if chosen:
            learned_chain = float(sum(float(getattr(item, column)) for item in chosen))
            physics_chain = float(sum(float(item.physics_prediction_m) for item in chosen))
        else:
            learned_chain = physics_chain = 0.0
        prediction = learned_chain + (total_physics - physics_chain)
        error = prediction - total_reference
        rows.append(
            {
                "sequence_id": sequence,
                "terminal_signed_error_m": error,
                "terminal_absolute_error_m": abs(error),
                "learned_complete_16s_window_count": len(chosen),
                "remainder_policy": "fixed_physics",
            }
        )
    result = pd.DataFrame(rows)
    return float(result["terminal_absolute_error_m"].mean()), result


def validation_fusion(
    h1: pd.DataFrame,
    *,
    sequences: list[str],
    processed_root: Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    covariance = calibrate_static_covariances(
        h1,
        calibration_sequences=list(sequences),
        processed_root=processed_root,
        config=config,
    )
    # Development scores may consume inner-validation labels.  This explicit
    # flag documents that calibration and scoring share the validation role;
    # the final locked path instead fits here and evaluates outer test groups.
    covariance["allow_same_role_evaluation"] = True
    return evaluate_static_fusion(
        h1,
        evaluation_sequences=list(sequences),
        processed_root=processed_root,
        config=config,
        covariance=covariance,
    )


def main() -> int:
    args = parse_args()
    config = load_config()
    fold = load_folds(config)[args.fold]
    root = run_root(args, str(fold["fold_id"]))
    checkpoint_path = root / "best_checkpoint.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    output_root = EXPERIMENT_ROOT / "results/dev/evaluations"
    destination = output_root / f"{args.stage}__{args.model}__fold{args.fold}__seed{args.seed}__{args.loss_set}.json"
    if destination.exists() and not args.force:
        raise FileExistsError(destination)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    if provenance["outer_test_sequences_loaded"] or provenance["perfloc_loaded"]:
        raise RuntimeError("development checkpoint provenance is contaminated")
    normalizer = WindowNormalizer.load(provenance["normalizer_path"])
    model = build_model(
        provenance["model_spec"],
        scalar_dim=len(SCALAR_FEATURE_NAMES),
        event_dim=len(EVENT_FEATURE_NAMES),
        bound_m=float(provenance["source_training_bound_m"]),
        ppn_config=config["ppn"],
        force_linear_head=bool(provenance["force_linear_head"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device(args.device)
    model.to(device)
    cache_root = EXPERIMENT_ROOT / "cache"
    frame = pd.read_parquet(cache_root / f"dev/fold_{args.fold}/validation_windows.parquet")
    if set(frame["sequence_id"].unique()) != set(fold["validation_groups"]):
        raise RuntimeError("evaluation role mismatch")
    lookup_path = cache_root / "dev/deployment_feature_lookup.parquet"
    if lookup_path.is_file():
        lookup = pd.read_parquet(
            lookup_path, filters=[("sequence_id", "in", list(fold["validation_groups"]))]
        )
        frame = attach_feature_lookup(frame, lookup)
    duration = frame.loc[frame["window_kind"].eq("duration")]
    predictions = {}
    latencies = {}
    for view in config["validation_views"]:
        predictions[view], latencies[view] = predict(
            model,
            duration,
            normalizer=normalizer,
            sensor_root=cache_root / "sensors",
            seed=args.seed,
            view=view,
            device=device,
            no_imu=bool(provenance["no_imu"]),
        )
    h1_source = frame.loc[
        frame["window_kind"].eq("event") & frame["event_horizon"].eq(1)
    ]
    h1, h1_latency = predict(
        model,
        h1_source,
        normalizer=normalizer,
        sensor_root=cache_root / "sensors",
        seed=args.seed,
        view="native",
        device=device,
        no_imu=bool(provenance["no_imu"]),
    )
    h8_source = frame.loc[
        frame["window_kind"].eq("event") & frame["event_horizon"].eq(8)
    ]
    h8, _ = predict(
        model,
        h8_source,
        normalizer=normalizer,
        sensor_root=cache_root / "sensors",
        seed=args.seed,
        view="native",
        device=device,
        no_imu=bool(provenance["no_imu"]),
    )
    native = predictions["native"]
    half = predictions["causal_0p5hz"]
    quarter = predictions["causal_0p25hz"]
    merged_half = native[["window_id", "prediction_m"]].merge(
        half[["window_id", "prediction_m"]], on="window_id", suffixes=("_native", "_half"), validate="one_to_one"
    )
    consistency = float(
        np.mean(np.abs(merged_half["prediction_m_native"] - merged_half["prediction_m_half"]))
    )
    primary = native.loc[native["requested_duration_s"].eq(16.0)]
    primary_half = half.loc[half["requested_duration_s"].eq(16.0)]
    primary_quarter = quarter.loc[quarter["requested_duration_s"].eq(16.0)]
    rmse16 = macro_rmse(primary, "prediction_m")
    rmse16_half = macro_rmse(primary_half, "prediction_m")
    physics_rmse16 = macro_rmse(primary, "physics_prediction_m")
    rate_stress = macro_rmse(primary_quarter, "prediction_m")
    physics_rate_stress = macro_rmse(primary_quarter, "physics_prediction_m")
    terminal, terminal_frame = fixed_window_terminal_errors(
        native, h1, column="prediction_m"
    )
    physics_terminal, physics_terminal_frame = terminal_errors(h1, "physics_prediction_m")
    processed_root = Path(machine_paths()["processed_root"])
    fusion = validation_fusion(
        h1,
        sequences=list(fold["validation_groups"]),
        processed_root=processed_root,
        config=config,
    )
    fusion_macro = fusion.groupby("method")["vertical_ate_m"].mean()
    candidate_fusion = float(fusion_macro["candidate"])
    physics_fusion = float(fusion_macro["physics"])
    weights = config["selection"]["weights"]
    mismatch_scale = float(config["selection"]["mismatch_scale_m"])
    score = (
        float(weights["rmse_16s"]) * rmse16 / physics_rmse16
        + float(weights["terminal"]) * terminal / physics_terminal
        + float(weights["mismatch"])
        * abs(rmse16_half - rmse16)
        / mismatch_scale
        + float(weights["rate_stress"]) * rate_stress / physics_rate_stress
        + float(weights["fusion"]) * candidate_fusion / physics_fusion
    )
    hard = {
        "native_to_half_mismatch": (rmse16_half - rmse16)
        <= float(config["selection"]["maximum_directional_mismatch_penalty_m"]),
        "half_to_native_mismatch": (rmse16 - rmse16_half)
        <= float(config["selection"]["maximum_directional_mismatch_penalty_m"]),
        "terminal": terminal
        <= float(config["selection"]["maximum_terminal_ratio"]) * physics_terminal,
        "fusion": candidate_fusion
        <= float(config["selection"]["maximum_fusion_ratio"]) * physics_fusion,
        "finite": True,
    }
    boundary_hit_rates: dict[str, float] = {}
    if "scale_delta" in primary:
        boundary_hit_rates["scale_delta"] = float(
            np.mean(
                np.abs(primary["scale_delta"].to_numpy(float))
                >= 0.99 * float(config["ppn"]["scale_limit"])
            )
        )
    if "drift_rate_mps" in primary:
        boundary_hit_rates["drift_rate_mps"] = float(
            np.mean(
                np.abs(primary["drift_rate_mps"].to_numpy(float))
                >= 0.99 * float(config["ppn"]["drift_rate_limit_mps"])
            )
        )
    if "effective_temperature_k" in primary:
        maximum_log = float(config["ppn"]["teff_log_limit"])
        reference_temperature = float(config["ppn"]["reference_temperature_k"])
        log_shift = np.log(
            primary["effective_temperature_k"].to_numpy(float)
            / reference_temperature
        )
        boundary_hit_rates["effective_temperature_k"] = float(
            np.mean(np.abs(log_shift) >= 0.99 * maximum_log)
        )
    metrics = {
        "stage": args.stage,
        "model": args.model,
        "family": provenance["model_spec"]["family"],
        "fold": fold["fold_id"],
        "seed": args.seed,
        "loss_set": args.loss_set,
        "validation_composite_score": float(score),
        "eligible_hard_constraints": bool(all(hard.values())),
        "hard_constraints": hard,
        "physical_parameter_boundary_hit_rates": boundary_hit_rates,
        "rmse_16s_m": rmse16,
        "physics_rmse_16s_m": physics_rmse16,
        "terminal_absolute_error_m": terminal,
        "physics_terminal_absolute_error_m": physics_terminal,
        "native_half_prediction_consistency_m": consistency,
        "mean_absolute_mismatch_penalty_m": abs(rmse16_half - rmse16),
        "native_to_half_penalty_m": rmse16_half - rmse16,
        "half_to_native_penalty_m": rmse16 - rmse16_half,
        "quarter_rate_stress_rmse_m": rate_stress,
        "physics_quarter_rate_stress_rmse_m": physics_rate_stress,
        "validation_fusion_ate_m": candidate_fusion,
        "physics_validation_fusion_ate_m": physics_fusion,
        "fusion_vio_variance_m2": float(fusion["vio_variance_m2"].iloc[0]),
        "fusion_candidate_static_variance_m2": float(
            fusion.loc[
                fusion["method"].eq("candidate"), "barometer_variance_m2"
            ].iloc[0]
        ),
        "fusion_physics_static_variance_m2": float(
            fusion.loc[
                fusion["method"].eq("physics"), "barometer_variance_m2"
            ].iloc[0]
        ),
        "fusion_vio_fit_event_count": int(fusion["vio_fit_event_count"].iloc[0]),
        "fusion_physics_fit_event_count": int(
            fusion["physics_fit_event_count"].iloc[0]
        ),
        "fusion_candidate_fit_event_count": int(
            fusion["candidate_fit_event_count"].iloc[0]
        ),
        "h1_rmse_m": macro_rmse(h1, "prediction_m"),
        "h8_rmse_m": macro_rmse(h8, "prediction_m"),
        "parameter_count": parameter_count(model),
        "approximate_macs_per_window": float(
            parameter_count(model)
            * (
                frame.loc[frame["sampling_view"].eq("native"), "event_count"].mean()
                if provenance["model_spec"]["family"]
                in {"wr_tcn", "wr_gru", "w_e2e"}
                else 1.0
            )
        ),
        "mac_estimation_rule": (
            "parameter_count_times_mean_native_event_count"
            if provenance["model_spec"]["family"]
            in {"wr_tcn", "wr_gru", "w_e2e"}
            else "parameter_count_single_scalar_pass"
        ),
        "inference_latency_ms_per_window": latencies,
        "h1_latency_ms_per_window": h1_latency,
        "outer_test_loaded": False,
        "perfloc_loaded": False,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(destination, metrics)
    detail_root = output_root / "details"
    detail_root.mkdir(parents=True, exist_ok=True)
    stem = destination.stem
    pd.concat(predictions.values(), ignore_index=True).to_parquet(
        detail_root / f"{stem}__duration_predictions.parquet", index=False
    )
    h1.to_parquet(detail_root / f"{stem}__h1_predictions.parquet", index=False)
    terminal_frame.to_csv(detail_root / f"{stem}__terminal.csv", index=False)
    fusion.to_csv(detail_root / f"{stem}__fusion.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

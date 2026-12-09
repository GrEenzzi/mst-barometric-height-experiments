#!/usr/bin/env python3
"""Validation-calibrated ensemble blending, shrinkage, and SafeGate."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import EXPERIMENT_ROOT, load_config, load_folds, machine_paths, write_json
from evaluate_dev import (
    fixed_window_terminal_errors,
    macro_rmse,
    predict,
    validation_fusion,
)
from models import build_model
from safe_fusion import (
    GATE_FEATURES,
    apply_gate,
    fit_gate,
    sequence_crossfit_plan,
    verify_cross_fitted_predictions,
)
from window_data import (
    EVENT_FEATURE_NAMES,
    SCALAR_FEATURE_NAMES,
    WindowNormalizer,
    attach_feature_lookup,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--oof-epochs", type=int, default=20)
    parser.add_argument("--oof-patience", type=int, default=5)
    return parser.parse_args()


def _focused_selection() -> tuple[list[str], dict[str, str]]:
    path = EXPERIMENT_ROOT / "results/dev/focused_summary.json"
    if not path.is_file():
        raise FileNotFoundError("focused search is incomplete")
    payload = json.loads(path.read_text())
    if not payload.get("complete"):
        raise RuntimeError("focused search is incomplete")
    models = [
        str(payload["primary_learned_candidate"]),
        str(payload["secondary_learned_candidate"]),
    ]
    return models, {str(k): str(v) for k, v in payload["selected_loss_sets"].items()}


def _detail_path(
    model: str, fold: int, seed: int, loss: str, suffix: str
) -> Path:
    stem = f"focused_full__{model}__fold{fold}__seed{seed}__{loss}"
    return EXPERIMENT_ROOT / f"results/dev/evaluations/details/{stem}__{suffix}"


def ensemble_detail(
    model: str,
    fold: int,
    seeds: list[int],
    loss: str,
    suffix: str,
) -> pd.DataFrame:
    keys = [
        "window_id",
        "sequence_id",
        "sampling_view",
        "requested_duration_s",
        "event_horizon",
        "duration_s",
        "window_start_s",
        "window_end_s",
        "start_source_event_index",
        "end_source_event_index",
        "physics_prediction_m",
        "reference_m",
    ]
    merged = None
    for seed in seeds:
        frame = pd.read_parquet(_detail_path(model, fold, seed, loss, suffix))
        selected = frame[
            [*keys, "prediction_m", "predicted_variance_m2"]
        ].rename(
            columns={
                "prediction_m": f"prediction_seed_{seed}",
                "predicted_variance_m2": f"variance_seed_{seed}",
            }
        )
        merged = selected if merged is None else merged.merge(
            selected, on=keys, how="inner", validate="one_to_one"
        )
    if merged is None:
        raise RuntimeError("no seed predictions")
    prediction_columns = [f"prediction_seed_{seed}" for seed in seeds]
    variance_columns = [f"variance_seed_{seed}" for seed in seeds]
    merged["prediction_m"] = merged[prediction_columns].mean(axis=1)
    merged["ensemble_disagreement"] = merged[prediction_columns].var(axis=1, ddof=0)
    merged["predicted_variance_m2"] = (
        merged[variance_columns].mean(axis=1) + merged["ensemble_disagreement"]
    )
    merged["predicted_residual_m"] = (
        merged["prediction_m"] - merged["physics_prediction_m"]
    )
    return merged


def apply_coefficient(frame: pd.DataFrame, coefficient: float) -> pd.DataFrame:
    result = frame.copy()
    result["prediction_m"] = result["physics_prediction_m"] + float(coefficient) * (
        result["prediction_m"] - result["physics_prediction_m"]
    )
    result["predicted_residual_m"] = (
        result["prediction_m"] - result["physics_prediction_m"]
    )
    return result


def score_candidate(
    duration: pd.DataFrame,
    h1: pd.DataFrame,
    *,
    fold: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    native = duration.loc[duration["sampling_view"].eq("native")]
    half = duration.loc[duration["sampling_view"].eq("causal_0p5hz")]
    quarter = duration.loc[duration["sampling_view"].eq("causal_0p25hz")]
    primary = native.loc[native["requested_duration_s"].eq(16.0)]
    primary_half = half.loc[half["requested_duration_s"].eq(16.0)]
    primary_quarter = quarter.loc[quarter["requested_duration_s"].eq(16.0)]
    rmse16 = macro_rmse(primary, "prediction_m")
    rmse16_half = macro_rmse(primary_half, "prediction_m")
    physics_rmse16 = macro_rmse(primary, "physics_prediction_m")
    terminal, _ = fixed_window_terminal_errors(native, h1, column="prediction_m")
    physics_terminal, _ = fixed_window_terminal_errors(
        native.assign(prediction_m=native["physics_prediction_m"]),
        h1,
        column="prediction_m",
    )
    paired = native[["window_id", "prediction_m"]].merge(
        half[["window_id", "prediction_m"]],
        on="window_id",
        suffixes=("_native", "_half"),
        validate="one_to_one",
    )
    consistency = float(
        np.mean(np.abs(paired["prediction_m_native"] - paired["prediction_m_half"]))
    )
    mismatch = abs(rmse16_half - rmse16)
    rate_stress = macro_rmse(primary_quarter, "prediction_m")
    physics_rate_stress = macro_rmse(primary_quarter, "physics_prediction_m")
    fusion = validation_fusion(
        h1,
        sequences=list(fold["validation_groups"]),
        processed_root=Path(machine_paths()["processed_root"]),
        config=config,
    )
    fusion_macro = fusion.groupby("method")["vertical_ate_m"].mean()
    candidate_fusion = float(fusion_macro["candidate"])
    physics_fusion = float(fusion_macro["physics"])
    weights = config["selection"]["weights"]
    score = (
        float(weights["rmse_16s"]) * rmse16 / physics_rmse16
        + float(weights["terminal"]) * terminal / max(physics_terminal, 1e-12)
        + float(weights["mismatch"]) * mismatch / float(config["selection"]["mismatch_scale_m"])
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
    }
    return {
        "composite_score": float(score),
        "rmse_16s_m": rmse16,
        "physics_rmse_16s_m": physics_rmse16,
        "terminal_m": terminal,
        "physics_terminal_m": physics_terminal,
        "mismatch_m": mismatch,
        "prediction_consistency_m": consistency,
        "native_to_half_penalty_m": rmse16_half - rmse16,
        "half_to_native_penalty_m": rmse16 - rmse16_half,
        "rate_stress_rmse_m": rate_stress,
        "fusion_ate_m": candidate_fusion,
        "physics_fusion_ate_m": physics_fusion,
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
        "eligible": bool(all(hard.values())),
        "hard_constraints": hard,
    }


def gate_feature_frame(
    prediction: pd.DataFrame,
    cache: pd.DataFrame,
    *,
    normalizer: WindowNormalizer,
    training_groups: list[str],
) -> pd.DataFrame:
    keys = ["window_id", "sequence_id", "sampling_view"]
    source = cache[
        [
            *keys,
            "event_count",
            "realized_event_rate",
            "duration",
            "event_anomaly",
            "scalar_feature_values",
        ]
    ]
    result = prediction.merge(source, on=keys, how="left", validate="one_to_one")
    if result["scalar_feature_values"].isna().any():
        raise RuntimeError("gate feature merge is incomplete")
    scalar = np.stack(result["scalar_feature_values"].map(np.asarray))
    normalized = normalizer.scalar(scalar)
    names = {name: index for index, name in enumerate(SCALAR_FEATURE_NAMES)}
    result["correction_magnitude"] = np.abs(
        result["prediction_m"] - result["physics_prediction_m"]
    )
    result["event_count"] = result["event_count"].astype(float)
    result["realized_event_rate"] = result["realized_event_rate"].astype(float)
    result["pressure_slope"] = scalar[:, names["pressure_slope_pa_s"]]
    result["pressure_curvature"] = np.abs(
        scalar[:, names["pressure_curvature_mean"]]
    )
    imu_rms = [names[name] for name in SCALAR_FEATURE_NAMES if name.startswith("imu_rms_")]
    result["imu_activity"] = np.mean(np.abs(scalar[:, imu_rms]), axis=1)
    result["anomaly_score"] = result["event_anomaly"].map(
        lambda value: float(np.mean(np.asarray(value, bool)))
    )
    result["source_ood_score"] = np.mean(np.abs(normalized), axis=1)
    result["duration"] = result["duration"].astype(float)
    result["predicted_variance"] = result["predicted_variance_m2"].astype(float)
    result["learned_prediction_m"] = result["prediction_m"]
    result["base_training_sequences"] = ";".join(map(str, training_groups))
    return result


def _oof_checkpoint_root(
    model: str,
    fold: dict[str, Any],
    seed: int,
    loss: str,
    split_index: int,
) -> Path:
    return EXPERIMENT_ROOT / (
        f"checkpoints/gate_oof/{model}/{fold['fold_id']}/seed_{seed}/{loss}"
        f"/crossfit_{split_index}"
    )


def _run_oof_base_learner(
    *,
    model: str,
    fold_index: int,
    fold: dict[str, Any],
    seed: int,
    loss: str,
    split_index: int,
    training_groups: list[str],
    prediction_groups: list[str],
    epochs: int,
    patience: int,
    resume: bool,
) -> Path:
    root = _oof_checkpoint_root(model, fold, seed, loss, split_index)
    checkpoint = root / "best_checkpoint.pt"
    if resume and checkpoint.is_file():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        provenance = payload["provenance"]
        if set(provenance["inner_training_sequences"]) != set(training_groups):
            raise RuntimeError("resumed gate-OOF training provenance mismatch")
        if set(provenance["crossfit_prediction_sequences"]) != set(prediction_groups):
            raise RuntimeError("resumed gate-OOF prediction provenance mismatch")
        return checkpoint
    command = [
        str(EXPERIMENT_ROOT.parents[1] / ".venv/bin/python"),
        str(SCRIPT_ROOT / "train_window.py"),
        "--stage",
        "gate_oof",
        "--model",
        model,
        "--fold",
        str(fold_index),
        "--seed",
        str(seed),
        "--loss-set",
        loss,
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--run-tag",
        f"crossfit_{split_index}",
        "--train-groups-json",
        json.dumps(training_groups),
        "--prediction-groups-json",
        json.dumps(prediction_groups),
    ]
    environment = os.environ.copy()
    environment.pop("OMP_NUM_THREADS", None)
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    log_root = EXPERIMENT_ROOT / "logs/safe_gate_oof"
    log_root.mkdir(parents=True, exist_ok=True)
    stem = f"{model}__fold{fold_index}__crossfit{split_index}"
    with (log_root / f"{stem}.out").open("w") as stdout, (
        log_root / f"{stem}.err"
    ).open("w") as stderr:
        result = subprocess.run(
            command,
            cwd=EXPERIMENT_ROOT.parents[1],
            env=environment,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    if result.returncode or not checkpoint.is_file():
        raise RuntimeError(f"gate-OOF base training failed: {stem}")
    return checkpoint


def _predict_oof_partition(
    checkpoint_path: Path,
    *,
    fold_index: int,
    seed: int,
    prediction_groups: list[str],
    training_groups: list[str],
    config: dict[str, Any],
    device: torch.device,
) -> pd.DataFrame:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    if set(provenance["inner_training_sequences"]) & set(prediction_groups):
        raise RuntimeError("gate-OOF checkpoint trained on its prediction group")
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
    model.to(device).eval()
    cache_root = EXPERIMENT_ROOT / "cache"
    frame = pd.read_parquet(cache_root / f"dev/fold_{fold_index}/train_windows.parquet")
    frame = frame.loc[frame["sequence_id"].astype(str).isin(prediction_groups)].copy()
    if set(frame["sequence_id"].astype(str).unique()) != set(prediction_groups):
        raise RuntimeError("gate-OOF prediction cache role mismatch")
    lookup = pd.read_parquet(
        cache_root / "dev/deployment_feature_lookup.parquet",
        filters=[("sequence_id", "in", prediction_groups)],
    )
    frame = attach_feature_lookup(frame, lookup)
    duration_source = frame.loc[frame["window_kind"].eq("duration")]
    duration_parts = []
    for view in config["validation_views"]:
        part, _ = predict(
            model,
            duration_source,
            normalizer=normalizer,
            sensor_root=cache_root / "sensors",
            seed=seed,
            view=str(view),
            device=device,
            no_imu=bool(provenance["no_imu"]),
        )
        duration_parts.append(part)
    duration = pd.concat(duration_parts, ignore_index=True)
    h1_source = frame.loc[
        frame["window_kind"].eq("event") & frame["event_horizon"].eq(1)
    ]
    h1, _ = predict(
        model,
        h1_source,
        normalizer=normalizer,
        sensor_root=cache_root / "sensors",
        seed=seed,
        view="native",
        device=device,
        no_imu=bool(provenance["no_imu"]),
    )
    duration["ensemble_disagreement"] = 0.0
    h1["ensemble_disagreement"] = 0.0
    duration_features = gate_feature_frame(
        duration,
        duration_source,
        normalizer=normalizer,
        training_groups=training_groups,
    )
    h1_features = gate_feature_frame(
        h1,
        h1_source,
        normalizer=normalizer,
        training_groups=training_groups,
    )
    result = pd.concat([duration_features, h1_features], ignore_index=True)
    verify_cross_fitted_predictions(result)
    return result


def build_inner_training_oof_rows(
    *,
    model: str,
    fold_index: int,
    fold: dict[str, Any],
    seed: int,
    loss: str,
    config: dict[str, Any],
    epochs: int,
    patience: int,
    resume: bool,
    device: torch.device,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    plan = sequence_crossfit_plan(list(fold["train_groups"]), folds=3)
    rows_by_split: dict[int, pd.DataFrame] = {}
    provenance_by_split: dict[int, dict[str, Any]] = {}
    output_root = EXPERIMENT_ROOT / (
        f"results/dev/safe_gate_oof/{model}/{fold['fold_id']}"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    def execute(split_index: int, split: dict[str, tuple[str, ...]]) -> tuple[
        int, pd.DataFrame, dict[str, Any]
    ]:
        training = list(map(str, split["train"]))
        prediction = list(map(str, split["prediction"]))
        destination = output_root / f"crossfit_{split_index}.parquet"
        checkpoint = _run_oof_base_learner(
            model=model,
            fold_index=fold_index,
            fold=fold,
            seed=seed,
            loss=loss,
            split_index=split_index,
            training_groups=training,
            prediction_groups=prediction,
            epochs=epochs,
            patience=patience,
            resume=resume,
        )
        if resume and destination.is_file():
            part = pd.read_parquet(destination)
            verify_cross_fitted_predictions(part)
        else:
            part = _predict_oof_partition(
                checkpoint,
                fold_index=fold_index,
                seed=seed,
                prediction_groups=prediction,
                training_groups=training,
                config=config,
                device=device,
            )
            part.to_parquet(destination, index=False)
        return (
            split_index,
            part,
            {
                "crossfit_split": split_index,
                "base_training_sequences": training,
                "oof_prediction_sequences": prediction,
                "checkpoint": str(checkpoint),
            },
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(execute, split_index, split): split_index
            for split_index, split in enumerate(plan)
        }
        for future in as_completed(futures):
            split_index, part, provenance = future.result()
            rows_by_split[split_index] = part
            provenance_by_split[split_index] = provenance
    result = pd.concat(
        [rows_by_split[index] for index in range(len(plan))], ignore_index=True
    )
    verify_cross_fitted_predictions(result)
    expected = set(map(str, fold["train_groups"]))
    if set(result["sequence_id"].astype(str).unique()) != expected:
        raise RuntimeError("gate-OOF predictions do not cover all inner-training sequences")
    return result, [provenance_by_split[index] for index in range(len(plan))]


def main() -> int:
    args = parse_args()
    config = load_config()
    folds = load_folds(config)
    models, losses = _focused_selection()
    seeds = list(map(int, config["seeds"]))
    coefficients = list(map(float, config["safe_fusion"]["coefficients"]))
    cache_root = EXPERIMENT_ROOT / "cache"
    lookup_path = cache_root / "dev/deployment_feature_lookup.parquet"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calibration_rows = []
    gate_distribution_rows = []
    for model in models:
        loss = losses[model]
        for fold_index, fold in enumerate(folds):
            duration = ensemble_detail(model, fold_index, seeds, loss, "duration_predictions.parquet")
            h1 = ensemble_detail(model, fold_index, seeds, loss, "h1_predictions.parquet")
            raw = score_candidate(duration, h1, fold=fold, config=config)
            calibration_rows.append(
                {"model": model, "fold": fold["fold_id"], "method": "learned", "coefficient": 1.0, **raw}
            )
            blend_candidates = []
            for coefficient in coefficients:
                metrics = score_candidate(
                    apply_coefficient(duration, coefficient),
                    apply_coefficient(h1, coefficient),
                    fold=fold,
                    config=config,
                )
                blend_candidates.append((coefficient, metrics))
            eligible = [item for item in blend_candidates if item[1]["eligible"]]
            best_blend = min(eligible or blend_candidates, key=lambda item: item[1]["composite_score"])
            calibration_rows.append(
                {"model": model, "fold": fold["fold_id"], "method": "global_blend", "coefficient": best_blend[0], **best_blend[1]}
            )
            shrink = min(
                blend_candidates,
                key=lambda item: macro_rmse(
                    apply_coefficient(
                        duration.loc[
                            duration["sampling_view"].eq("native")
                            & duration["requested_duration_s"].eq(16.0)
                        ],
                        item[0],
                    ),
                    "prediction_m",
                ),
            )
            calibration_rows.append(
                {"model": model, "fold": fold["fold_id"], "method": "shrinkage", "coefficient": shrink[0], **shrink[1]}
            )

            role = pd.read_parquet(cache_root / f"dev/fold_{fold_index}/validation_windows.parquet")
            lookup = pd.read_parquet(
                lookup_path,
                filters=[("sequence_id", "in", list(fold["validation_groups"]))],
            )
            role = attach_feature_lookup(role, lookup)
            checkpoint = EXPERIMENT_ROOT / (
                f"checkpoints/focused_full/{model}/{fold['fold_id']}/seed_{seeds[0]}/{loss}/normalizer.json"
            )
            if not checkpoint.is_file():
                checkpoint = cache_root / f"dev/fold_{fold_index}/training_normalizer.json"
            normalizer = WindowNormalizer.load(checkpoint)
            duration_gate = gate_feature_frame(
                duration,
                role.loc[role["window_kind"].eq("duration")],
                normalizer=normalizer,
                training_groups=list(fold["train_groups"]),
            )
            h1_gate = gate_feature_frame(
                h1,
                role.loc[role["window_kind"].eq("event") & role["event_horizon"].eq(1)],
                normalizer=normalizer,
                training_groups=list(fold["train_groups"]),
            )
            oof_gate_rows, oof_plan = build_inner_training_oof_rows(
                model=model,
                fold_index=fold_index,
                fold=fold,
                seed=seeds[0],
                loss=loss,
                config=config,
                epochs=args.oof_epochs,
                patience=args.oof_patience,
                resume=args.resume,
                device=device,
            )
            gate_candidates = []
            gate_root = EXPERIMENT_ROOT / f"checkpoints/safe_gate/{model}/{fold['fold_id']}"
            gate_root.mkdir(parents=True, exist_ok=True)
            for penalty in map(float, config["safe_fusion"]["gate_penalties"]):
                fitted = fit_gate(oof_gate_rows, penalty=penalty)
                gate_d = apply_gate(fitted, duration_gate)
                gate_h1 = apply_gate(fitted, h1_gate)
                gain = np.abs(
                    duration_gate["physics_prediction_m"]
                    - duration_gate["reference_m"]
                ) - np.abs(
                    duration_gate["learned_prediction_m"]
                    - duration_gate["reference_m"]
                )
                corr = (
                    float(np.corrcoef(gate_d, gain)[0, 1])
                    if np.std(gate_d) > 0 and np.std(gain) > 0
                    else float("nan")
                )
                candidate_duration = duration.copy()
                candidate_h1 = h1.copy()
                candidate_duration["prediction_m"] = candidate_duration["physics_prediction_m"] + gate_d * (
                    candidate_duration["prediction_m"] - candidate_duration["physics_prediction_m"]
                )
                candidate_h1["prediction_m"] = candidate_h1["physics_prediction_m"] + gate_h1 * (
                    candidate_h1["prediction_m"] - candidate_h1["physics_prediction_m"]
                )
                metrics = score_candidate(candidate_duration, candidate_h1, fold=fold, config=config)
                metrics.update(
                    {
                        "mean_gate": float(np.mean(gate_d)),
                        "fallback_rate": float(
                            np.mean(gate_d < float(config["safe_fusion"]["fallback_gate_threshold"]))
                        ),
                        "gate_gain_correlation": corr,
                        "gate_fit_objective": fitted.objective,
                        "gate_fit_converged": fitted.converged,
                        "gate_oof_sequence_count": int(
                            oof_gate_rows["sequence_id"].nunique()
                        ),
                    }
                )
                metrics["hard_constraints"]["gate_fit_converged"] = bool(
                    fitted.converged
                )
                metrics["eligible"] = bool(
                    metrics["eligible"] and fitted.converged
                )
                gate_candidates.append((penalty, metrics, fitted))
                for view, values in pd.DataFrame(
                    {"sampling_view": duration["sampling_view"], "gate": gate_d}
                ).groupby("sampling_view")["gate"]:
                    gate_distribution_rows.append(
                        {
                            "model": model,
                            "fold": fold["fold_id"],
                            "penalty": penalty,
                            "sampling_view": view,
                            "mean_gate": float(values.mean()),
                            "fallback_rate": float(
                                np.mean(values < float(config["safe_fusion"]["fallback_gate_threshold"]))
                            ),
                        }
                    )
            eligible_gate = [item for item in gate_candidates if item[1]["eligible"]]
            best_gate = min(
                eligible_gate or gate_candidates, key=lambda item: item[1]["composite_score"]
            )
            if best_gate[2] is not None:
                with (gate_root / "gate.pkl").open("wb") as stream:
                    pickle.dump(best_gate[2], stream)
            write_json(
                gate_root / "gate_config.json",
                {
                    "penalty": best_gate[0],
                    "feature_names": list(GATE_FEATURES),
                    "gate_fit_role": "inner_training_sequence_oof",
                    "gate_hyperparameter_selection_role": "inner_validation",
                    "base_predictions_complete_sequence_oof": True,
                    "base_oof_seed": seeds[0],
                    "base_oof_epochs": args.oof_epochs,
                    "base_oof_patience": args.oof_patience,
                    "crossfit_plan": oof_plan,
                    "outer_test_reference_loaded": False,
                    "perfloc_reference_loaded": False,
                },
            )
            calibration_rows.append(
                {
                    "model": model,
                    "fold": fold["fold_id"],
                    "method": "safe_gate",
                    "coefficient": float("nan"),
                    "gate_penalty": best_gate[0],
                    **best_gate[1],
                }
            )
    calibration = pd.DataFrame(calibration_rows)
    calibration.to_csv(EXPERIMENT_ROOT / "results/dev/safe_fusion_calibration.csv", index=False)
    pd.DataFrame(gate_distribution_rows).to_csv(
        EXPERIMENT_ROOT / "results/dev/safe_gate_view_distribution.csv", index=False
    )
    ranking = (
        calibration.groupby(["model", "method"], as_index=False)
        .agg(
            mean_composite_score=("composite_score", "mean"),
            worst_fold_score=("composite_score", "max"),
            eligible_fold_count=("eligible", "sum"),
            mean_rmse_16s_m=("rmse_16s_m", "mean"),
            mean_terminal_m=("terminal_m", "mean"),
            mean_mismatch_m=("mismatch_m", "mean"),
            mean_fusion_ate_m=("fusion_ate_m", "mean"),
        )
        .sort_values(["eligible_fold_count", "mean_composite_score"], ascending=[False, True])
        .reset_index(drop=True)
    )
    ranking["safe_fusion_rank"] = range(1, len(ranking) + 1)
    ranking.to_csv(EXPERIMENT_ROOT / "tables/safe_fusion_validation_ranking.csv", index=False)
    best = ranking.iloc[0]
    write_json(
        EXPERIMENT_ROOT / "results/dev/safe_fusion_summary.json",
        {
            "complete": True,
            "selected_model": str(best["model"]),
            "selected_method": str(best["method"]),
            "selected_loss_set": losses[str(best["model"])],
            "mean_validation_composite_score": float(best["mean_composite_score"]),
            "outer_test_loaded": False,
            "perfloc_loaded": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

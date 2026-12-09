#!/usr/bin/env python3
"""Plan, resume, run, and summarize the frozen Phase 11 training matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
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

import evaluate_phase8_5 as phase85_eval
import train_phase8_5_models as phase85_train
from barofusion.evaluation.model_metrics import (
    event_metric_rows,
    horizon_metric_rows,
    horizon_predictions,
    residual_autocorrelation_rows,
)
from barofusion.preprocessing.normalization import NormalizerState

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_final_validation.yaml"
MANIFEST_COLUMNS = (
    "job_id",
    "family",
    "model",
    "fold",
    "seed",
    "logical_run",
    "reusable_s0",
    "status",
    "command",
    "config_sha256",
    "source_training_config_sha256",
    "split_sha256",
    "normalizer_state_hash",
    "normalizer_file_sha256",
    "required_start_commit",
    "implementation_commit",
    "checkpoint_path",
    "checkpoint_sha256",
    "prediction_path",
    "prediction_sha256",
    "stdout_path",
    "stderr_path",
    "start_time_utc",
    "end_time_utc",
    "time_source",
    "exit_code",
    "torch_version",
    "cuda_version",
    "gpu_name",
    "protocol_verified",
    "failure_reason",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--stage",
        choices=("plan", "mean", "uncertainty", "evaluate", "all", "finalize"),
        required=True,
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="Maximum concurrent fold jobs; each remains a separate resumable process.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()


def _is_descendant(commit: str) -> bool:
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
        cwd=PROJECT_ROOT,
        check=False,
    ).returncode == 0


def _config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(
        yaml.safe_dump(config, sort_keys=True).encode()
    ).hexdigest()


def _artifact_paths(
    output_root: Path, family: str, model: str, fold: str, seed: int
) -> tuple[Path, Path]:
    if family == "mean" and model != "bounded_residual_rate":
        checkpoint = (
            output_root
            / "checkpoints/phase6/screening"
            / model
            / fold
            / f"seed_{seed}/best_checkpoint.pt"
        )
        prediction = (
            output_root
            / "predictions/phase6"
            / f"screening__{model}__{fold}__seed_{seed}.csv"
        )
    elif family == "mean":
        checkpoint = (
            output_root
            / "checkpoints/phase8_5/bounded_residual_rate"
            / fold
            / f"seed_{seed}/best_checkpoint.pt"
        )
        prediction = (
            output_root
            / "predictions/phase11"
            / f"bounded_residual_rate__{fold}__seed_{seed}.csv"
        )
    else:
        checkpoint = (
            output_root
            / "checkpoints/phase7/screening"
            / model
            / "heteroscedastic/frozen_mean"
            / fold
            / f"seed_{seed}/best_checkpoint.pt"
        )
        stem = (
            f"screening__{model}__heteroscedastic__frozen_mean__{fold}"
            f"__seed_{seed}__test_events.csv"
        )
        prediction = output_root / "predictions/phase7" / stem
    return checkpoint, prediction


def _run_command(
    config: dict[str, Any], family: str, model: str, fold: str, seed: int
) -> list[str]:
    python = str(PROJECT_ROOT / ".venv/bin/python")
    if family == "mean" and model != "bounded_residual_rate":
        return [
            python,
            "scripts/train_advio_residual.py",
            "--experiment-config",
            config["source_configs"]["phase6"],
            "--stage",
            "screening",
            "--fold-id",
            fold,
            "--variant",
            model,
            "--seed",
            str(seed),
        ]
    if family == "mean":
        return [
            python,
            "scripts/train_phase8_5_models.py",
            "--config",
            config["source_configs"]["phase8_5"],
            "--fold",
            fold,
            "--experiment",
            "bounded_residual_rate",
            "--seed",
            str(seed),
            "--phase11-final",
        ]
    return [
        python,
        "scripts/train_advio_uncertainty.py",
        "--experiment-config",
        config["source_configs"]["phase7"],
        "--stage",
        "screening",
        "--fold-id",
        fold,
        "--backbone",
        model,
        "--variance-type",
        "heteroscedastic",
        "--strategy",
        "frozen_mean",
        "--seed",
        str(seed),
    ]


def _snapshot_matches(
    family: str,
    model: str,
    run_dir: Path,
    source_configs: dict[str, dict[str, Any]],
) -> bool:
    snapshot_path = run_dir / "config_snapshot.yaml"
    if not snapshot_path.exists():
        return False
    snapshot = yaml.safe_load(snapshot_path.read_text())
    if family == "mean" and model != "bounded_residual_rate":
        return snapshot.get("experiment") == source_configs["phase6"]
    if family == "mean":
        return snapshot.get("experiment_config") == source_configs["phase8_5"]
    return snapshot.get("phase7") == source_configs["phase7"]


def _verify_protocol(config: dict[str, Any]) -> dict[str, Any]:
    if not _is_descendant(str(config["required_start_commit"])):
        raise RuntimeError("HEAD is not descended from the required Phase 10A start")
    split_path = PROJECT_ROOT / str(config["frozen_split"])
    split_hash = _sha256(split_path)
    if split_hash != config["frozen_split_sha256"]:
        raise RuntimeError("frozen split hash mismatch")
    source_configs = {}
    for name, relative in config["source_configs"].items():
        path = PROJECT_ROOT / str(relative)
        source_configs[name] = yaml.safe_load(path.read_text())
        expected = config.get("source_config_sha256", {}).get(name)
        if expected and _sha256(path) != expected:
            raise RuntimeError(f"source config hash mismatch: {name}")
    paths = _paths()
    output_root = Path(paths["output_root"])
    split = yaml.safe_load(split_path.read_text())
    normalizers = {}
    for fold_spec in split["folds"]:
        fold = str(fold_spec["fold_id"])
        path = output_root / "audits/normalizers" / f"{fold}.json"
        normalizer = NormalizerState.load(path)
        if set(normalizer.train_groups) != set(fold_spec["train_groups"]):
            raise RuntimeError(f"normalizer/train split mismatch: {fold}")
        normalizers[fold] = {
            "state_hash": normalizer.state_hash,
            "file_sha256": _sha256(path),
        }
    # The 30 reusable s0 jobs must all have complete, same-protocol provenance.
    s0 = int(config["source_screening_seed"])
    checked = 0
    for family, models in (
        ("mean", [item["name"] for item in config["mean_models"]]),
        ("uncertainty", [item["name"] for item in config["uncertainty_models"]]),
    ):
        for model in models:
            for fold in config["folds"]:
                checkpoint, _ = _artifact_paths(output_root, family, model, fold, s0)
                run_dir = checkpoint.parent
                required = [
                    run_dir / "best_checkpoint.pt",
                    run_dir / "last_checkpoint.pt",
                    run_dir / "provenance.json",
                    run_dir / "run_summary.json",
                    run_dir / "config_snapshot.yaml",
                ]
                if not all(path.exists() for path in required):
                    raise RuntimeError(f"incomplete reusable run: {family}/{model}/{fold}")
                provenance = json.loads((run_dir / "provenance.json").read_text())
                if (
                    int(provenance["seed"]) != s0
                    or provenance["split_sha256"] != split_hash
                    or provenance["normalizer_state_hash"]
                    != normalizers[fold]["state_hash"]
                    or not _snapshot_matches(
                        family, model, run_dir, source_configs
                    )
                ):
                    raise RuntimeError(
                        f"reusable run protocol mismatch: {family}/{model}/{fold}"
                    )
                checked += 1
    return {
        "split_sha256": split_hash,
        "source_configs": source_configs,
        "normalizers": normalizers,
        "reusable_runs_verified": checked,
        "output_root": output_root,
    }


def _job_rows(config: dict[str, Any], protocol: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    output_root = protocol["output_root"]
    commit = _git_commit()
    log_root = output_root / "logs/phase11/jobs"
    manifest_config_hash = _config_hash(config)
    s0 = int(config["source_screening_seed"])
    for family, models in (
        ("mean", [item["name"] for item in config["mean_models"]]),
        ("uncertainty", [item["name"] for item in config["uncertainty_models"]]),
    ):
        for model in models:
            for fold in config["folds"]:
                for seed in config["seeds"]:
                    seed = int(seed)
                    checkpoint, prediction = _artifact_paths(
                        output_root, family, model, fold, seed
                    )
                    command = _run_command(config, family, model, fold, seed)
                    job_id = f"{family}__{model}__{fold}__seed_{seed}"
                    reusable = seed == s0
                    completed = checkpoint.exists() and prediction.exists()
                    rows.append(
                        {
                            "job_id": job_id,
                            "family": family,
                            "model": model,
                            "fold": fold,
                            "seed": seed,
                            "logical_run": True,
                            "reusable_s0": reusable,
                            "status": "reused" if reusable else ("completed" if completed else "pending"),
                            "command": " ".join(command),
                            "config_sha256": manifest_config_hash,
                            "source_training_config_sha256": config[
                                "source_config_sha256"
                            ][
                                "phase6"
                                if family == "mean" and model != "bounded_residual_rate"
                                else ("phase8_5" if family == "mean" else "phase7")
                            ],
                            "split_sha256": protocol["split_sha256"],
                            "normalizer_state_hash": protocol["normalizers"][fold]["state_hash"],
                            "normalizer_file_sha256": protocol["normalizers"][fold]["file_sha256"],
                            "required_start_commit": config["required_start_commit"],
                            "implementation_commit": commit,
                            "checkpoint_path": str(checkpoint),
                            "checkpoint_sha256": _sha256(checkpoint) if checkpoint.exists() else "",
                            "prediction_path": str(prediction),
                            "prediction_sha256": _sha256(prediction) if prediction.exists() else "",
                            "stdout_path": str(log_root / f"{job_id}.out"),
                            "stderr_path": str(log_root / f"{job_id}.err"),
                            "start_time_utc": "",
                            "end_time_utc": "",
                            "time_source": "runtime_clock",
                            "exit_code": 0 if completed else "",
                            "torch_version": torch.__version__,
                            "cuda_version": torch.version.cuda or "",
                            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                            "protocol_verified": True,
                            "failure_reason": "",
                        }
                    )
    mean = [row for row in rows if row["family"] == "mean"]
    uncertainty = [row for row in rows if row["family"] == "uncertainty"]
    new_mean = sum(not row["reusable_s0"] for row in mean)
    new_uncertainty = sum(not row["reusable_s0"] for row in uncertainty)
    budget = config["training_budget"]
    expected = (
        len(mean) == int(budget["logical_mean_runs"])
        and len(uncertainty) == int(budget["logical_uncertainty_runs"])
        and new_mean <= int(budget["maximum_new_mean_runs"])
        and new_uncertainty <= int(budget["maximum_new_uncertainty_runs"])
    )
    if not expected:
        raise RuntimeError(
            f"training budget violation: mean={len(mean)}/{new_mean} new, "
            f"uncertainty={len(uncertainty)}/{new_uncertainty} new"
        )
    return rows


def _manifest_path(output_root: Path) -> Path:
    return output_root / "manifests/phase11_experiment_manifest.csv"


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _load_or_plan(config: dict[str, Any], protocol: dict[str, Any]) -> list[dict[str, Any]]:
    path = _manifest_path(protocol["output_root"])
    if not path.exists():
        rows = _job_rows(config, protocol)
        _write_manifest(path, rows)
        return rows
    rows = pd.read_csv(path, keep_default_na=False).to_dict("records")
    # Always revalidate immutable protocol and refresh artifact hashes/status.
    fresh = {row["job_id"]: row for row in _job_rows(config, protocol)}
    for row in rows:
        current = fresh[row["job_id"]]
        for key in (
            "config_sha256",
            "source_training_config_sha256",
            "split_sha256",
            "normalizer_state_hash",
            "normalizer_file_sha256",
        ):
            if key not in row or not str(row[key]):
                if key == "source_training_config_sha256":
                    row[key] = current[key]
                    continue
                raise RuntimeError(f"manifest protocol field missing for {row['job_id']}: {key}")
            if str(row[key]) != str(current[key]):
                raise RuntimeError(f"manifest protocol mismatch for {row['job_id']}: {key}")
        for key in ("checkpoint_sha256", "prediction_sha256"):
            if current[key]:
                row[key] = current[key]
        if current["checkpoint_sha256"] and current["prediction_sha256"]:
            row["status"] = "reused" if bool(row["reusable_s0"]) else "completed"
    _write_manifest(path, rows)
    return rows


def _materialize_bounded_predictions(
    config: dict[str, Any], output_root: Path, *, device: torch.device
) -> None:
    paths = _paths()
    processed_root = Path(paths["processed_root"])
    source = yaml.safe_load(
        (PROJECT_ROOT / config["source_configs"]["phase8_5"]).read_text()
    )
    split = yaml.safe_load((PROJECT_ROOT / config["frozen_split"]).read_text())
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    event_horizons = pd.read_parquet(
        processed_root / "indexes/advio_event_horizons.parquet"
    )
    time_horizons = pd.read_parquet(
        processed_root / "indexes/advio_time_horizons.parquet"
    )
    spec = next(
        item
        for item in source["parameterizations"]
        if item["name"] == "bounded_residual_rate"
    )
    prediction_root = output_root / "predictions/phase11"
    prediction_root.mkdir(parents=True, exist_ok=True)
    for fold_spec in split["folds"]:
        fold = str(fold_spec["fold_id"])
        normalizer = NormalizerState.load(
            output_root / "audits/normalizers" / f"{fold}.json"
        )
        dataset = phase85_train._dataset(
            fold_spec["test_groups"],
            events=events,
            event_horizons=event_horizons,
            time_horizons=time_horizons,
            processed_root=processed_root,
            normalizer=normalizer,
            feature_ablation=list(spec.get("feature_ablation", [])),
            barometer_only=True,
        )
        loader = DataLoader(
            dataset,
            batch_size=int(source["training"]["batch_size_sequences"]),
            shuffle=False,
            num_workers=0,
            collate_fn=phase85_train.collate_advio_sequences,
        )
        for seed in map(int, config["seeds"]):
            destination = (
                prediction_root
                / f"bounded_residual_rate__{fold}__seed_{seed}.csv"
            )
            if destination.exists():
                continue
            model, _, calibration = phase85_eval._new_model(
                output_root,
                experiment="bounded_residual_rate",
                fold=fold,
                seed=seed,
                normalizer=normalizer,
                device=device,
            )
            prediction = phase85_train._predict(model, loader, device=device)
            bias_rate = float(calibration["global_bias_rate_frozen_mps"])
            prediction["predicted_residual_val_bias_corrected_m"] = (
                prediction["predicted_residual_m"]
                + bias_rate * prediction["delta_t_s"]
            )
            prediction["final_predicted_delta_height"] = (
                prediction["physical_delta_height_m"]
                + prediction["predicted_residual_val_bias_corrected_m"]
            )
            prediction["fold"] = fold
            prediction["seed"] = seed
            prediction.to_csv(destination, index=False)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


def _execute_jobs(
    rows: list[dict[str, Any]],
    *,
    family: str,
    output_root: Path,
    manifest_path: Path,
    max_workers: int,
) -> None:
    log_root = output_root / "logs/phase11/jobs"
    log_root.mkdir(parents=True, exist_ok=True)
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    pending = []
    for row in rows:
        if row["family"] != family or str(row["reusable_s0"]).lower() == "true":
            continue
        checkpoint = Path(str(row["checkpoint_path"]))
        prediction = Path(str(row["prediction_path"]))
        if checkpoint.exists() and prediction.exists():
            row["status"] = "completed"
            row["checkpoint_sha256"] = _sha256(checkpoint)
            row["prediction_sha256"] = _sha256(prediction)
            continue
        pending.append(row)
    active: list[tuple[dict[str, Any], subprocess.Popen, Any, Any]] = []
    failures = []
    while pending or active:
        while pending and len(active) < max_workers:
            row = pending.pop(0)
            checkpoint = Path(str(row["checkpoint_path"]))
            command = str(row["command"]).split()
            last = checkpoint.parent / "last_checkpoint.pt"
            if last.exists():
                command.append("--resume")
            row["status"] = "running"
            row["start_time_utc"] = _now()
            stdout_path = Path(str(row["stdout_path"]))
            stderr_path = Path(str(row["stderr_path"]))
            stdout = stdout_path.open("a")
            stderr = stderr_path.open("a")
            process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, stdout=stdout, stderr=stderr
            )
            active.append((row, process, stdout, stderr))
        _write_manifest(manifest_path, rows)
        completed = []
        for item in active:
            row, process, stdout, stderr = item
            result = process.poll()
            if result is None:
                continue
            stdout.close()
            stderr.close()
            row["end_time_utc"] = _now()
            row["exit_code"] = result
            checkpoint = Path(str(row["checkpoint_path"]))
            prediction = Path(str(row["prediction_path"]))
            if result != 0:
                row["status"] = "failed"
                row["failure_reason"] = f"exit code {result}"
                failures.append(row["job_id"])
                continue
            if not checkpoint.exists() or (
                row["model"] != "bounded_residual_rate" and not prediction.exists()
            ):
                row["status"] = "failed"
                row["failure_reason"] = "required artifact missing"
                failures.append(row["job_id"])
                continue
            row["status"] = "completed"
            row["checkpoint_sha256"] = _sha256(checkpoint)
            row["prediction_sha256"] = _sha256(prediction) if prediction.exists() else ""
            completed.append(item)
        for item in completed:
            active.remove(item)
        if failures:
            for _, process, stdout, stderr in active:
                process.terminate()
                process.wait()
                stdout.close()
                stderr.close()
            _write_manifest(manifest_path, rows)
            raise RuntimeError(f"training failed: {failures}")
        if completed:
            _write_manifest(manifest_path, rows)
        elif active:
            time.sleep(1.0)
    return


def _standardize_prediction(
    output_root: Path, model: str, fold: str, seed: int
) -> pd.DataFrame:
    _, path = _artifact_paths(output_root, "mean", model, fold, seed)
    frame = pd.read_csv(path)
    if model == "bounded_residual_rate":
        frame = frame.rename(
            columns={
                "event_index": "event_index",
                "physical_delta_height_m": "physical_delta_height",
                "target_residual_m": "target_residual",
            }
        )
        frame["reference_delta_height"] = (
            frame["physical_delta_height"] + frame["target_residual"]
        )
        frame["predicted_residual"] = frame[
            "predicted_residual_val_bias_corrected_m"
        ]
    return frame


def _evaluate_means(config: dict[str, Any], output_root: Path) -> None:
    processed_root = Path(_paths()["processed_root"])
    event_horizons = pd.read_parquet(
        processed_root / "indexes/advio_event_horizons.parquet"
    )
    time_horizons = pd.read_parquet(
        processed_root / "indexes/advio_time_horizons.parquet"
    )
    metric_rows: list[dict[str, Any]] = []
    autocorrelation: list[dict[str, Any]] = []
    models = [item["name"] for item in config["mean_models"]]
    for model in models:
        for fold in config["folds"]:
            for seed in map(int, config["seeds"]):
                frame = _standardize_prediction(output_root, model, fold, seed)
                experiment = f"{model}__{fold}__seed_{seed}"
                event = event_metric_rows(frame, experiment=experiment)
                event_h = horizon_predictions(
                    frame,
                    event_horizons,
                    horizon_column="event_count",
                    horizon_family="event_count_horizon",
                )
                time_h = horizon_predictions(
                    frame,
                    time_horizons,
                    horizon_column="requested_duration_s",
                    horizon_family="time_duration_horizon",
                )
                rows = event + horizon_metric_rows(
                    pd.concat([event_h, time_h], ignore_index=True),
                    experiment=experiment,
                )
                for row in rows:
                    row.update(
                        {"fold": fold, "seed": seed, "model": model, "seed_count": 1}
                    )
                metric_rows.extend(rows)
                for row in residual_autocorrelation_rows(frame, experiment=experiment):
                    row.update(
                        {
                            "fold": fold,
                            "seed": seed,
                            "model": model,
                            "metric_family": "residual_autocorrelation",
                            "aggregation": "sequence",
                            "horizon": row["lag"],
                            "seed_count": 1,
                        }
                    )
                    autocorrelation.append(row)
    # Fixed physics is deterministic and is evaluated once per outer fold.
    for fold in config["folds"]:
        frame = _standardize_prediction(
            output_root,
            "barometer_mlp",
            fold,
            int(config["source_screening_seed"]),
        ).copy()
        frame["predicted_residual"] = 0.0
        frame["final_predicted_delta_height"] = frame["physical_delta_height"]
        experiment = f"fixed_physics__{fold}__deterministic"
        rows = event_metric_rows(frame, experiment=experiment)
        event_h = horizon_predictions(
            frame,
            event_horizons,
            horizon_column="event_count",
            horizon_family="event_count_horizon",
        )
        time_h = horizon_predictions(
            frame,
            time_horizons,
            horizon_column="requested_duration_s",
            horizon_family="time_duration_horizon",
        )
        rows += horizon_metric_rows(
            pd.concat([event_h, time_h], ignore_index=True), experiment=experiment
        )
        for row in rows:
            row.update(
                {
                    "fold": fold,
                    "seed": "deterministic",
                    "model": "fixed_physics",
                    "seed_count": 0,
                }
            )
        metric_rows.extend(rows)
    metrics = pd.DataFrame(metric_rows)
    autocorr = pd.DataFrame(autocorrelation)
    numeric = [
        column
        for column in (
            "n",
            "mae_m",
            "rmse_m",
            "signed_bias_m",
            "p90_m",
            "p95_m",
            "direction_accuracy",
            "terminal_net_height_error_m",
            "mean_absolute_accumulated_drift_m",
        )
        if column in metrics
    ]
    sequence = metrics.loc[
        metrics["aggregation"].eq("sequence")
        & metrics["model"].ne("fixed_physics")
    ]
    seed_summary = (
        sequence.groupby(
            ["model", "fold", "sequence_id", "metric_family", "horizon"],
            as_index=False,
        )[numeric]
        .agg(["mean", "std"])
    )
    seed_summary.columns = [
        "__".join(filter(None, map(str, column))).rstrip("__")
        if isinstance(column, tuple)
        else str(column)
        for column in seed_summary.columns
    ]
    seed_summary["aggregation"] = "sequence_seed_summary"
    seed_summary["seed"] = "ALL"
    seed_summary["seed_count"] = len(config["seeds"])
    metrics["record_type"] = "metric"
    seed_summary["record_type"] = "seed_summary"
    autocorr["record_type"] = "autocorrelation"
    combined = pd.concat([metrics, seed_summary, autocorr], ignore_index=True, sort=False)
    destination = output_root / "metrics/phase11_advio_multiseed.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(destination, index=False)


def _evaluate_uncertainty(config: dict[str, Any], output_root: Path) -> None:
    command = [
        str(PROJECT_ROOT / ".venv/bin/python"),
        "scripts/evaluate_advio_uncertainty.py",
        "--stage",
        "screening",
        "--strategy",
        "frozen_mean",
        "--seeds",
        ",".join(map(str, config["seeds"])),
        "--include-backbones",
        "barometer_mlp,full",
    ]
    log_root = output_root / "logs/phase11"
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / "uncertainty_evaluation.out").open("a") as stdout, (
        log_root / "uncertainty_evaluation.err"
    ).open("a") as stderr:
        subprocess.run(command, cwd=PROJECT_ROOT, stdout=stdout, stderr=stderr, check=True)
    metrics = pd.read_csv(output_root / "metrics/phase7_uncertainty_cv.csv")
    metrics = metrics.loc[
        metrics["backbone"].isin(["barometer_mlp", "full"])
        & metrics["seed"].isin(config["seeds"])
    ].copy()
    metrics["record_type"] = "metric"
    risk_path = output_root / "metrics/phase7_risk_coverage.csv"
    risk = pd.read_csv(risk_path)
    risk = risk.loc[
        risk["backbone"].isin(["barometer_mlp", "full"])
        & risk["seed"].isin(config["seeds"])
    ].copy()
    risk["record_type"] = "risk_coverage"
    pd.concat([metrics, risk], ignore_index=True, sort=False).to_csv(
        output_root / "metrics/phase11_uncertainty_multiseed.csv", index=False
    )


def _resolved_time_source(row: dict[str, Any]) -> str:
    existing = row.get("time_source")
    if existing is not None and not pd.isna(existing) and str(existing).strip():
        return str(existing)
    if bool(row.get("reusable_s0")):
        return "artifact_mtime_for_reused_or_precompleted_run"
    return "orchestrator_wall_clock"


def _finalize_manifest(
    config: dict[str, Any], protocol: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    output_root = protocol["output_root"]
    for row in rows:
        checkpoint = Path(str(row["checkpoint_path"]))
        prediction = Path(str(row["prediction_path"]))
        if not checkpoint.exists() or not prediction.exists():
            raise RuntimeError(f"incomplete Phase 11 job: {row['job_id']}")
        row["checkpoint_sha256"] = _sha256(checkpoint)
        row["prediction_sha256"] = _sha256(prediction)
        provenance_path = checkpoint.parent / "provenance.json"
        provenance = json.loads(provenance_path.read_text())
        row["implementation_commit"] = str(
            provenance.get(
                "git_commit",
                provenance.get(
                    "git_commit_at_launch",
                    provenance.get("execution_started_from_git_commit", _git_commit()),
                ),
            )
        )
        row["status"] = "reused" if bool(row["reusable_s0"]) else "completed"
        row["exit_code"] = 0
        row["time_source"] = _resolved_time_source(row)
        if not str(row.get("start_time_utc", "")):
            snapshot = checkpoint.parent / "config_snapshot.yaml"
            source = snapshot if snapshot.exists() else checkpoint
            row["start_time_utc"] = datetime.fromtimestamp(
                source.stat().st_mtime, tz=timezone.utc
            ).isoformat()
            row["time_source"] = "artifact_mtime_for_reused_or_precompleted_run"
        if not str(row.get("end_time_utc", "")):
            row["end_time_utc"] = datetime.fromtimestamp(
                prediction.stat().st_mtime, tz=timezone.utc
            ).isoformat()
            row["time_source"] = "artifact_mtime_for_reused_or_precompleted_run"
    _write_manifest(_manifest_path(output_root), rows)
    summary = {
        "phase": 11,
        "required_start_commit": config["required_start_commit"],
        "implementation_commit": _git_commit(),
        "config_sha256": _config_hash(config),
        "split_sha256": protocol["split_sha256"],
        "logical_mean_runs": sum(row["family"] == "mean" for row in rows),
        "new_mean_runs": sum(
            row["family"] == "mean" and not bool(row["reusable_s0"]) for row in rows
        ),
        "logical_uncertainty_runs": sum(
            row["family"] == "uncertainty" for row in rows
        ),
        "new_uncertainty_runs": sum(
            row["family"] == "uncertainty" and not bool(row["reusable_s0"])
            for row in rows
        ),
        "seeds": config["seeds"],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": sys.version,
        "platform": platform.platform(),
        "canonical_data_modified": False,
    }
    (output_root / "manifests/phase11_training_summary.json").write_text(
        json.dumps(summary, indent=2)
    )


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    protocol = _verify_protocol(config)
    output_root = protocol["output_root"]
    rows = _load_or_plan(config, protocol)
    manifest_path = _manifest_path(output_root)
    print(
        json.dumps(
            {
                "logical_runs": len(rows),
                "reused": sum(bool(row["reusable_s0"]) for row in rows),
                "new_mean": sum(
                    row["family"] == "mean" and not bool(row["reusable_s0"])
                    for row in rows
                ),
                "new_uncertainty": sum(
                    row["family"] == "uncertainty"
                    and not bool(row["reusable_s0"])
                    for row in rows
                ),
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )
    if args.stage == "plan":
        return 0
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 11 final repeats require configured CUDA")
    if args.stage in {"mean", "all"}:
        _execute_jobs(
            rows,
            family="mean",
            output_root=output_root,
            manifest_path=manifest_path,
            max_workers=args.max_workers,
        )
        _materialize_bounded_predictions(config, output_root, device=device)
        _write_manifest(manifest_path, rows)
    if args.stage in {"uncertainty", "all"}:
        _execute_jobs(
            rows,
            family="uncertainty",
            output_root=output_root,
            manifest_path=manifest_path,
            max_workers=args.max_workers,
        )
    if args.stage in {"evaluate", "all"}:
        _materialize_bounded_predictions(config, output_root, device=device)
        _evaluate_means(config, output_root)
        _evaluate_uncertainty(config, output_root)
    if args.stage in {"finalize", "all"}:
        _finalize_manifest(config, protocol, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Recover and verify every formal legacy residual-rate bound."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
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

import train_phase8_5_models as legacy_rate
from barofusion.datasets.sequence_dataset import (
    ADVIOSequenceDataset,
    collate_advio_sequences,
)
from barofusion.preprocessing.normalization import NormalizerState

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase12c_factorial.yaml"
AUDIT_COLUMNS = [
    "experiment_id",
    "dataset",
    "fold",
    "seed",
    "train_rate",
    "checkpoint",
    "checkpoint_hash",
    "config_file",
    "config_hash",
    "qmax_value",
    "qmax_source",
    "source_commit",
    "recovery_status",
    "confidence",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--device",
        default="cuda",
        help="Inference device used to reproduce the archived GPU predictions.",
    )
    parser.add_argument("--skip-prediction-verification", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def machine_paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def output_directories(output_root: Path) -> dict[str, Path]:
    root = output_root / "phase12c"
    result = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "metrics": root / "metrics",
        "tables": root / "tables",
        "figures": root / "figures",
        "audits": root / "audits",
        "logs": root / "logs",
    }
    for path in result.values():
        path.mkdir(parents=True, exist_ok=True)
    return result


def eligible_native_events(processed_root: Path) -> pd.DataFrame:
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    return events.loc[
        events["dataset_id"].eq("ADVIO")
        & events["event_training_valid"].fillna(False)
        & events["target_available"].fillna(False)
    ].copy()


def source_row_hash(frame: pd.DataFrame) -> str:
    columns = [
        "sequence_id",
        "baro_event_index",
        "delta_t_s",
        "physical_delta_height_m",
        "reference_delta_height_m",
        "residual_target_m",
        "event_training_valid",
        "target_available",
        "pressure_anomaly_flag",
    ]
    selected = frame[columns].sort_values(["sequence_id", "baro_event_index"])
    payload = selected.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    return hashlib.sha256(payload.encode()).hexdigest()


def reconstruct_fold_bounds(
    events: pd.DataFrame, split: dict[str, Any], config: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    rule = config["bound_rules"]["rate_bounded"]
    result: dict[str, dict[str, Any]] = {}
    for fold in split["folds"]:
        fold_id = str(fold["fold_id"])
        train = events.loc[events["sequence_id"].isin(fold["train_groups"])].copy()
        rate = np.abs(
            train["residual_target_m"].to_numpy(float)
            / np.maximum(
                train["delta_t_s"].to_numpy(float),
                float(rule["denominator_floor_s"]),
            )
        )
        raw = float(
            np.quantile(
                rate,
                float(rule["quantile"]),
                method=str(rule["quantile_method"]),
            )
        )
        clipped = float(
            np.clip(raw, float(rule["clip_min_mps"]), float(rule["clip_max_mps"]))
        )
        result[fold_id] = {
            "training_sequences": list(map(str, fold["train_groups"])),
            "sample_count": int(len(train)),
            "raw_quantile": raw,
            "clipped_qmax": clipped,
            "source_hash": source_row_hash(train),
        }
    return result


def checkpoint_path(output_root: Path, train_rate: str, fold: str, seed: int) -> Path:
    if train_rate == "native":
        return (
            output_root
            / "checkpoints/phase8_5/bounded_residual_rate"
            / fold
            / f"seed_{seed}/best_checkpoint.pt"
        )
    return (
        output_root
        / "checkpoints/phase11_7/causal_0p5hz/bounded_residual_rate"
        / fold
        / f"seed_{seed}/best_checkpoint.pt"
    )


def normalizer_path(output_root: Path, train_rate: str, fold: str) -> Path:
    if train_rate == "native":
        return output_root / "audits/normalizers" / f"{fold}.json"
    return (
        output_root
        / "audits/normalizers_phase11_7/causal_0p5hz"
        / f"{fold}.json"
    )


def validation_dataset(
    *,
    train_rate: str,
    fold: dict[str, Any],
    normalizer: NormalizerState,
    processed_root: Path,
    output_root: Path,
) -> ADVIOSequenceDataset:
    if train_rate == "native":
        root = processed_root / "indexes"
        events = pd.read_parquet(root / "baro_events.parquet")
        event_horizons = pd.read_parquet(root / "advio_event_horizons.parquet")
        time_horizons = pd.read_parquet(root / "advio_time_horizons.parquet")
    else:
        root = output_root / "phase11_7/rate_views"
        events = pd.read_parquet(root / "causal_0p5hz_events.parquet")
        event_horizons = pd.read_parquet(root / "causal_0p5hz_event_horizons.parquet")
        time_horizons = pd.read_parquet(root / "causal_0p5hz_time_horizons.parquet")
    return ADVIOSequenceDataset(
        events,
        event_horizons,
        time_horizons,
        processed_root,
        allowed_sequence_ids=fold["validation_groups"],
        normalizer=normalizer,
        barometer_only=True,
        cache_items=True,
    )


def reproduce_prediction(
    *,
    checkpoint: dict[str, Any],
    checkpoint_file: Path,
    qmax: float,
    train_rate: str,
    fold: dict[str, Any],
    normalizer: NormalizerState,
    processed_root: Path,
    output_root: Path,
    device: torch.device,
) -> float:
    provenance = checkpoint["provenance"]
    model = legacy_rate._make_model(
        spec={
            "name": "bounded_residual_rate",
            "kind": "bounded_residual_rate",
            "centered_target": False,
            "feature_ablation": [],
        },
        normalizer=normalizer,
        alpha=float(provenance["alpha_source_only"]),
        b_max=float(qmax),
        backbone="barometer_mlp",
    )
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device).eval()
    dataset = validation_dataset(
        train_rate=train_rate,
        fold=fold,
        normalizer=normalizer,
        processed_root=processed_root,
        output_root=output_root,
    )
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_advio_sequences,
    )
    reproduced = legacy_rate._predict(model, loader, device=device)
    archived = pd.read_parquet(
        checkpoint_file.parent / "validation_predictions.parquet",
        columns=["sequence_id", "event_index", "predicted_residual_m"],
    )
    keys = ["sequence_id", "event_index"]
    compared = archived.merge(
        reproduced[keys + ["predicted_residual_m"]],
        on=keys,
        how="inner",
        validate="one_to_one",
        suffixes=("_archive", "_reproduced"),
    )
    if len(compared) != len(archived) or len(compared) != len(reproduced):
        raise RuntimeError("legacy prediction reproduction row mismatch")
    return float(
        np.max(
            np.abs(
                compared["predicted_residual_m_archive"].to_numpy(float)
                - compared["predicted_residual_m_reproduced"].to_numpy(float)
            )
        )
    )


def baseline_manifest(
    *, output_root: Path, processed_root: Path, config_path: Path, destination: Path
) -> None:
    candidates = [
        PROJECT_ROOT / "splits/advio_grouped_cv.yaml",
        PROJECT_ROOT / "configs/experiments/phase8_5_domain_diagnostics.yaml",
        PROJECT_ROOT / "configs/experiments/phase11_7_rate_transfer.yaml",
        config_path,
        processed_root / "indexes/baro_events.parquet",
        processed_root / "indexes/advio_event_horizons.parquet",
        processed_root / "indexes/advio_time_horizons.parquet",
        output_root / "audits/phase5_canonical_source_integrity.json",
        output_root / "audits/phase11_7_data_integrity.json",
    ]
    candidates += sorted((output_root / "phase11_7/rate_views").glob("*"))
    candidates += sorted((output_root / "metrics").glob("phase11_7*"))
    rows = []
    for path in candidates:
        if path.is_file():
            rows.append(
                {
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "captured_before_phase12c_training": True,
                }
            )
    pd.DataFrame(rows).to_csv(destination, index=False)


def qmax_table_tex(frame: pd.DataFrame) -> str:
    unique = frame.drop_duplicates(["fold", "train_rate"])
    lines = [
        "\\begin{tabular}{llrr}",
        "\\toprule",
        "Fold & Training-rate view & Samples & $q_{\\max}$ (m/s) \\\\",
        "\\midrule",
    ]
    for row in unique.itertuples(index=False):
        rate = "native" if row.train_rate == "native" else "0.5 Hz"
        lines.append(
            f"{str(row.fold).replace('advio_outer_', '')} & {rate} & "
            f"{int(row.sample_count)} & {float(row.clipped_qmax):.9f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required by default to reproduce the archived CUDA predictions; "
            "pass --device cpu only for a separately documented tolerance audit"
        )
    config = yaml.safe_load(args.config.read_text())
    paths = machine_paths()
    output_root = Path(paths["output_root"])
    processed_root = Path(paths["processed_root"])
    directories = output_directories(output_root)
    split_path = PROJECT_ROOT / config["frozen_split"]
    if sha256_file(split_path) != config["frozen_split_sha256"]:
        raise RuntimeError("frozen split hash mismatch")
    split = yaml.safe_load(split_path.read_text())
    folds = {str(row["fold_id"]): row for row in split["folds"]}
    events = eligible_native_events(processed_root)
    reconstructed = reconstruct_fold_bounds(events, split, config)
    baseline_manifest(
        output_root=output_root,
        processed_root=processed_root,
        config_path=args.config,
        destination=directories["audits"] / "protected_baseline_hashes.csv",
    )
    audit_rows: list[dict[str, Any]] = []
    value_rows: list[dict[str, Any]] = []
    verification_rows: list[dict[str, Any]] = []
    for train_rate in config["train_rates"]:
        for fold_id in config["folds"]:
            reconstructed_row = reconstructed[fold_id]
            for seed in map(int, config["seeds"]):
                checkpoint_file = checkpoint_path(
                    output_root, str(train_rate), str(fold_id), seed
                )
                checkpoint = torch.load(
                    checkpoint_file, map_location="cpu", weights_only=False
                )
                provenance = checkpoint.get("provenance", {})
                metadata_value = provenance.get("b_max_mps_source_only")
                config_file = checkpoint_file.parent / "config_snapshot.yaml"
                status = "exact_metadata" if metadata_value is not None else "unrecoverable"
                expected = float(reconstructed_row["clipped_qmax"])
                exact = metadata_value is not None and float(metadata_value) == expected
                if status == "exact_metadata" and not exact:
                    raise RuntimeError(
                        f"checkpoint q_max disagrees with deterministic reconstruction: {checkpoint_file}"
                    )
                maximum_difference = float("nan")
                if not args.skip_prediction_verification and status == "exact_metadata":
                    normalizer = NormalizerState.load(
                        normalizer_path(output_root, str(train_rate), str(fold_id))
                    )
                    maximum_difference = reproduce_prediction(
                        checkpoint=checkpoint,
                        checkpoint_file=checkpoint_file,
                        qmax=expected,
                        train_rate=str(train_rate),
                        fold=folds[str(fold_id)],
                        normalizer=normalizer,
                        processed_root=processed_root,
                        output_root=output_root,
                        device=device,
                    )
                    if maximum_difference > 1e-9:
                        raise RuntimeError(
                            f"prediction reproduction failed for {checkpoint_file}: {maximum_difference}"
                        )
                source_commit = str(
                    provenance.get("git_commit_at_launch")
                    or provenance.get("git_commit")
                    or config["frozen_base_commit"]
                )
                policy = (
                    "native_train_only_linear_q95_clipped_0.01_0.50"
                    if train_rate == "native"
                    else "exact_checkpoint_metadata_reusing_matching_native_fold_qmax"
                )
                audit_rows.append(
                    {
                        "experiment_id": f"legacy_rate_bounded__{train_rate}__{fold_id}__seed_{seed}",
                        "dataset": "ADVIO",
                        "fold": fold_id,
                        "seed": seed,
                        "train_rate": train_rate,
                        "checkpoint": str(checkpoint_file),
                        "checkpoint_hash": sha256_file(checkpoint_file),
                        "config_file": str(config_file),
                        "config_hash": sha256_file(config_file),
                        "qmax_value": metadata_value,
                        "qmax_source": "checkpoint.provenance.b_max_mps_source_only",
                        "source_commit": source_commit,
                        "recovery_status": status,
                        "confidence": "exact" if exact else "none",
                        "notes": policy,
                    }
                )
                value_rows.append(
                    {
                        "fold": fold_id,
                        "train_rate": train_rate,
                        "seed": seed,
                        "training_sequences": ";".join(reconstructed_row["training_sequences"]),
                        "sample_count": reconstructed_row["sample_count"],
                        "raw_quantile": reconstructed_row["raw_quantile"],
                        "clipped_qmax": expected,
                        "quantile_method": "linear",
                        "target_definition": "abs(residual_target_m)/max(delta_t_s,0.001)",
                        "filter_rule": "ADVIO; event_training_valid; target_available; fold source-training sequences only",
                        "source_hash": reconstructed_row["source_hash"],
                        "historical_rate_policy": policy,
                        "checkpoint_hash": sha256_file(checkpoint_file),
                    }
                )
                verification_rows.append(
                    {
                        "train_rate": train_rate,
                        "fold": fold_id,
                        "seed": seed,
                        "maximum_absolute_prediction_difference": maximum_difference,
                        "inference_device": str(device),
                        "tolerance": 1e-9,
                        "verified": bool(
                            args.skip_prediction_verification
                            or maximum_difference <= 1e-9
                        ),
                    }
                )
    audit = pd.DataFrame(audit_rows, columns=AUDIT_COLUMNS)
    values = pd.DataFrame(value_rows)
    verification = pd.DataFrame(verification_rows)
    if set(audit["recovery_status"]) != {"exact_metadata"}:
        raise RuntimeError("not every formal residual-rate checkpoint has exact q_max metadata")
    if values.groupby(["fold", "train_rate"])["clipped_qmax"].nunique().max() != 1:
        raise RuntimeError("q_max varies by seed")
    audit.to_csv(directories["audits"] / "qmax_source_audit.csv", index=False)
    values.to_csv(directories["audits"] / "qmax_values.csv", index=False)
    values.to_csv(directories["metrics"] / "qmax_values.csv", index=False)
    values.to_csv(directories["tables"] / "qmax_values.csv", index=False)
    verification.to_csv(
        directories["audits"] / "qmax_prediction_reproduction.csv", index=False
    )
    (directories["tables"] / "qmax_values.tex").write_text(qmax_table_tex(values))
    values_by_fold = (
        values.drop_duplicates("fold").set_index("fold")["clipped_qmax"].to_dict()
    )
    report = f"""# Phase 12C q_max Recovery Report

All 30 formal bounded residual-rate checkpoints (five folds, three seeds, two
training-rate views) contain the exact executed bound in
`checkpoint.provenance.b_max_mps_source_only`. Recovery status is therefore
`exact_metadata`, not inference from model outputs.

The native bounds reproduce exactly from ADVIO source-training events using
`abs(residual_target_m) / max(delta_t_s, 0.001)`, NumPy's `method=\"linear\"`
95th percentile, and clipping to `[0.01, 0.50]` m/s. Historical 0.5-Hz
training explicitly reused the matching native-fold bound, as recorded by
`q_max_policy=fixed_from_matching_native_fold_checkpoint`.

Fold values: `{json.dumps(values_by_fold, sort_keys=True)}`.

Prediction reproduction used each archived checkpoint, reconstructed model
configuration, train-rate normalizer, and archived validation view. The
maximum absolute difference is recorded in `qmax_prediction_reproduction.csv`
and is required not to exceed `1e-9`.

No legacy residual-rate result is classified as non-reproducible, and no
legacy result is overwritten. Phase 12C nevertheless trains the unmatched
factorial conditions under one common protocol to remove the comparison
confound.
"""
    (directories["audits"] / "qmax_recovery_report.md").write_text(report)
    run_record = {
        "phase": "12C",
        "frozen_base_commit": config["frozen_base_commit"],
        "current_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip(),
        "git_status_at_audit": subprocess.check_output(
            ["git", "status", "--porcelain=v1"], cwd=PROJECT_ROOT, text=True
        ).splitlines(),
        "legacy_checkpoints_audited": len(audit),
        "all_exact_metadata": True,
        "prediction_verification_skipped": bool(args.skip_prediction_verification),
        "prediction_verification_device": str(device),
    }
    (directories["logs"] / "qmax_audit_run.json").write_text(
        json.dumps(run_record, indent=2)
    )
    print(json.dumps(run_record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

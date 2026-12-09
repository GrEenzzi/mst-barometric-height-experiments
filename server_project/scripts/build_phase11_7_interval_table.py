#!/usr/bin/env python3
"""Build the unified independent interval table for Phase 11.7."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

REQUIRED_COLUMNS = [
    "dataset",
    "sequence_id",
    "collection_run_id",
    "device_id",
    "scenario_id",
    "interval_id",
    "overlap_group",
    "source_fold",
    "source_seed",
    "model",
    "train_rate",
    "test_rate",
    "sampling_strategy",
    "start_time_s",
    "end_time_s",
    "duration_s",
    "event_count",
    "event_rate_hz",
    "delta_height_gt_m",
    "physical_prediction_m",
    "learned_correction_sum_m",
    "prediction_m",
    "signed_error_m",
    "absolute_error_m",
    "correction_per_event_m",
    "correction_per_second_mps",
    "mean_predicted_rate_mps",
    "anomaly_flag",
    "pressure_coverage",
    "is_primary_nonoverlap_interval",
]


def _paths() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _ensemble_hash(values: pd.Series) -> str:
    payload = "|".join(sorted(map(str, values.dropna().unique())))
    return hashlib.sha256(payload.encode()).hexdigest()


def _rate_name(value: object) -> str:
    if str(value) == "native":
        return "native"
    numeric = float(value)
    token = f"{numeric:g}".replace(".", "p")
    return f"causal_{token}hz"


def _advio(output_root: Path, training_manifest: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(output_root / "metrics/phase11_7_rate_transfer_all.csv")
    frame = frame.loc[
        frame["is_primary_nonoverlap_interval"].fillna(False)
        & frame["supported"].fillna(False)
    ].copy()
    frame["dataset"] = "ADVIO"
    frame["overlap_group"] = frame["interval_id"]
    frame["anomaly_flag"] = frame["anomaly_flag"].fillna(False)
    frame["is_primary_nonoverlap_interval"] = True
    provenance = training_manifest[
        [
            "model",
            "fold",
            "seed",
            "train_rate",
            "checkpoint_sha256",
            "normalizer_state_hash",
            "config_sha256",
            "split_sha256",
        ]
    ].rename(columns={"fold": "source_fold", "seed": "source_seed"})
    learned = frame.loc[~frame["model"].eq("fixed_physics")].merge(
        provenance,
        on=["model", "source_fold", "source_seed", "train_rate"],
        how="left",
        validate="many_to_one",
    )
    fixed = frame.loc[frame["model"].eq("fixed_physics")].copy()
    fixed["checkpoint_sha256"] = "not_applicable"
    fixed["normalizer_state_hash"] = "not_applicable"
    fixed["config_sha256"] = "not_applicable"
    fixed["split_sha256"] = training_manifest["split_sha256"].iloc[0]
    frame = pd.concat([learned, fixed], ignore_index=True, sort=False)
    frame["dataset_manifest_hash"] = training_manifest["data_manifest_hash"].iloc[0]
    return frame


def _perfloc(output_root: Path, training_manifest: pd.DataFrame) -> pd.DataFrame:
    source = pd.read_parquet(
        output_root / "predictions/phase11/phase11_sampling_rate_evaluated.parquet"
    )
    source = source.loc[
        source["interval_type"].eq("non_overlapping_eval_interval")
        & source["source_fold_ensemble"].fillna(False)
        & ~source["three_seed_ensemble"].fillna(False)
        & source["model"].isin(
            ["barometer_mlp_direct", "bounded_residual_rate", "fixed_physics"]
        )
    ].copy()
    if source["interval_type"].str.contains("all", case=False).any():
        raise RuntimeError("all-pairs intervals entered the primary theory table")
    source = source.rename(
        columns={
            "delta_t_s": "duration_s",
            "physical_height_m": "physical_prediction_m",
            "correction_sum_m": "learned_correction_sum_m",
            "predicted_delta_height_m": "prediction_m",
            "delta_height_m": "delta_height_gt_m",
        }
    )
    # Phase 11 records both the source flag and the interval-level aggregate.
    # Keep one explicit interval flag without creating duplicate column names.
    source["anomaly_flag"] = source["contains_pressure_anomaly"].fillna(
        source["anomaly_flag"]
    )
    source["dataset"] = "PerfLoc"
    source["overlap_group"] = source["interval_id"]
    source["source_seed"] = source["seed"].astype(int)
    source["train_rate"] = "native"
    source["test_rate"] = source["target_rate_hz"].map(_rate_name)
    source["signed_error_m"] = source["prediction_m"] - source["delta_height_gt_m"]
    source["absolute_error_m"] = source["signed_error_m"].abs()
    source["pressure_coverage"] = source["has_complete_pressure_coverage"].astype(float)
    source["is_primary_nonoverlap_interval"] = True
    source["mean_predicted_rate_mps"] = np.where(
        source["model"].eq("bounded_residual_rate"),
        source["learned_correction_sum_m"] / source["duration_s"].clip(lower=1e-12),
        np.nan,
    )
    native = training_manifest.loc[
        training_manifest["train_rate"].eq("native")
        & training_manifest["model"].isin(
            ["barometer_mlp_direct", "bounded_residual_rate"]
        )
    ]
    hashes = (
        native.groupby(["model", "seed"], as_index=False)
        .agg(
            checkpoint_sha256=("checkpoint_sha256", _ensemble_hash),
            normalizer_state_hash=("normalizer_state_hash", _ensemble_hash),
            config_sha256=("config_sha256", "first"),
            split_sha256=("split_sha256", "first"),
        )
        .rename(columns={"seed": "source_seed"})
    )
    learned = source.loc[~source["model"].eq("fixed_physics")].merge(
        hashes, on=["model", "source_seed"], how="left", validate="many_to_one"
    )
    fixed = source.loc[source["model"].eq("fixed_physics")].copy()
    fixed["checkpoint_sha256"] = "not_applicable"
    fixed["normalizer_state_hash"] = "not_applicable"
    fixed["config_sha256"] = "not_applicable"
    fixed["split_sha256"] = native["split_sha256"].iloc[0]
    source = pd.concat([learned, fixed], ignore_index=True, sort=False)
    source["dataset_manifest_hash"] = training_manifest["data_manifest_hash"].iloc[0]
    return source


def main() -> int:
    paths = _paths()
    output_root = Path(paths["output_root"])
    manifest = pd.read_csv(
        output_root / "manifests/phase11_7_experiment_manifest.csv"
    )
    if manifest.loc[manifest["new_training_job"], "status"].ne("completed").any():
        raise RuntimeError("0.5 Hz training grid is incomplete")
    sources = {
        "ADVIO": _advio(output_root, manifest),
        "PerfLoc": _perfloc(output_root, manifest),
    }
    for name, source in sources.items():
        if not source.columns.is_unique:
            duplicates = source.columns[source.columns.duplicated()].tolist()
            raise RuntimeError(f"{name} interval source has duplicate columns: {duplicates}")
    table = pd.concat(list(sources.values()), ignore_index=True, sort=False)
    table["correction_per_event_m"] = table["learned_correction_sum_m"] / table[
        "event_count"
    ].clip(lower=1)
    table["correction_per_second_mps"] = table[
        "learned_correction_sum_m"
    ] / table["duration_s"].clip(lower=1e-12)
    for column in REQUIRED_COLUMNS:
        if column not in table:
            raise RuntimeError(f"interval table missing required column: {column}")
    key = [
        "dataset",
        "interval_id",
        "source_seed",
        "model",
        "train_rate",
        "test_rate",
        "sampling_strategy",
    ]
    if table.duplicated(key).any():
        duplicates = int(table.duplicated(key).sum())
        raise RuntimeError(f"interval table has {duplicates} pseudo-replicated rows")
    if not table["is_primary_nonoverlap_interval"].all():
        raise RuntimeError("overlapping intervals entered the theory table")
    ordered = REQUIRED_COLUMNS + [
        column for column in table.columns if column not in REQUIRED_COLUMNS
    ]
    destination = output_root / "metrics/phase11_7_interval_theory_table.csv"
    table[ordered].sort_values(key).to_csv(destination, index=False)
    audit = {
        "rows": len(table),
        "advio_rows": int(table["dataset"].eq("ADVIO").sum()),
        "perfloc_rows": int(table["dataset"].eq("PerfLoc").sum()),
        "independent_advio_sequences": int(
            table.loc[table["dataset"].eq("ADVIO"), "sequence_id"].nunique()
        ),
        "independent_perfloc_runs": int(
            table.loc[table["dataset"].eq("PerfLoc"), "collection_run_id"].nunique()
        ),
        "all_pairs_rows": 0,
        "duplicate_primary_keys": 0,
        "event_level_rows_used_as_independent_units": False,
    }
    (output_root / "audits/phase11_7_interval_table.json").write_text(
        json.dumps(audit, indent=2)
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

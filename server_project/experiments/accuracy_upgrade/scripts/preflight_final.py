#!/usr/bin/env python3
"""Validation-only preflight before the one-shot final-locked evaluator."""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_ROOT))

from common import (
    EXPERIMENT_ROOT,
    load_config,
    load_folds,
    machine_paths,
    require_final_lock,
    sha256_file,
    write_json,
)
from fusion_protocol import evaluate_static_fusion
from run_safe_fusion import ensemble_detail
from physics_anchor import PhysicsAnchorConfig, apply_cumulative_anchor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


ANCHOR_METHODS = {
    "bounded_cumulative_anchor",
    "leaky_cumulative_anchor",
    "full_physics_anchor",
}


def anchor_config_from_calibration(calibration: dict) -> PhysicsAnchorConfig:
    payload = calibration.get("physics_anchor")
    if payload is None:
        raise RuntimeError("locked physics-anchor calibration is missing")
    config = PhysicsAnchorConfig(
        beta=float(payload["beta"]),
        tau_seconds=float(payload["tau_seconds"]),
        max_deviation_m=float(payload["max_deviation_m"]),
        bound_mode=str(payload["bound_mode"]),
    )
    config.validate()
    return config


def main() -> int:
    args = parse_args()
    config_path, lock_hash = require_final_lock(require_absent_results=True)
    frozen = yaml.safe_load(config_path.read_text())
    if sha256_file(EXPERIMENT_ROOT / "configs/base.yaml") != str(
        frozen["base_config_sha256"]
    ):
        raise RuntimeError("base configuration changed after final lock")
    config = load_config()
    folds = load_folds(config)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight requested but unavailable")
    for name, expected in frozen["script_sha256"].items():
        observed = sha256_file(SCRIPT_ROOT / name)
        if observed != expected:
            raise RuntimeError(f"locked script changed: {name}")
    if len(frozen["seeds"]) != 3 or len(frozen["fold_calibration"]) != 5:
        raise RuntimeError("frozen fold/seed coverage is incomplete")
    checkpoint_rows = []
    fusion_rows = []
    for fold_index, fold in enumerate(folds):
        fold_id = str(fold["fold_id"])
        calibration = frozen["fold_calibration"][fold_id]
        covariance = dict(calibration["fusion_covariance"])
        if set(covariance["calibration_sequences"]) != set(fold["validation_groups"]):
            raise RuntimeError(f"fusion calibration groups changed: {fold_id}")
        if set(covariance["calibration_sequences"]) & set(fold["test_groups"]):
            raise RuntimeError(f"fusion covariance leaked outer test: {fold_id}")
        for seed in map(int, frozen["seeds"]):
            root = EXPERIMENT_ROOT / (
                f"checkpoints/{frozen['checkpoint_stage']}/{frozen['model']}/{fold_id}"
                f"/seed_{seed}/{frozen['loss_set']}"
            )
            path = root / "best_checkpoint.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            expected = str(frozen["checkpoint_sha256"][fold_id][str(seed)])
            if sha256_file(path) != expected:
                raise RuntimeError(f"locked checkpoint hash mismatch: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            provenance = payload["provenance"]
            if provenance["outer_test_sequences_loaded"] or provenance["perfloc_loaded"]:
                raise RuntimeError(f"contaminated checkpoint: {path}")
            checkpoint_rows.append(
                {
                    "fold": fold_id,
                    "seed": seed,
                    "checkpoint": str(path),
                    "sha256": sha256_file(path),
                }
            )
        if frozen["method"] == "safe_gate":
            gate = EXPERIMENT_ROOT / (
                f"checkpoints/safe_gate/{frozen['model']}/{fold_id}/gate.pkl"
            )
            gate_config = gate.with_name("gate_config.json")
            if not gate.is_file() or not gate_config.is_file():
                raise FileNotFoundError(f"missing locked SafeGate for {fold_id}")
            if sha256_file(gate) != str(calibration["gate_sha256"]):
                raise RuntimeError(f"locked SafeGate hash mismatch: {fold_id}")
            if sha256_file(gate_config) != str(
                calibration["gate_config_sha256"]
            ):
                raise RuntimeError(f"locked SafeGate config hash mismatch: {fold_id}")
            gate_payload = json.loads(gate_config.read_text())
            covered = []
            for split in gate_payload["crossfit_plan"]:
                training = set(map(str, split["base_training_sequences"]))
                prediction = set(map(str, split["oof_prediction_sequences"]))
                if training & prediction:
                    raise RuntimeError(f"SafeGate cross-fit overlap: {fold_id}")
                if training | prediction != set(map(str, fold["train_groups"])):
                    raise RuntimeError(f"SafeGate cross-fit partition mismatch: {fold_id}")
                covered.extend(prediction)
            if sorted(covered) != sorted(map(str, fold["train_groups"])):
                raise RuntimeError(f"SafeGate OOF coverage mismatch: {fold_id}")
            with gate.open("rb") as stream:
                pickle.load(stream)

        # Exercise event alignment, covariance safety, and the robust solver on
        # inner validation only.  Outer features and labels remain untouched.
        h1 = ensemble_detail(
            str(frozen["model"]),
            fold_index,
            list(map(int, frozen["seeds"])),
            str(frozen["loss_set"]),
            "h1_predictions.parquet",
        )
        if str(frozen["method"]) in ANCHOR_METHODS:
            h1, _ = apply_cumulative_anchor(
                h1,
                anchor_config_from_calibration(calibration),
                reset_on_index_gap=bool(
                    calibration["physics_anchor"].get("reset_on_index_gap", True)
                ),
            )
        covariance["allow_same_role_evaluation"] = True
        result = evaluate_static_fusion(
            h1,
            evaluation_sequences=list(fold["validation_groups"]),
            processed_root=Path(machine_paths()["processed_root"]),
            config=config,
            covariance=covariance,
        )
        result["fold"] = fold_id
        fusion_rows.append(result)

    test = subprocess.run(
        [
            str(EXPERIMENT_ROOT.parents[1] / ".venv/bin/python"),
            "-m",
            "pytest",
            "-q",
            str(EXPERIMENT_ROOT / "tests"),
        ],
        cwd=EXPERIMENT_ROOT.parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    if test.returncode:
        raise RuntimeError(f"locked preflight tests failed:\n{test.stdout}\n{test.stderr}")
    fusion = pd.concat(fusion_rows, ignore_index=True)
    if fusion["sequence_id"].nunique() != 22:
        # The union of validation groups includes ADVIO-23, excluded from
        # tracking-valid fusion, leaving the 22 main sequences exactly once.
        raise RuntimeError("validation-only fusion preflight coverage is not 22 sequences")
    write_json(
        EXPERIMENT_ROOT / "results/dev/final_preflight.json",
        {
            "complete": True,
            "config_sha256": lock_hash,
            "checkpoint_count": len(checkpoint_rows),
            "checkpoint_rows": checkpoint_rows,
            "validation_fusion_sequence_count": int(fusion["sequence_id"].nunique()),
            "validation_fusion_row_count": int(len(fusion)),
            "pytest_stdout": test.stdout.strip(),
            "outer_test_loaded": False,
            "perfloc_loaded": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

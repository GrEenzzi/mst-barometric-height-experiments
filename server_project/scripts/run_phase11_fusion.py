#!/usr/bin/env python3
"""Run the fixed Phase 10A solver for every Phase 11 learned source seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_advio_height_fusion as phase10a

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/phase11_final_validation.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _paths() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _methods() -> list[dict[str, Any]]:
    return [
        {"name": "vio_only", "mean": "none", "covariance": "none", "robust": True, "main": True},
        {"name": "physics_static", "mean": "fixed_physics", "covariance": "validation_static", "robust": True, "main": True},
        {"name": "mlp_static", "mean": "barometer_mlp", "covariance": "validation_static", "robust": True, "main": True},
        {"name": "full_static", "mean": "full_tcn_gru", "covariance": "validation_static", "robust": True, "main": False},
        {"name": "full_dynamic_calibrated", "mean": "full_tcn_gru", "covariance": "dynamic_validation_calibrated", "robust": True, "main": False},
        {"name": "full_dynamic_shuffled", "mean": "full_tcn_gru", "covariance": "dynamic_validation_calibrated_shuffled", "robust": True, "main": False},
        {"name": "full_dynamic_constant", "mean": "full_tcn_gru", "covariance": "validation_dynamic_constant_mean", "robust": True, "main": False},
        {"name": "bounded_rate_static", "mean": "bounded_residual_rate", "covariance": "validation_static", "robust": True, "main": True},
    ]


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    phase10 = yaml.safe_load(
        (PROJECT_ROOT / config["source_configs"]["phase10a"]).read_text()
    )
    output_root = Path(_paths()["output_root"])
    metric_root = output_root / "metrics"
    metric_root.mkdir(parents=True, exist_ok=True)
    rows = []
    manifests = []
    for seed in map(int, config["seeds"]):
        resolved = dict(phase10)
        resolved["source_seed"] = seed
        resolved["seed"] = seed
        resolved["seed_count"] = 1
        resolved["methods"] = _methods()
        resolved["full_variance_type"] = "heteroscedastic"
        resolved["phase7_prediction_template"] = (
            "outputs/predictions/phase7/screening__{backbone}__{variance}"
            f"__frozen_mean__{{fold}}__seed_{seed}__{{role}}_events.csv"
        )
        resolved["phase8_5_checkpoint_template"] = (
            "outputs/checkpoints/phase8_5/bounded_residual_rate/{fold}"
            f"/seed_{seed}"
        )
        resolved["artifact_namespace"] = f"phase11/fusion/seed_{seed}"
        resolved["metric_prefix"] = f"phase11_fusion_seed_{seed}"
        resolved["write_figures"] = False
        resolved["write_phase10a_report"] = False
        phase10a.run(resolved, args.device)
        path = metric_root / f"phase11_fusion_seed_{seed}_sequence_metrics.csv"
        frame = pd.read_csv(path)
        frame["seed"] = seed
        frame["seed_count"] = 1
        rows.append(frame)
        log = output_root / f"logs/phase11/fusion/seed_{seed}/run_manifest.json"
        manifests.append(
            {
                "seed": seed,
                "sequence_metrics": str(path),
                "sequence_metrics_sha256": _sha256(path),
                "phase10a_solver_config_sha256": hashlib.sha256(
                    yaml.safe_dump(resolved, sort_keys=True).encode()
                ).hexdigest(),
                "test_reference_covariance_fit": False,
                "advio23_main_eligible": False,
            }
        )
    combined = pd.concat(rows, ignore_index=True, sort=False)
    main = combined.loc[combined["main_eligible"].fillna(False)].copy()
    if main["sequence_id"].eq("advio-23").any():
        raise RuntimeError("advio-23 entered Phase 11 main fusion statistics")
    combined.to_csv(metric_root / "phase11_fusion_multiseed.csv", index=False)
    manifest_root = output_root / "manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    (manifest_root / "phase11_fusion_manifest.json").write_text(
        json.dumps(manifests, indent=2)
    )
    print(
        json.dumps(
            {
                "rows": len(combined),
                "main_sequences": int(main["sequence_id"].nunique()),
                "seeds": sorted(map(int, combined["seed"].unique())),
                "methods": sorted(combined["method"].dropna().unique()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Freeze the ADVIO-developed baseline before any PerfLoc inference."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from common import (
    DISPLAY_NAME,
    EXPERIMENT_ROOT,
    IMU_CHANNELS,
    INTERNAL_NAME,
    SEEDS,
    checkpoint_path,
    load_folds,
    normalization_path,
    sha256_file,
)
from model_tian2026_cnn_bilstm import parameter_count


def main() -> int:
    protocol_path = EXPERIMENT_ROOT / "baseline_protocol.yaml"
    manifest_path = EXPERIMENT_ROOT / "baseline_freeze_manifest.sha256"
    development_config = EXPERIMENT_ROOT / "experiment_config.yaml"
    if protocol_path.exists() or manifest_path.exists():
        raise FileExistsError("baseline already frozen; refusing to rewrite it")
    checkpoints = []
    for fold in range(5):
        for seed in SEEDS:
            path = checkpoint_path(fold, seed)
            if not path.is_file():
                raise FileNotFoundError(path)
            checkpoints.append(str(path.relative_to(EXPERIMENT_ROOT)))
    normalizers = []
    for fold in range(5):
        path = normalization_path(fold)
        if not path.is_file():
            raise FileNotFoundError(path)
        normalizers.append(str(path.relative_to(EXPERIMENT_ROOT)))
    source_files = sorted(
        str(path.relative_to(EXPERIMENT_ROOT))
        for path in (EXPERIMENT_ROOT / "src").glob("*.py")
    )
    payload = {
        "schema_version": 1,
        "display_name": DISPLAY_NAME,
        "internal_name": INTERNAL_NAME,
        "adaptation_statement": (
            "Task-adapted recent coarse-fine baseline, not an exact reproduction "
            "of the complete Tian et al. 3D-IMB-APDR system."
        ),
        "architecture": {
            "input_shape": [120, 6],
            "parallel_conv1d": [
                {"out_channels": 32, "kernel_size": 3, "padding": "same"},
                {"out_channels": 32, "kernel_size": 5, "padding": "same"},
                {"out_channels": 32, "kernel_size": 7, "padding": "same"},
            ],
            "each_branch": ["BatchNorm1d", "ReLU", "MaxPool1d(2,2)"],
            "concatenated_channels": 96,
            "conv_dropout": 0.20,
            "bilstm": {"input_size": 96, "hidden_size": 64, "bidirectional": True},
            "head": ["Linear(128,256)", "ReLU", "Dropout(0.30)", "Linear(256,64)", "ReLU", "Dropout(0.30)", "Linear(64,1)"],
            "residual_output": "unconstrained metres",
            "parameter_count": parameter_count(),
        },
        "input_channels": list(IMU_CHANNELS),
        "forbidden_inputs_confirmed_absent": [
            "magnetometer",
            "temperature",
            "humidity",
            "GPS",
            "dataset_id",
            "device_id",
            "scenario_id",
            "reference_height_as_input",
            "sampling_policy_descriptor",
        ],
        "interval_resampling": {
            "length": 120,
            "grid": "uniform normalized time from t_a to t_b",
            "source_support": "strictly (t_a,t_b], matching upstream causal IMU segment",
            "gyro_alignment": "linear interpolation to accelerometer time base using in-interval samples only",
            "endpoint_policy": "nearest in-interval value hold by numpy.interp; never reads outside interval",
        },
        "normalization": "per-fold six-channel mean/std from inner training intervals only",
        "target": "delta_h_reference",
        "residual_target": "delta_h_reference - delta_h_hyp",
        "final_output_equation": "delta_h_hat = delta_h_hyp + r_theta(IMU_interval)",
        "fixed_hypsometric": {"temperature_k": 288.15, "gas_constant": 287.05, "gravity": 9.80665},
        "loss": {"name": "SmoothL1Loss", "beta_m": 0.10, "applied_to": "final_relative_height"},
        "optimizer": {"name": "AdamW", "initial_lr": 1.0e-4, "weight_decay": 1.0e-4},
        "batch_size": 32,
        "maximum_epochs": 200,
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "min", "factor": 0.5, "patience": 8, "min_lr": 1.0e-6},
        "early_stopping_patience": 20,
        "gradient_clip_max_norm": 5.0,
        "checkpoint_selection": "lowest inner-validation complete-sequence macro native 16-s RMSE",
        "seeds": list(SEEDS),
        "folds": load_folds(),
        "checkpoint_paths": checkpoints,
        "checkpoint_sha256": {
            item: sha256_file(EXPERIMENT_ROOT / item) for item in checkpoints
        },
        "normalization_paths": normalizers,
        "normalization_sha256": {
            item: sha256_file(EXPERIMENT_ROOT / item) for item in normalizers
        },
        "source_paths": source_files,
        "source_sha256": {
            item: sha256_file(EXPERIMENT_ROOT / item) for item in source_files
        },
        "development_config_sha256": sha256_file(development_config),
        "external_ensemble": "equal arithmetic mean of all 5 source folds x 3 seeds (15 predictions)",
        "development_dataset": "ADVIO only",
        "perfLoc_used_before_freeze": False,
    }
    protocol_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
    artifacts = [protocol_path, development_config]
    artifacts.extend(EXPERIMENT_ROOT / item for item in checkpoints)
    artifacts.extend(EXPERIMENT_ROOT / item for item in normalizers)
    artifacts.extend(EXPERIMENT_ROOT / item for item in source_files)
    lines = [
        f"{sha256_file(path)}  {path.relative_to(EXPERIMENT_ROOT)}"
        for path in artifacts
    ]
    manifest_path.write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "frozen": True,
                "manifest_entries": len(lines),
                "manifest_sha256": sha256_file(manifest_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

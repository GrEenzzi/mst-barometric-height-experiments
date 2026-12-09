"""Smoke tests for the Phase 0 package skeleton."""

from __future__ import annotations

import importlib

import barofusion


MODULES = [
    "barofusion.datasets.advio",
    "barofusion.datasets.canonical",
    "barofusion.datasets.perfloc",
    "barofusion.datasets.sequence_dataset",
    "barofusion.evaluation.height_metrics",
    "barofusion.evaluation.robustness",
    "barofusion.evaluation.statistics",
    "barofusion.evaluation.trajectory_metrics",
    "barofusion.evaluation.uncertainty_metrics",
    "barofusion.fusion.alignment",
    "barofusion.fusion.height_ekf",
    "barofusion.fusion.height_graph",
    "barofusion.losses.dense_interval_nll",
    "barofusion.losses.multihorizon",
    "barofusion.losses.regularization",
    "barofusion.losses.sparse_anchor_nll",
    "barofusion.models.adapters",
    "barofusion.models.async_residual_model",
    "barofusion.models.baro_encoder",
    "barofusion.models.imu_encoder",
    "barofusion.models.uncertainty",
    "barofusion.physics.barometric_height",
    "barofusion.physics.filters",
    "barofusion.preprocessing.anchors",
    "barofusion.preprocessing.baro_events",
    "barofusion.preprocessing.imu_intervals",
    "barofusion.preprocessing.normalization",
    "barofusion.preprocessing.timestamps",
    "barofusion.preprocessing.units",
]


def test_package_version() -> None:
    assert barofusion.__version__ == "0.1.0"


def test_all_skeleton_modules_import() -> None:
    for module_name in MODULES:
        assert importlib.import_module(module_name) is not None

from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_native_checkpoints_are_declared_reuse_only() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/experiments/phase11_7_rate_transfer.yaml").read_text()
    )
    assert config["native_reuse"]["retraining_allowed"] is False
    assert len(config["native_reuse"]["canonical_signature_sha256"]) == 64

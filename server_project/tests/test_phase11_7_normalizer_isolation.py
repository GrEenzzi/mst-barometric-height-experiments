from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_cross_rate_normalizer_is_never_refit_on_test_rate() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/experiments/phase11_7_rate_transfer.yaml").read_text()
    )
    assert config["normalizer_policy"] == "train_fold_and_train_rate_only"
    assert config["cross_rate_refit_normalizer"] is False
    script = (ROOT / "scripts/run_phase11_7_cross_rate_inference.py").read_text()
    assert "fit_normalizer" not in script

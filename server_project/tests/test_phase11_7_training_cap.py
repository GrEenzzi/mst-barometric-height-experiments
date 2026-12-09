from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_preregistered_training_grid_is_exactly_thirty_jobs() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/experiments/phase11_7_rate_transfer.yaml").read_text()
    )
    count = len(config["models"]) * len(config["folds"]) * len(config["seeds"])
    assert count == config["budget"]["maximum_new_fold_seed_jobs"] == 30
    assert config["seeds"] == [260730, 20260731, 314159]

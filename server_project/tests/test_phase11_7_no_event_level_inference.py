from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_primary_inference_units_are_sequences_and_runs_not_events() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/analysis/phase11_7_accumulation.yaml").read_text()
    )
    assert config["advio_independent_group"] == "sequence_id"
    assert config["perfloc_independent_group"] == "collection_run_id"
    assert config["all_pairs_primary_allowed"] is False
    assert config["regression"]["event_level_ordinary_least_squares_primary"] is False

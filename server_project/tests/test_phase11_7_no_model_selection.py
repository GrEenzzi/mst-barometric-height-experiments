from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_test_results_cannot_select_models_or_trigger_next_phase() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/experiments/phase11_7_rate_transfer.yaml").read_text()
    )
    assert config["training"]["test_used_for_selection"] is False
    assert "phase12" in config["forbidden"]
    assert "paper_main_tex_edit" in config["forbidden"]
    script = (ROOT / "scripts/run_phase11_7_rate_training.py").read_text()
    assert '"test_groups_not_loaded": True' in script

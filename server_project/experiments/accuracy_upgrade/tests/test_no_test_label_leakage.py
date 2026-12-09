import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import load_config, load_folds


def test_no_test_label_leakage():
    for fold in load_folds(load_config()):
        train = set(fold["train_groups"])
        validation = set(fold["validation_groups"])
        test = set(fold["test_groups"])
        assert not train & validation
        assert not train & test
        assert not validation & test
    source = (ROOT / "scripts/train_window.py").read_text()
    assert "test_features.parquet" not in source
    assert "test_labels.parquet" not in source
    assert "perfloc_anchor_intervals" not in source.lower()


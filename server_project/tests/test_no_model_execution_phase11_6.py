from pathlib import Path

import pytest

from barofusion.datasets.audit.eligibility import assert_audit_only_sources


def test_checkpoint_loading_is_forbidden(tmp_path):
    source = tmp_path / "bad.py"
    source.write_text("import torch\ntorch.load('checkpoint')\n")
    with pytest.raises(ValueError, match="Forbidden"):
        assert_audit_only_sources([source])


def test_phase116_audit_sources_contain_no_model_execution():
    root = Path(__file__).resolve().parents[1]
    sources = list((root / "src/barofusion/datasets/audit").glob("*.py"))
    sources += list((root / "scripts").glob("*candidate*.py"))
    assert_audit_only_sources(sources)

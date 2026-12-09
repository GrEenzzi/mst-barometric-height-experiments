import json

from phase12c_helpers import phase12c_root


def test_every_fusion_mean_uses_same_backend():
    path = phase12c_root() / "audits/residual_rate_fusion_backend_audit.json"
    if not path.exists():
        import pytest

        pytest.skip("fusion audit is unavailable")
    audit = json.loads(path.read_text())
    assert audit["same_backend_for_every_method"]
    assert audit["same_folds"]
    assert audit["same_22_main_sequences"]
    assert audit["validation_only_static_covariance"]
    assert not audit["test_tuning"]

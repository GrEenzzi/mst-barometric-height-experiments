from phase12c_helpers import manuscript_text, phase12c_root


def test_manuscript_attribution_has_audited_support():
    text = manuscript_text().lower()
    audit_path = phase12c_root() / "audits/CLAIM_ATTRIBUTION_AUDIT.md"
    if not audit_path.exists():
        import pytest

        pytest.skip("claim attribution audit is unavailable")
    audit = audit_path.read_text().lower()
    assert "time scaling" in audit
    assert "bounding" in audit
    assert "rate_bounded_static" in audit
    assert "factorial" in text
    assert "[final value]" not in text
    assert "[final ci]" not in text

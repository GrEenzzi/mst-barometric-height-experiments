from phase12c_helpers import require_csv


def test_qmax_filter_is_train_only():
    rows = require_csv("metrics/qmax_values.csv")
    assert rows.filter_rule.str.contains("source-training sequences only", regex=False).all()
    assert not rows.filter_rule.str.contains("validation", case=False).any()
    assert not rows.filter_rule.str.contains("test", case=False).any()

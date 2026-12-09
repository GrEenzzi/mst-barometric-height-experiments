from phase12c_helpers import require_csv


def test_qmax_is_shared_across_three_seeds():
    rows = require_csv("metrics/qmax_values.csv")
    grouped = rows.groupby(["fold", "train_rate"])
    assert grouped.seed.nunique().eq(3).all()
    assert grouped.clipped_qmax.nunique().eq(1).all()

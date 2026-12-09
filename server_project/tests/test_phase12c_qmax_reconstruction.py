import numpy as np

from phase12c_helpers import require_csv


def test_all_qmax_values_reconstruct_exactly():
    rows = require_csv("metrics/qmax_values.csv")
    assert len(rows) == 30
    assert np.max(np.abs(rows.raw_quantile - rows.clipped_qmax)) == 0.0
    assert set(rows.quantile_method) == {"linear"}
    assert rows.source_hash.str.len().eq(64).all()

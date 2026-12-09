from __future__ import annotations

import numpy as np

from barofusion.datasets.ipin2025 import timestamp_statistics


def test_raw_timestamp_audit_detects_duplicates_and_rollbacks():
    result = timestamp_statistics([0.0, 0.1, 0.1, 0.05, 1.0])
    assert result["duplicate_count"] == 1
    assert result["rollback_count"] == 1
    assert not result["monotonic_non_decreasing"]


def test_native_rate_uses_positive_raw_deltas_only():
    result = timestamp_statistics([0.0, 0.2, 0.4, 0.6])
    assert np.isclose(result["median_rate_hz"], 5.0)
    assert np.isclose(result["dt_median_s"], 0.2)


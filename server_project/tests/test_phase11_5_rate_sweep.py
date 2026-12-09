from __future__ import annotations

import pytest

from barofusion.datasets.ipin2025 import require_model_stage


def test_rate_sweep_cannot_start_after_not_eligible_verdict():
    with pytest.raises(RuntimeError, match="Stage B/model evaluation is forbidden"):
        require_model_stage("Not Eligible")


from __future__ import annotations

import pytest

from barofusion.datasets.ipin2025 import require_model_stage
from barofusion.evaluation.external_replication import (
    FrozenExternalProtocol,
    assert_frozen_threshold,
)


def _source_only() -> FrozenExternalProtocol:
    return FrozenExternalProtocol(
        normalizer_fit_dataset_ids=("advio",),
        checkpoint_selection_dataset_ids=("advio",),
        threshold_selection_dataset_ids=("advio",),
    )


def test_ipin_never_participates_in_normalizer_checkpoint_or_threshold_selection():
    _source_only().validate("ipin2025-track3")


def test_target_fit_is_rejected():
    protocol = FrozenExternalProtocol(
        normalizer_fit_dataset_ids=("advio", "ipin2025-track3"),
        checkpoint_selection_dataset_ids=("advio",),
        threshold_selection_dataset_ids=("advio",),
    )
    with pytest.raises(ValueError, match="Target dataset used"):
        protocol.validate("ipin2025-track3")


def test_negative_transfer_threshold_remains_ten_percent():
    assert_frozen_threshold({"negative_transfer_threshold_fraction": 0.10})
    with pytest.raises(ValueError, match="changed"):
        assert_frozen_threshold({"negative_transfer_threshold_fraction": 0.11})


def test_not_eligible_gate_prevents_rate_sweep_and_inference():
    with pytest.raises(RuntimeError, match="forbidden"):
        require_model_stage("Not Eligible")


from pathlib import Path

import pytest
import torch

from barofusion.models.factorial_residual import phase12c_model_from_checkpoint
from phase12c_helpers import require_csv


def test_qmax_is_explicit_checkpoint_metadata():
    audit = require_csv("audits/qmax_source_audit.csv")
    assert set(audit.recovery_status) == {"exact_metadata"}
    for row in audit.itertuples(index=False):
        checkpoint = torch.load(Path(row.checkpoint), map_location="cpu", weights_only=False)
        assert checkpoint["provenance"]["b_max_mps_source_only"] == row.qmax_value


def test_bounded_inference_rejects_missing_checkpoint_bound():
    checkpoint = {
        "provenance": {"condition": "rate_bounded"},
        "model_state": {},
    }
    with pytest.raises(ValueError, match="missing output_bound"):
        phase12c_model_from_checkpoint(
            checkpoint,
            normalizer=object(),
            model_settings={"event_feature_dim": 13},
        )

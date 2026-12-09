import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from safe_fusion import (
    GATE_FEATURES,
    apply_gate,
    fit_gate,
    sequence_crossfit_plan,
    verify_cross_fitted_predictions,
)


def test_cross_fitted_gate():
    sequences = [f"s{index}" for index in range(6)]
    plan = sequence_crossfit_plan(sequences, folds=3)
    assert sorted(item for split in plan for item in split["prediction"]) == sequences
    valid = pd.DataFrame(
        {"sequence_id": ["s0", "s1"], "base_training_sequences": ["s2;s3", "s2;s4"]}
    )
    verify_cross_fitted_predictions(valid)
    invalid = valid.copy()
    invalid.loc[0, "base_training_sequences"] = "s0;s2"
    with pytest.raises(ValueError):
        verify_cross_fitted_predictions(invalid)

    rows = 24
    training = pd.DataFrame(
        {
            "sequence_id": [f"s{index % 6}" for index in range(rows)],
            "base_training_sequences": [
                ";".join(f"s{item}" for item in range(6) if item != index % 6)
                for index in range(rows)
            ],
            "physics_prediction_m": np.linspace(-0.5, 0.5, rows),
            "learned_prediction_m": np.linspace(-0.45, 0.45, rows),
            "reference_m": np.linspace(-0.4, 0.4, rows),
        }
    )
    for feature_index, name in enumerate(GATE_FEATURES):
        training[name] = np.linspace(0.0, 1.0 + feature_index / 10.0, rows)
    fitted = fit_gate(training, penalty=0.001)
    gate = apply_gate(fitted, training)
    assert np.isfinite(gate).all()
    assert ((0.0 <= gate) & (gate <= 1.0)).all()

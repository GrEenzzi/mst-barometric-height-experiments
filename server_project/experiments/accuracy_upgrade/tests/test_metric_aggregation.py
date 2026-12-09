import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from metrics import seed_summary, unit_macro_metrics


def test_metric_aggregation():
    frame = pd.DataFrame(
        {
            "run": ["a", "a", "b"],
            "prediction_m": [0.0, 2.0, 10.0],
            "reference_m": [0.0, 0.0, 8.0],
        }
    )
    per_run, aggregate = unit_macro_metrics(frame, unit="run")
    assert len(per_run) == 2
    assert np.isclose(aggregate["pooled_mae_m"], 4.0 / 3.0)
    assert np.isclose(aggregate["macro_mae_m"], 1.5)
    summary = seed_summary([1.0, 2.0, 3.0])
    assert np.isclose(summary["population_sd_ddof0"], np.std([1, 2, 3], ddof=0))
    assert np.isclose(summary["sample_sd_ddof1"], np.std([1, 2, 3], ddof=1))


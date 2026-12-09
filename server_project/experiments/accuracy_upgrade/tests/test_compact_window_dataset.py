import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from window_data import (
    EVENT_FEATURE_NAMES,
    SCALAR_FEATURE_NAMES,
    WindowDataset,
    WindowNormalizer,
    collate_windows,
)


def _normalizer() -> WindowNormalizer:
    return WindowNormalizer(
        scalar_mean=(0.0,) * len(SCALAR_FEATURE_NAMES),
        scalar_std=(1.0,) * len(SCALAR_FEATURE_NAMES),
        event_mean=(0.0,) * len(EVENT_FEATURE_NAMES),
        event_std=(1.0,) * len(EVENT_FEATURE_NAMES),
        scalar_feature_names=SCALAR_FEATURE_NAMES,
        event_feature_names=EVENT_FEATURE_NAMES,
        train_groups=("advio-test",),
        fit_window_count=1,
        fit_event_count=2,
        state_hash="unit-test",
    )


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "supported": True,
                "window_kind": "duration",
                "train_stride_eligible": True,
                "window_id": "window-1",
                "sampling_view": "native",
                "sequence_id": "advio-test",
                "scalar_feature_values": np.arange(
                    len(SCALAR_FEATURE_NAMES), dtype=np.float32
                ).tolist(),
                "event_feature_values": np.arange(
                    2 * len(EVENT_FEATURE_NAMES), dtype=np.float32
                ).reshape(2, -1).tolist(),
                "delta_h_physics": 0.25,
                "delta_h_reference": 0.30,
                "residual_target": 0.05,
                "duration": 2.0,
                "requested_duration_s": 2.0,
                "event_horizon": -1,
                "window_start": 10.0,
                "window_end": 12.0,
                "start_source_event_index": 4,
                "end_source_event_index": 6,
            }
        ]
    )


def test_compact_rows_preserve_collated_batch(tmp_path):
    common = {
        "sensor_root": tmp_path,
        "normalizer": _normalizer(),
        "seed": 260730,
        "training": False,
        "view": "native",
    }
    legacy = WindowDataset(_frame(), **common, compact_rows=False)
    compact = WindowDataset(_frame(), **common, compact_rows=True)
    single_view = WindowDataset(
        _frame(), **common, compact_rows=True, paired_views=False
    )
    legacy_batch = collate_windows([legacy[0]])
    compact_batch = collate_windows([compact[0]])
    single_view_batch = collate_windows([single_view[0]])

    for view in ("view1", "view2"):
        assert legacy_batch[view].keys() == compact_batch[view].keys()
        for key, legacy_value in legacy_batch[view].items():
            compact_value = compact_batch[view][key]
            if torch.is_tensor(legacy_value):
                assert torch.equal(legacy_value, compact_value), key
            else:
                assert legacy_value == compact_value, key

    for key, view1_value in single_view_batch["view1"].items():
        view2_value = single_view_batch["view2"][key]
        if torch.is_tensor(view1_value):
            assert torch.equal(view1_value, view2_value), key
        else:
            assert view1_value == view2_value, key

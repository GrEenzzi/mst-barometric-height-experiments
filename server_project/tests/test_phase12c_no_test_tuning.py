from pathlib import Path

import torch

from phase12c_helpers import require_csv


def test_checkpoints_forbid_test_selection():
    manifest = require_csv("metrics/factorial_training_manifest.csv")
    assert not manifest.test_loaded_for_selection.astype(bool).any()
    for path in manifest.checkpoint_path:
        provenance = torch.load(Path(path), map_location="cpu", weights_only=False)["provenance"]
        assert provenance["test_groups_not_loaded"]
        assert not provenance["test_labels_used_for_selection"]

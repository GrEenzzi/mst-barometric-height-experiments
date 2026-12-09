from phase12c_helpers import require_csv


def test_architecture_hash_matches_within_every_block():
    manifest = require_csv("metrics/factorial_training_manifest.csv")
    assert len(manifest) == 120
    assert manifest.groupby(["fold", "seed", "train_rate"]).architecture_sha256.nunique().eq(1).all()
    assert manifest.groupby(["fold", "seed", "train_rate"]).condition.nunique().eq(4).all()

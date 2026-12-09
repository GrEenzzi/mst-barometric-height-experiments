from phase12c_helpers import require_csv


def test_training_signature_matches_all_conditions():
    manifest = require_csv("metrics/factorial_training_manifest.csv")
    assert manifest.training_signature_sha256.nunique() == 1
    assert manifest.status.eq("completed").all()

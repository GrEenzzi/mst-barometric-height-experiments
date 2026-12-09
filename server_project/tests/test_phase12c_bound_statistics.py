from phase12c_helpers import require_csv


def test_bounded_models_have_audited_bounds_and_saturation_rows():
    manifest = require_csv("metrics/factorial_training_manifest.csv")
    bounded = manifest.loc[manifest.bounded.astype(bool)]
    assert bounded.output_bound.notna().all()
    assert (bounded.output_bound.astype(float) > 0).all()
    saturation = require_csv("metrics/saturation_statistics.csv")
    assert saturation.loc[saturation.bounded.astype(bool), "fraction_over_90_percent_bound"].notna().all()

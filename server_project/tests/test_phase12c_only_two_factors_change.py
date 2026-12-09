from barofusion.models.factorial_residual import FACTORIAL_SPECS


def test_factorial_specs_have_only_two_binary_switches():
    assert set(FACTORIAL_SPECS) == {
        "direct_unbounded",
        "direct_bounded",
        "rate_unbounded",
        "rate_bounded",
    }
    assert {tuple(sorted(spec.items())) for spec in FACTORIAL_SPECS.values()} == {
        (("bounded", False), ("time_scaled", False)),
        (("bounded", True), ("time_scaled", False)),
        (("bounded", False), ("time_scaled", True)),
        (("bounded", True), ("time_scaled", True)),
    }

from phase12c_helpers import require_csv


def test_residual_rate_enters_complete_fusion_table():
    table = require_csv("tables/vertical_fusion_complete.csv")
    assert "rate_bounded_static" in set(table.method)
    row = table.loc[table.method.eq("rate_bounded_static")].iloc[0]
    assert row.seeds == 3
    assert 0 <= row.improved_vs_vio_count <= 22
    assert 0 <= row.improved_vs_physics_count <= 22

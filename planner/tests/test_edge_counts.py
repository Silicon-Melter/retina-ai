from sim.edge_counts import geh


def test_geh():
    assert geh(0, 0) == 0.0
    assert round(geh(1000, 1000), 6) == 0.0
    assert round(geh(400, 100), 2) == 18.97   # sqrt(2 * 300^2 / 500)
    assert round(geh(100, 400), 2) == 18.97

import math
from pathlib import Path

import pytest
import sumolib

from planner.corridor import build, route_from_shape, route_shape
from planner.netcfg import ROOT, load, point_xy

WIDE = ROOT / "config/huachiew_wide.yaml"
pytestmark = pytest.mark.skipif(not (ROOT / "data/net/huachiew_wide.net.xml").exists(),
                                reason="run `python -m net.build` first")


@pytest.fixture(scope="module")
def wide():
    cfg, net_path, poi, _ = load(WIDE)
    return cfg, sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True), poi


def test_latlon_round_trip(wide):
    cfg, net, _ = wide
    for key in ("start", "goal"):
        lat, lon = cfg[key]
        x, y = point_xy(net, cfg, key)
        lon2, lat2 = net.convertXY2LonLat(x, y)
        m = math.hypot((lat2 - lat) * 111320, (lon2 - lon) * 111320 * math.cos(math.radians(lat)))
        assert m < 1
        assert net.getNeighboringEdges(x, y, 50)


def test_xy_config_unchanged():
    cfg, net_path, poi, data = load(ROOT / "config/huachiew.yaml")
    assert point_xy(None, cfg, "start") == tuple(cfg["start"])
    assert poi == net_path.parent / "huachiew.poi.xml" and data == ROOT / "data"


def test_wide_corridor(wide):
    _, net, poi = wide
    edges = route_from_shape(net, route_shape(poi))
    cps, _ = build(net, edges)
    assert sum(e.getLength() for e in edges) == pytest.approx(2522, rel=0.03)
    assert len(cps) == 5


def test_short_edge_chain_keeps_a_lane(wide):
    # the usual route from Din So (E3 start 162639454#1) starts with 0, 10 and 4 m edges whose lanes didn't lead on
    from planner.costs import Costs
    from planner.routes import best_path
    from planner.state import RouteView
    _, net, poi = wide
    edges = best_path(net, Costs.static(net), net.getEdge("162639454#1"), route_from_shape(net, route_shape(poi))[-1])
    view = RouteView(edges, build(net, edges)[0])
    assert all(view.lanes) and all(s > 0 for s in view.sat)

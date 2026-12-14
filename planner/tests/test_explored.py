import json
import subprocess

import pytest
import sumolib

from planner import explored
from planner.costs import Costs
from planner.explored import explored_doc, routes_doc
from planner.routes import Route, candidates, wave


@pytest.fixture
def net(tmp_path):
    out = tmp_path / "grid.net.xml"
    subprocess.run([sumolib.checkBinary("netgenerate"), "--grid", "--grid.number=5", "--grid.length=200",
                    "--default.lanenumber", "2", "-o", str(out), "--no-warnings"], check=True, capture_output=True)
    n = sumolib.net.readNet(str(out), withPrograms=True, withConnections=True)
    n.convertXY2LonLat = lambda x, y: (100.5 + x / 101000, 13.75 + y / 111000)  # the grid has no projection
    for e in n.getEdges():
        e._name = "Main St" if e.getID().startswith(("A", "B")) else "Side St"
    return n


def ends(net):
    return net.getNode("A0").getOutgoing()[0], net.getNode("E4").getIncoming()[0]


def test_explored_shape_sorted_rounded(net):
    start, goal = ends(net)
    w = wave(net, Costs.static(net), goal)
    doc = explored_doc(net, w, 60, plan_id="p1", version=2)
    assert (doc["plan_id"], doc["version"], doc["from"]) == ("p1", 2, "destination")
    assert doc["t_max_s"] == 72.0
    ts = [e["t_s"] for e in doc["edges"]]
    assert ts == sorted(ts) and 0 < len(ts) < len(net.getEdges()) and max(ts) <= 72.0
    assert len(ts) == sum(t <= 72.0 for t in w.T.values())
    for e in doc["edges"]:
        assert len(e["line"]) >= 2
        for lat, lon in e["line"]:
            assert lat == round(lat, 5) and lon == round(lon, 5)
            assert 13.75 <= lat <= 13.76 and 100.5 <= lon <= 100.51
    assert doc["edges"][0]["t_s"] == min(round(t, 1) for t in w.T.values())


def test_explored_caps_edges_and_bytes(net, monkeypatch):
    start, goal = ends(net)
    w = wave(net, Costs.static(net), goal)
    doc = explored_doc(net, w, 1e6, max_edges=10)
    assert len(doc["edges"]) == 10
    assert doc["t_max_s"] == doc["edges"][-1]["t_s"]  # cut short: the radius shown is where the cap fell
    full = explored_doc(net, w, 1e6)
    assert len(full["edges"]) == len(net.getEdges()) and full["t_max_s"] == 1e6 * 1.2
    monkeypatch.setattr(explored, "MAX_BYTES", 3000)
    small = explored_doc(net, w, 1e6)
    assert 0 < len(small["edges"]) < len(net.getEdges())
    assert len(json.dumps(small, separators=(",", ":"))) <= 3000
    assert small["t_max_s"] == small["edges"][-1]["t_s"]


def test_simplify_keeps_corners_drops_collinear():
    pts = [(0, 0), (50, 0.5), (100, 0), (100, 100)]
    assert explored._rdp(pts, 2) == [(0, 0), (100, 0), (100, 100)]
    assert explored._rdp(pts, 0.1) == pts


def test_routes_doc(net):
    start, goal = ends(net)
    cs = candidates(net, Costs.static(net), start, goal, k=4, max_overlap=0.9, max_ratio=3)
    assert len(cs) >= 3
    cs = [Route(r.edges, r.eta_s + 10 * i, r.length_m) for i, r in enumerate(cs)]  # eta as shown
    doc = routes_doc(net, cs, 1, incident={"edges": [cs[0].edges[1].getID()], "length_m": 200, "lat": 13.7512345,
                                           "lon": 100.5012345})
    assert set(doc) == {"chosen", "alternatives", "incidents"}
    assert doc["chosen"]["eta_s"] == round(cs[1].eta_s)
    assert doc["chosen"]["distance_m"] == round(cs[1].length_m)
    alts = doc["alternatives"]
    assert len(alts) == 2 and alts[0]["eta_s"] <= alts[1]["eta_s"]
    assert [a["eta_s"] for a in alts] == \
        sorted(round(r.eta_s) for i, r in enumerate(cs) if i != 1)[:2]
    for r in [doc["chosen"], *alts]:
        assert r["via"] in ("Main St", "Side St")
        assert all(p == [round(p[0], 5), round(p[1], 5)] for p in r["polyline"])
        assert len(r["polyline"]) >= 2
    assert doc["incidents"] == [{"lat": 13.75123, "lon": 100.50123,
                                 "note": f"Road blocked on {net.getEdge(cs[0].edges[1].getID()).getName()}, 200 m"}]
    assert routes_doc(net, cs, 0)["incidents"] == []


def test_via_is_street_not_shared_with_chosen(net):
    a, b = net.getEdges()[:2]
    a._name, b._name = "Shared St", "Own St"
    r = Route([a, b], 1.0, 10.0)
    assert explored._main_street(r.edges, {a.getID()}) == "Own St"
    assert explored._main_street(r.edges, {a.getID(), b.getID()}) in ("Shared St", "Own St")  # all shared: main street
    assert explored._main_street([a, b], ()) in ("Shared St", "Own St")

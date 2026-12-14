"""planner/twin_feed.py: the plan document, the app (/plan 404 then 200, /scene label, WS frames) and the daemon flag."""
import pytest
import sumolib
from fastapi.testclient import TestClient

from planner import hub_daemon, twin_feed
from planner.costs import Costs
from planner.netcfg import ROOT, load
from tests.test_hub_daemon import FakeSim, row
from tests.test_live import LIGHTS, tls_net  # noqa: F401  (fixture)
from tests.test_routes import ends

WIDE = ROOT / "config/huachiew_wide.yaml"
needs_wide = pytest.mark.skipif(not (ROOT / "data/net/huachiew_wide.net.xml").exists(),
                                reason="run `python -m net.build` first")


@pytest.fixture(scope="module")
def world():
    _, net_path, _, _ = load(WIDE)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    return net, Costs.static(net)


@needs_wide
def test_plan_doc(world):
    net, costs = world
    sim = FakeSim(net, costs)
    r = {**row(), "clear": True}
    plan, explored, _ = hub_daemon.answer_live(net, sim, r, 9)
    edge = next(e for e in net.getEdges() if e.getName())
    doc = twin_feed.plan_doc(net, r, plan, explored, [edge])
    assert set(doc) == {"id", "leg", "clear", "eta_s", "baseline_eta_s", "explored", "routes", "actions", "incident"}
    assert doc["id"] == 1 and doc["leg"] == "to_hospital" and doc["clear"] is True
    assert doc["eta_s"] == plan["route"]["eta_s"] < doc["baseline_eta_s"] and doc["actions"] == sim.actions
    assert doc["explored"] is explored and doc["explored"]["edges"]
    assert [x["chosen"] for x in doc["routes"]] == [True] + [False] * (len(doc["routes"]) - 1)
    assert doc["routes"][0]["eta_s"] == doc["eta_s"] and len(doc["routes"]) == 1 + len(plan["route"]["alternatives"])
    for x in doc["routes"]:   # lon, lat: longitude 100.x first
        assert all(100.4 < lon < 100.6 and 13.7 < lat < 13.8 for lon, lat in x["path"])
    assert len(doc["incident"]) == 1 and len(doc["incident"][0]) >= 2
    assert all(100.4 < lon < 100.6 and 13.7 < lat < 13.8 for lon, lat in doc["incident"][0])
    assert twin_feed.plan_doc(net, row(), plan, None)["incident"] == []


@pytest.fixture
def feed(tls_net, tmp_path):  # noqa: F811
    """A TwinFeed on the lights grid with a steady flow; closes TraCI afterwards."""
    start, goal = ends(tls_net)
    demand = tmp_path / "demand.rou.xml"
    demand.write_text(f'<routes>\n<flow id="f0" begin="0" end="3600" period="3" from="{start.getID()}" '
                      f'to="{goal.getID()}"/>\n</routes>\n')
    sim = twin_feed.TwinSim(tls_net, tmp_path / "grid.net.xml", demand, warmup_s=30)
    sim.junction = twin_feed.junction(tls_net)
    sim.start()
    (tmp_path / "b.geojson").write_text('{"type":"FeatureCollection","features":[]}')
    f = twin_feed.TwinFeed(tls_net, sim, tmp_path / "b.geojson")
    f.publish()
    yield f, sim, start, goal
    sim.close()


def test_plan_404_then_200_and_scene(feed):
    f, *_ = feed
    with TestClient(twin_feed.create_app(f)) as c:
        assert c.get("/plan").status_code == 404
        assert c.get("/scene").json()["label"] == "SIMULATION (SUMO) · traffic sensing assumed"
        assert c.get("/buildings.geojson").json()["features"] == []
        f.set_plan({"id": 5, "routes": []})
        r = c.get("/plan")
        assert r.status_code == 200 and r.json() == {"id": 5, "routes": []}
        assert c.get("/").status_code == 200   # twin/web


def test_ws_frame_has_plan_id_and_ambulance(feed):
    f, sim, start, goal = feed
    p = sim.plan(start, goal, clear=True)
    with TestClient(twin_feed.create_app(f)) as c:
        with c.websocket_connect("/ws") as ws:
            first = ws.receive_json()
            assert first["plan_id"] is None and not [v for v in first["vehicles"] if v[1] == "ambulance"]
        f.set_plan({"id": 7})
        sim.drive(p["cands"][p["best"]].edges, True)
        for _ in range(5):
            sim.step()
        f.publish()
        with c.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
    amb = [v for v in msg["vehicles"] if v[1] == "ambulance"]
    assert msg["plan_id"] == 7 and len(amb) == 1 and msg["tls"] and msg["t"] == sim.now
    assert f.step_ms and max(f.step_ms) < 200


def test_twin_port_needs_live():
    with pytest.raises(SystemExit):
        hub_daemon.main(["--twin-port", "8097"])

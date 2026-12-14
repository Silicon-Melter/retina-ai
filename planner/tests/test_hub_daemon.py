import json
from datetime import datetime, timedelta

import pytest
import sumolib

from planner import hub_daemon
from planner.costs import Costs
from planner.netcfg import ROOT, load
from planner.routes import candidates

WIDE = ROOT / "config/huachiew_wide.yaml"
pytestmark = pytest.mark.skipif(not (ROOT / "data/net/huachiew_wide.net.xml").exists(),
                                reason="run `python -m net.build` first")

START = {"lat": 13.757124, "lon": 100.49471}
GOAL = {"lat": 13.75001, "lon": 100.51551, "name": "Hua Chiew Hospital"}
DON_MUEANG = {"lat": 13.9126, "lon": 100.6067}


@pytest.fixture(scope="module")
def world():
    _, net_path, _, _ = load(WIDE)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    return net, Costs.static(net)


def row(i=1, position=START, destination=GOAL):
    return {"id": i, "case_id": "EM-104", "unit_id": "ALS-04", "stage": "to_hospital", "clear": False,
            "position": position, "destination": destination, "triage": None}


def check_plan(plan):
    """The hub's parse_plan rules (server/hub/store.py needs fastapi, so they are repeated here)."""
    assert plan["state"] in ("planned", "no_route") and type(plan["version"]) is int
    route = plan["route"]
    if route is not None:
        assert all(isinstance(p, list) and len(p) == 2 and all(isinstance(c, (int, float)) for c in p)
                   for p in route["polyline"])
        for s in route["steps"]:
            assert isinstance(s["name"], str) and s["turn"] in ("left", "right", "straight")
            assert isinstance(s["at_m"], (int, float))
        for k in ("distance_m", "eta_s", "baseline_eta_s"):
            assert isinstance(route[k], (int, float))
    assert plan["actions"] == []


def test_answer_start_to_hospital(world):
    net, costs = world
    plan, explored = hub_daemon.answer(net, costs, row(), 123)
    check_plan(plan)
    assert plan["state"] == "planned" and plan["version"] == 123 and plan["incidents"] == []
    r = plan["route"]
    assert 280 <= r["eta_s"] <= 330 and r["baseline_eta_s"] == r["eta_s"]
    assert 1 <= len(r["alternatives"]) <= 2
    assert all(a["eta_s"] >= r["eta_s"] for a in r["alternatives"])
    for line in [r["polyline"]] + [a["polyline"] for a in r["alternatives"]]:
        assert len(line) >= 2
        assert all(13.741 <= lat <= 13.766 and 100.485 <= lon <= 100.526 for lat, lon in line)
    assert r["steps"] and r["steps"][0]["at_m"] == 0
    at = [s["at_m"] for s in r["steps"]]
    assert at == sorted(set(at))
    assert explored["plan_id"] == 1 and explored["version"] == 123 and explored["edges"]
    assert len(json.dumps(explored).encode()) < 300_000
    print(json.dumps({**plan, "route": {**r, "polyline": r["polyline"][:3],
                                        "alternatives": [{**a, "polyline": a["polyline"][:3]}
                                                         for a in r["alternatives"]]}}, indent=1))


def test_answer_outside_net(world):
    net, costs = world
    plan, explored = hub_daemon.answer(net, costs, row(position=DON_MUEANG), 5)
    assert plan == {"state": "no_route", "version": 5, "route": None, "actions": []} and explored is None


def test_answer_missing_position(world):
    net, costs = world
    r = row()
    del r["position"]
    plan, explored = hub_daemon.answer(net, costs, r, 5)
    assert plan["state"] == "no_route" and explored is None


def test_answer_same_edge(world):
    net, costs = world
    plan, _ = hub_daemon.answer(net, costs, row(destination={**START, "name": "here"}), 5)
    check_plan(plan)
    assert plan["state"] == "planned" and len(plan["route"]["steps"]) == 1
    assert plan["route"]["alternatives"] == []


class FakeHub:
    def __init__(self, rows, put_status=200):
        self.rows, self.put_status, self.calls = rows, put_status, []

    def __call__(self, method, path, body):
        self.calls.append((method, path, body))
        if method == "GET":
            return 200, self.rows
        return self.put_status, {}


def test_poll_once(world):
    net, costs = world
    hub = FakeHub([row(7), row(8, position=DON_MUEANG)])
    assert hub_daemon.poll_once(hub, net, costs, lambda: 999) == 2
    assert [(m, p) for m, p, _ in hub.calls] == [
        ("GET", "/api/plans?state=pending"), ("PUT", "/api/plans/7"), ("PUT", "/api/plans/7/explored"),
        ("PUT", "/api/plans/8")]
    assert [b["version"] for _, _, b in hub.calls[1:]] == [999, 999, 999]
    assert hub.calls[1][2]["state"] == "planned" and hub.calls[3][2]["state"] == "no_route"


def test_poll_once_put_rejected(world, capsys):
    net, costs = world
    hub = FakeHub([row(7)], put_status=400)
    assert hub_daemon.poll_once(hub, net, costs, lambda: 1) == 0
    assert "400" in capsys.readouterr().err


def test_main_needs_hub_url(monkeypatch):
    monkeypatch.delenv("HUB_INGEST_URL", raising=False)
    monkeypatch.setenv("RETINA_INGEST_TOKEN", "s3cret-token")
    with pytest.raises(SystemExit) as e:
        hub_daemon.main(["--once"])
    assert "HUB_INGEST_URL" in str(e.value) and "s3cret-token" not in str(e.value)


class FakeSim:
    """LiveSim without SUMO: real candidates on static costs, predicted arrivals 20% under the live ETAs."""

    def __init__(self, net, costs):
        self.net, self.costs = net, costs
        self.driving, self.fix, self.segments, self.drives = False, None, [{"id": "e1", "line": [[1, 2]],
                                                                         "level": "free", "queue": 0}], []
        self.actions = [{"type": "early_green", "junction": "CP1", "at_s": 30}]

    def plan(self, start, goal, clear):
        cands = candidates(self.net, self.costs, start, goal, k=3)
        pred = [r.eta_s * 0.8 for r in cands]
        best = min(range(len(cands)), key=pred.__getitem__)
        return {"cands": cands, "pred": pred, "best": best, "eta_s": pred[best] if clear else cands[best].eta_s,
                "baseline_eta_s": min(r.eta_s for r in cands), "actions": self.actions if clear else []}

    def drive(self, edges, clear):
        self.drives.append((edges, clear))

    def amb_fix(self):
        return self.fix

    def traffic_segments(self):
        return self.segments


def test_answer_live_clear(world):
    net, costs = world
    sim = FakeSim(net, costs)
    plan, explored, edges = hub_daemon.answer_live(net, sim, {**row(), "clear": True}, 77)
    p = sim.plan(*hub_daemon._ends(net, costs, row()), True)
    check_plan({**plan, "actions": []})
    assert plan["state"] == "planned" and plan["version"] == 77 and plan["incidents"] == []
    r = plan["route"]
    assert r["eta_s"] == round(p["pred"][p["best"]])
    assert r["baseline_eta_s"] == round(min(c.eta_s for c in p["cands"]))
    assert plan["actions"] == sim.actions
    assert sorted(a["eta_s"] for a in r["alternatives"]) == sorted(
        round(q) for i, q in enumerate(p["pred"]) if i != p["best"])[:len(r["alternatives"])]
    assert isinstance(explored, dict) and explored["plan_id"] == 1 and explored["version"] == 77
    assert [e.getID() for e in edges] == [e.getID() for e in p["cands"][p["best"]].edges]


def test_answer_live_no_clear(world):
    net, costs = world
    sim = FakeSim(net, costs)
    plan, explored, edges = hub_daemon.answer_live(net, sim, row(), 77)
    p = sim.plan(*hub_daemon._ends(net, costs, row()), False)
    check_plan(plan)
    assert plan["actions"] == [] and plan["route"]["eta_s"] == round(p["cands"][p["best"]].eta_s)
    assert explored is not None and edges


def test_answer_live_incident(world):
    net, costs = world
    sim = FakeSim(net, costs)
    edge = next(e for e in net.getEdges() if e.getName())
    incident = {"edges": [edge.getID()], "lat": 13.7501234, "lon": 100.5, "length_m": 300}
    plan, _, _ = hub_daemon.answer_live(net, sim, row(), 5, incident)
    assert len(plan["incidents"]) == 1
    i = plan["incidents"][0]
    assert i["lat"] == 13.75012 and i["lon"] == 100.5 and "300 m" in i["note"]


def test_answer_live_no_route(world):
    net, costs = world
    plan, explored, edges = hub_daemon.answer_live(net, FakeSim(net, costs), row(position={"lat": 14.2, "lon": 100.9}), 5)
    assert plan == {"state": "no_route", "version": 5, "route": None, "actions": []}
    assert explored is None and edges is None


def test_poll_once_live_hooks(world):
    net, costs = world
    rows = [row(7), row(8)]
    planned = {"state": "planned", "version": 1, "route": None, "incidents": [], "actions": []}
    calls = []
    assert hub_daemon.poll_once(FakeHub(rows), net, costs, lambda: 1, lambda r, v: (planned, None),
                                lambda r, p: calls.append((r, p))) == 2
    assert calls == [(rows[0], planned), (rows[1], planned)]
    calls.clear()
    assert hub_daemon.poll_once(FakeHub(rows, put_status=500), net, costs, lambda: 1, lambda r, v: (planned, None),
                                lambda r, p: calls.append((r, p))) == 0
    assert calls == []


def test_tick_posts_position_and_traffic(world):
    net, costs = world
    sim = FakeSim(net, costs)
    sim.driving = True
    sim.fix = {"t": 5, "lat": 13.75, "lon": 100.5, "speed_kmh": 42.5, "heading": 90, "edge": "x"}
    state = {"unit": "ALS-04", "case": "EM-104"}
    hub = FakeHub([])
    hub_daemon.tick(hub, sim, state, 10, "2026-11-06T10:00:00+07:00")
    assert [(m, p) for m, p, _ in hub.calls] == [("POST", "/api/units/ALS-04/positions"),
                                                  ("PUT", "/api/trafficmap/sumo")]
    assert hub.calls[0][2] == {"ts": "2026-11-06T10:00:00+07:00", "lat": 13.75, "lon": 100.5, "speed_kmh": 42.5,
                               "heading": 90, "source": "sumo", "case_id": "EM-104"}
    assert hub.calls[1][2] == {"generated_at": "2026-11-06T10:00:00+07:00", "segments": sim.segments}
    hub = FakeHub([])
    hub_daemon.tick(hub, sim, state, 3, "t")
    assert [(m, p) for m, p, _ in hub.calls] == [("POST", "/api/units/ALS-04/positions")]
    hub = FakeHub([])
    sim.driving = False
    hub_daemon.tick(hub, sim, state, 3, "t")
    assert hub.calls == []
    sim.driving = True
    hub_daemon.tick(lambda m, p, b: (500, {}), sim, state, 20, "t")   # logged and skipped, no raise


def test_now_iso():
    s = hub_daemon.now_iso()
    assert s.endswith("+07:00") and datetime.fromisoformat(s).utcoffset() == timedelta(hours=7)

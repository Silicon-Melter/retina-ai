import pytest
import sumolib
import traci

from planner.choose import score
from planner.costs import Costs
from planner.live import LiveSim, level
from planner.routes import best_path, candidates
from planner.schedule import NEAR_M
from sim.incident import SPEED
from tests.test_routes import ends, make_grid


LIGHTS = ",".join(f"{c}{r}" for c in "ABCDE" for r in range(5) if (c in "AE") + (r in (0, 4)) < 2)  # all but corners


@pytest.fixture
def tls_net(tmp_path):
    """The 5x5 grid with a light at every non-corner node, so every route has lights."""
    n = make_grid(tmp_path, "--tls.set", LIGHTS)
    n.convertXY2LonLat = lambda x, y: (100.5 + x / 101000, 13.75 + y / 111000)  # the grid has no projection
    return n


@pytest.fixture
def make_sim(tls_net, tmp_path):
    """Factory for a LiveSim on the lights grid with a steady flow across it; closes TraCI afterwards."""
    start, goal = ends(tls_net)
    demand = tmp_path / "demand.rou.xml"
    back = tls_net.getNode("E4").getOutgoing()[0], tls_net.getNode("A0").getIncoming()[0]
    demand.write_text(
        '<routes>\n'
        f'<flow id="f0" begin="0" end="3600" period="3" from="{start.getID()}" to="{goal.getID()}"/>\n'
        f'<flow id="f1" begin="0" end="3600" period="4" from="{back[0].getID()}" to="{back[1].getID()}"/>\n'
        '</routes>\n')
    sims = []

    def make(**kw):
        sim = LiveSim(tls_net, tmp_path / "grid.net.xml", demand, **{"warmup_s": 30, **kw})
        sims.append(sim)
        sim.start()
        return sim

    yield make
    for sim in sims:
        sim.close()


def test_start_warms_up(make_sim, tls_net):
    sim = make_sim()
    assert sim.now >= 30
    assert sim.costs is not None and set(sim.costs.tt) == {e.getID() for e in tls_net.getEdges()}


def test_plan_clear_and_not(make_sim, tls_net):
    sim = make_sim()
    start, goal = ends(tls_net)
    p = sim.plan(start, goal, clear=True)
    assert p["best"] == min(range(len(p["pred"])), key=p["pred"].__getitem__)
    assert p["eta_s"] == p["pred"][p["best"]]
    assert p["baseline_eta_s"] == min(r.eta_s for r in p["cands"])
    assert p["actions"]
    for i, a in enumerate(p["actions"]):
        assert set(a) == {"type", "junction", "at_s"}
        assert a["type"] == "early_green" and a["junction"] == f"CP{i + 1}" and isinstance(a["at_s"], int)
    q = sim.plan(start, goal, clear=False)
    assert q["best"] == p["best"]
    assert q["eta_s"] == q["cands"][q["best"]].eta_s
    assert q["actions"] == []


WHY_KEYS = {"cp", "lat", "lon", "lanes", "queue_veh", "exit_free_veh", "exit_rate_vps", "clear_s", "reach_s",
            "green_in_s", "delay_s", "capped", "reason"}


def test_plan_why(make_sim, tls_net):
    sim = make_sim()
    p = sim.plan(*ends(tls_net), clear=True)
    assert sim.last_plan is p
    assert len(p["why"]) == len(p["cands"]) == len(p["pred"])
    assert any(rows for rows in p["why"]) and all(set(row) == WHY_KEYS for rows in p["why"] for row in rows)
    now = sim.now
    for r, pr in zip(p["cands"], p["pred"]):
        assert abs(pr - (score(tls_net, r, now, sim.costs.tt).eta_s - now)) < 1e-9
    assert p["usual"] is None


def test_usual_route_is_a_candidate(make_sim, tls_net):
    start, goal = ends(tls_net)
    sim = make_sim(usual=True)
    p = sim.plan(start, goal, clear=False)
    usual = [e.getID() for e in best_path(tls_net, Costs.static(tls_net), start, goal)]
    assert p["usual"] is not None and [e.getID() for e in p["cands"][p["usual"]].edges] == usual
    sim.usual = False
    plain = sim.plan(start, goal, clear=False)
    assert plain["usual"] is None
    ref = candidates(tls_net, sim.costs, start, goal, k=3)
    assert [[e.getID() for e in r.edges] for r in plain["cands"]] == [[e.getID() for e in r.edges] for r in ref]


def test_sumo_args_reach_sumo(make_sim, monkeypatch):
    cmds = []
    real = traci.start
    monkeypatch.setattr(traci, "start", lambda cmd, *a, **k: (cmds.append(list(cmd)), real(cmd, *a, **k))[1])
    make_sim().close()
    sim = make_sim(sumo_args=("--lateral-resolution", "0.8"))
    assert cmds[1][-2:] == ["--lateral-resolution", "0.8"] and cmds[1][:-2] == cmds[0]
    assert cmds[0][-4:] == ["--no-step-log", "true", "--no-warnings", "true"] and sim.sumo_args == [
        "--lateral-resolution", "0.8"]


def test_exit_model_fills_exit_fields(make_sim, tls_net):
    p = make_sim(exit_model=True).plan(*ends(tls_net), clear=True)
    assert any(row["exit_free_veh"] is not None for rows in p["why"] for row in rows)


def test_chain_fills_chain_fields_and_drives_with_the_near_rule(make_sim, tls_net):
    sim = make_sim(chain=True)
    p = sim.plan(*ends(tls_net), clear=True)
    assert all("holds" in row for rows in p["why"] for row in rows)
    assert any(row["room_veh"] is not None for rows in p["why"] for row in rows)
    sim.drive(p["cands"][p["best"]].edges, True)
    assert sim.ctrl.chain and sim.ctrl.near_m == NEAR_M


def test_same_seed_same_state(make_sim):
    def state():
        sim = make_sim(seed=3)
        for _ in range(40):
            sim.step()
        out = {v: (traci.vehicle.getLaneID(v), round(traci.vehicle.getLanePosition(v), 3))
               for v in traci.vehicle.getIDList()}
        sim.close()
        return out

    a = state()
    assert a and a == state()


def test_drive_to_arrival(make_sim, tls_net):
    sim = make_sim()
    p = sim.plan(*ends(tls_net), clear=True)
    sim.drive(p["cands"][p["best"]].edges, clear=True)
    assert not sim.ctrl.chain and sim.ctrl.near_m is None  # the chain model and its near rule are opt-in
    fixes = []
    for _ in range(600):
        sim.step()
        if not sim.driving:
            break
        fix = sim.amb_fix()
        if fix:
            fixes.append(fix)
    else:
        pytest.fail("ambulance did not arrive in 600 steps")
    assert fixes and all({"lat", "lon", "speed_kmh", "heading", "edge"} <= set(f) for f in fixes)
    assert sim.amb_fix() is None


def test_redrive_replaces(make_sim, tls_net):
    sim = make_sim()
    p = sim.plan(*ends(tls_net), clear=True)
    edges = p["cands"][p["best"]].edges
    sim.drive(edges, clear=True)
    for _ in range(3):
        sim.step()
    sim.drive(edges, clear=True)
    sim.step()
    assert traci.vehicle.getIDList().count("amb") == 1 and sim.driving
    assert traci.vehicle.getRouteID("amb") == "amb_route_2"


def test_restart(make_sim):
    sim = make_sim(warmup_s=20, restart_s=40)
    last = sim.now
    for _ in range(100):
        now = sim.step()
        if now < last:
            break
        last = now
    else:
        pytest.fail("no restart")
    assert last + 1 >= 40 and 20 <= sim.now < 40
    assert sim.costs is not None


def test_incident_lanes(make_sim, tls_net):
    edge = ends(tls_net)[0]
    sim = make_sim(incident_edges=[edge])
    assert all(traci.lane.getMaxSpeed(ln.getID()) == SPEED for ln in edge.getLanes())


def test_level():
    assert [level(q) for q in (0, 3, 4, 9, 10, 19, 20)] == ["free", "free", "slow", "slow", "jam", "jam", "blocked"]


def test_traffic_segments(make_sim, tls_net):
    sim = make_sim()
    segs = sim.traffic_segments()
    assert len(segs) == len([e for e in tls_net.getEdges() if e.allows("passenger")])
    for s in segs:
        assert isinstance(s["id"], str) and len(s["line"]) >= 2
        assert all(len(pt) == 2 and all(isinstance(v, float) for v in pt) for pt in s["line"])
        assert s["level"] in ("free", "slow", "jam", "blocked")
        assert isinstance(s["queue"], int) and s["queue"] >= 0
        assert s["level"] == level(s["queue"])


def _settle(sim, n=40):
    for _ in range(n):
        sim.step()
    return {tls: traci.trafficlight.getProgram(tls) for tls in traci.trafficlight.getIDList()}


def test_lights_handed_back_after_arrival(make_sim, tls_net):
    """After the clearing ambulance arrives, every light it held runs its own program again."""
    sim = make_sim()
    p = sim.plan(*ends(tls_net), clear=True)
    sim.drive(p["cands"][p["best"]].edges, clear=True)
    served = False
    for _ in range(600):
        sim.step()
        served |= sim.ctrl is not None and "serving" in getattr(sim.ctrl, "state", [])
        if not sim.driving:
            break
    assert served and not sim.driving
    assert _settle(sim) == sim.programs and sim.retiring == []


def test_lights_handed_back_on_redrive(make_sim, tls_net):
    """Replacing the ambulance while a light is served hands that light back; the new clearing keeps the real
    program names."""
    sim = make_sim()
    p = sim.plan(*ends(tls_net), clear=True)
    edges = p["cands"][p["best"]].edges
    sim.drive(edges, clear=True)
    for _ in range(600):
        sim.step()
        if "serving" in sim.ctrl.state:
            break
    else:
        pytest.fail("no light was served")
    sim.drive(edges, clear=False)
    assert sim.retiring
    assert _settle(sim) == sim.programs and sim.retiring == []
    sim.drive(edges, clear=True)
    assert all(d.program == sim.programs[d.tls] for d in sim.ctrl.drivers.values())

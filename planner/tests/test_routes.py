import dataclasses
import math
import subprocess

import pytest
import sumolib

from planner.choose import arrival, choose, explain, score
from planner.corridor import build
from planner.costs import TLS_TURN_S, Costs, free_tt
from planner.routes import Route, candidates, eta, locate, overlap, path, shortest_distance, wave
from planner.schedule import CPIn, schedule
from planner.state import RouteView, chain_state, exit_state, from_traci


def make_grid(tmp, *extra):
    out = tmp / "grid.net.xml"
    subprocess.run([sumolib.checkBinary("netgenerate"), "--grid", "--grid.number=5", "--grid.length=200",
                    "--default.lanenumber", "2", "-o", str(out), "--no-warnings", *extra],
                   check=True, capture_output=True)
    return sumolib.net.readNet(str(out), withPrograms=True, withConnections=True)


@pytest.fixture
def net(tmp_path):
    return make_grid(tmp_path)


@pytest.fixture
def tls_net(tmp_path):
    return make_grid(tmp_path, "--tls.set", "B1,C2,D3")


def ends(net):
    return net.getNode("A0").getOutgoing()[0], net.getNode("E4").getIncoming()[0]


def test_wave_tree(net):
    start, goal = ends(net)
    w = wave(net, Costs.static(net), goal)
    assert len(w.T) == len(net.getEdges())
    assert w.T[goal.getID()] == min(w.T.values()) == pytest.approx(free_tt(goal) / 2)
    for e, n in w.next.items():
        assert w.T[e] >= w.T[n]
        assert net.getEdge(e).getConnections(net.getEdge(n))  # a real connection
    assert [w.T[i] for i in w.order] == sorted(w.T.values())
    p = path(w, start)
    assert p[0] is start and p[-1] is goal
    assert all(a.getConnections(b) for a, b in zip(p, p[1:]))
    assert eta(Costs.static(net), p) == pytest.approx(w.T[start.getID()])
    assert not any(a.getFromNode() == b.getToNode() and a.getToNode() == b.getFromNode() for a, b in zip(p, p[1:]))


def test_stop_edges_stops_early(net):
    start, goal = ends(net)
    full = wave(net, Costs.static(net), goal)
    near = net.getEdge(full.order[len(full.order) // 4])
    short = wave(net, Costs.static(net), goal, [near])
    assert near.getID() in short.T and len(short.T) < len(full.T)
    assert wave(net, Costs.static(net), goal, t_max=60).T.keys() < full.T.keys()


def test_jam_changes_route(net):
    start, goal = ends(net)
    costs = Costs.static(net)
    best = path(wave(net, costs, goal), start)
    mid = best[1:-1][len(best) // 2 - 1: len(best) // 2 + 1]
    jam = Costs({k: v * 10 if k in {e.getID() for e in mid} else v for k, v in costs.tt.items()}, costs.turn)
    new = path(wave(net, jam, goal), start)
    assert not {e.getID() for e in mid} & {e.getID() for e in new}
    assert eta(jam, new) < eta(jam, best)


def test_candidates(net):
    start, goal = ends(net)
    costs = Costs.static(net)
    rs = candidates(net, costs, start, goal, k=3)
    assert len(rs) >= 2
    assert [r.eta_s for r in rs] == sorted(r.eta_s for r in rs)
    for i, a in enumerate(rs):
        assert a.eta_s == pytest.approx(eta(costs, a.edges)) and a.edges[0] is start and a.edges[-1] is goal
        for b in rs[i + 1:]:
            assert overlap(a.edges, b.edges) <= 0.7
    assert all(r.eta_s <= 1.5 * rs[0].eta_s for r in rs)
    # extras: a duplicate is dropped, a distinct route is added
    assert len(candidates(net, costs, start, goal, k=1, extra=[rs[0].edges])) == 1
    sd = shortest_distance(net, start, goal)
    assert sd[0] is start and sd[-1] is goal


def test_tls_turn_cost(tls_net):
    costs = Costs.static(tls_net)
    assert costs.turn and set(costs.turn.values()) == {TLS_TURN_S}
    a = tls_net.getEdge("A1B1")
    through = tls_net.getEdge("B1C1")
    assert costs.turn[(a.getID(), through.getID())] == TLS_TURN_S
    assert eta(costs, [a, through]) == pytest.approx(costs.tt[a.getID()] + TLS_TURN_S + costs.tt[through.getID()] / 2)


def test_locate(net):
    e = net.getEdge("A0B0")
    x, y = e.getShape()[0][0] + 100, e.getShape()[0][1]
    near = locate(net, x, y, r=20)
    assert near and near[0].getID() in ("A0B0", "B0A0")
    assert locate(net, x + 5000, y, r=20) == []


def test_route_view_tt(net):
    start, goal = ends(net)
    edges = path(wave(net, Costs.static(net), goal), start)
    free = RouteView(edges, []).tt
    assert free == [e.getLength() / min(e.getSpeed(), 60 / 3.6) * 1.25 for e in edges]
    tt = [10.0 + i for i in range(len(edges))]
    assert RouteView(edges, [], tt=tt).tt == tt
    assert RouteView(edges, [], tt={e.getID(): 7.0 for e in edges}).tt == [7.0] * len(edges)


def test_score_without_cp(net):
    start, goal = ends(net)
    edges = path(wave(net, Costs.static(net), goal), start)
    cps, _ = build(net, edges)
    assert cps == []
    costs = Costs.static(net)
    r = Route(edges, 0.0, sum(e.getLength() for e in edges))
    assert score(net, r, now=100.0, view_tt=costs.tt).eta_s == pytest.approx(100.0 + sum(costs.tt[e.getID()] for e in edges))
    assert score(net, r, now=0.0).eta_s == pytest.approx(sum(RouteView(edges, []).tt))


def test_choose_hysteresis(net):
    start, goal = ends(net)
    a, b = candidates(net, Costs.static(net), start, goal, k=2)[:2]
    cur = Route(a.edges, 100.0, a.length_m)
    assert choose([cur, Route(b.edges, 95.0, b.length_m)], current=cur).edges is a.edges   # 5 s: keep
    assert choose([cur, Route(b.edges, 80.0, b.length_m)], current=cur).edges is b.edges   # 20 s: switch
    assert choose([cur, Route(b.edges, 80.0, b.length_m)]).edges is b.edges                # nothing current: best
    assert choose([Route(b.edges, 80.0, b.length_m)], current=cur).edges is b.edges        # current gone


def test_costs_from_traci_empty_net(tls_net, tmp_path):
    """No vehicles: live costs equal the static ones, with and without smoothing."""
    import traci
    traci.start([sumolib.checkBinary("sumo"), "-n", str(tmp_path / "grid.net.xml"), "--no-step-log", "true",
                 "--no-warnings", "true", "--end", "100"])
    try:
        traci.simulationStep()
        static, live = Costs.static(tls_net), Costs.from_traci(tls_net)
        assert live.tt == pytest.approx(static.tt) and live.turn == pytest.approx(static.turn)
        traci.simulationStep()
        again = Costs.from_traci(tls_net, live)
        assert again.tt == pytest.approx(static.tt) and again.t == 2.0
    finally:
        traci.close()


LIGHTS = ",".join(f"{c}{r}" for c in "ABCDE" for r in range(5) if (c in "AE") + (r in (0, 4)) < 2)  # all but corners


@pytest.fixture
def lights_net(tmp_path):
    """The grid with a light at every non-corner node: the A0 to E4 route has 6 CPs, one edge (~180 m) apart."""
    n = make_grid(tmp_path, "--tls.set", LIGHTS)
    n.convertXY2LonLat = lambda x, y: (100.5 + x / 101000, 13.75 + y / 111000)  # the grid has no projection
    return n


def lights_route(n):
    start, goal = ends(n)
    edges = path(wave(n, Costs.static(n), goal), start)
    cps, _ = build(n, edges)
    return edges, cps, RouteView(edges, cps)


def test_explain_pure(lights_net):
    edges, cps, view = lights_route(lights_net)
    assert len(cps) == 6
    ins = [CPIn(10, 30, 20, 1.0),                                                   # late, exit free: too close
           CPIn(100, 0, 20, 1.0),                                                   # ok
           CPIn(100, 20, 20, 1.0, exit_free=0.0, exit_rate=0.1),                    # exit full (205 s > cap)
           CPIn(300, 100, 20, 1.0),                                                 # 105 s > cap, exit free: over
           CPIn(60, 3, 20, 1.0, exit_free=2.0, exit_rate=0.5),                      # ok: small queue
           CPIn(60, 40, 20, 1.0, exit_free=1.0, exit_rate=0.2)]                     # exit full (capped too)
    now = 50.0
    rows = explain(lights_net, view, cps, ins, now)
    assert len(rows) == len(cps)
    keys = {"cp", "lat", "lon", "lanes", "queue_veh", "exit_free_veh", "exit_rate_vps", "clear_s", "reach_s",
            "green_in_s", "delay_s", "capped", "reason"}
    assert all(set(r) == keys for r in rows)
    assert [r["cp"] for r in rows] == list(range(6))
    assert [r["reason"] for r in rows][:4] == ["too close to flush", "ok", "exit full", "over the 90 s hold limit"]
    assert rows[4]["reason"] == "ok" and rows[5]["reason"] == "exit full"
    assert rows[0]["exit_free_veh"] is None and rows[0]["exit_rate_vps"] is None and rows[0]["capped"] is False
    assert (rows[2]["exit_free_veh"], rows[2]["exit_rate_vps"], rows[2]["clear_s"]) == (0.0, 0.1, 205.0)
    assert rows[0]["lanes"] == 2 and rows[2]["capped"] is True and rows[3]["capped"] is True
    assert all(isinstance(r["lat"], float) and isinstance(r["lon"], float) for r in rows)
    plans = schedule(ins, now)
    assert [r["delay_s"] for r in rows] == [round(p.delay_s, 1) for p in plans]
    free = sum(c.tt_s for c in ins) + view.time_between(view.stop_m[-1], view.cum[-1])
    assert arrival(view, ins, now) - now - free == pytest.approx(sum(r["delay_s"] for r in rows), abs=0.2)
    assert explain(lights_net, RouteView(edges, []), [], [], now) == []


@pytest.fixture
def sim_grid(lights_net, tmp_path):
    import traci
    traci.start([sumolib.checkBinary("sumo"), "-n", str(tmp_path / "grid.net.xml"), "--no-step-log", "true",
                 "--no-warnings", "true", "--end", "100"])
    try:
        traci.simulationStep()
        yield traci
    finally:
        traci.close()


def test_exit_state_counts_space_and_speed(lights_net, sim_grid):
    traci = sim_grid
    edges, cps, view = lights_route(lights_net)
    i = 2  # first == last == 2; the next edge (A3A4) is no CP's approach, so the rate comes from speeds
    assert (view.first[i], view.last[i], view.first[i + 1]) == (2, 2, 4)
    free0, rate0 = exit_state(view, i)
    assert free0 == pytest.approx(2 * 150.0 / 7.5) and rate0 == math.inf
    traci.route.add("r", [edges[3].getID(), edges[4].getID()])
    for k in range(3):
        traci.vehicle.add(f"s{k}", "r", departPos=str(10 + 30 * k), departLane="0", departSpeed="0")
        traci.vehicle.setSpeed(f"s{k}", 0)
    traci.simulationStep()
    free, rate = exit_state(view, i)
    assert free == pytest.approx(free0 - 3) and rate == 0.05
    off = from_traci(view, 0.0, range(len(cps)))
    on = from_traci(view, 0.0, range(len(cps)), exit_model=True)
    assert all(c.exit_free == math.inf and c.exit_rate == math.inf for c in off)
    assert [dataclasses.replace(c, exit_free=math.inf, exit_rate=math.inf) for c in on] == off
    assert (on[i].exit_free, on[i].exit_rate) == (free, rate)
    assert on[1].exit_rate == view.sat[2] and on[1].exit_free == pytest.approx(2 * 150.0 / 7.5)  # next CP's stop line


def test_chain_state_room_and_lag(lights_net, sim_grid):
    traci = sim_grid
    edges, cps, view = lights_route(lights_net)
    i = 3  # the link before CP 3: route edges 3 and 4, two lanes each
    assert (view.last[i - 1], view.first[i]) == (2, 4)
    len3, len4 = (view.cum[k + 1] - view.cum[k] for k in (3, 4))
    assert chain_state(view, i) == (pytest.approx(2 * (len3 + len4) / 7.5), 0.0)
    traci.route.add("r", [edges[4].getID(), edges[5].getID()])
    for k in range(3):  # a standing queue in one lane of edge 4, its tail (back of the last car) 5 m into the edge
        traci.vehicle.add(f"s{k}", "r", departPos=str(10 + 30 * k), departLane="0", departSpeed="0")
        traci.vehicle.setSpeed(f"s{k}", 0)
    traci.simulationStep()
    room, lag = chain_state(view, i)
    assert room == pytest.approx(2 * len3 / 7.5 + 2 * 5 / 7.5)  # both lanes count as blocked from that tail on
    assert lag == pytest.approx((len4 - 5) / 7.5)               # 1 s a vehicle from the stop line back to the tail
    off = from_traci(view, 0.0, range(len(cps)))
    on = from_traci(view, 0.0, range(len(cps)), chain=True)
    assert all(c.room_veh is None and c.lag_s == 0.0 for c in off)
    assert [dataclasses.replace(c, room_veh=None, lag_s=0.0) for c in on] == off
    assert on[0].room_veh is None and (on[i].room_veh, on[i].lag_s) == (room, lag)


def test_explain_chain_rows(lights_net):
    edges, cps, view = lights_route(lights_net)
    ins = [CPIn(300, 100, 0, 0.5), CPIn(20, 0, 0, 0.5, room_veh=10, lag_s=30)] + [CPIn(100, 0, 20, 1.0)] * 4
    rows = explain(lights_net, view, cps, ins, 0.0, chain=True)
    assert rows[0]["reason"] == "next signal's queue blocks the exit" and rows[0]["holds"] > 1
    assert (rows[1]["room_veh"], rows[1]["lag_s"], rows[1]["holds"]) == (10, 30, 1) and rows[0]["room_veh"] is None
    assert "holds" not in explain(lights_net, view, cps, ins, 0.0)[0]
    free = sum(c.tt_s for c in ins) + view.time_between(view.stop_m[-1], view.cum[-1])
    assert arrival(view, ins, 0.0, chain=True) - free == pytest.approx(sum(r["delay_s"] for r in rows), abs=0.2)
    assert arrival(view, ins, 0.0, chain=True) > arrival(view, ins, 0.0)

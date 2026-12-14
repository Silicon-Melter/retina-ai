import dataclasses
import math
import random
import statistics
import subprocess
from types import SimpleNamespace

import pytest
import sumolib

from planner.costs import SAT_VPS_LANE, TAU_S, TLS_TURN_S, Costs, free_tt, tls_turns
from planner.schedule import CPIn
from sim import sensing as sm
from sim.sensing import Sensing, covered_tls


@pytest.fixture
def net(tmp_path):
    out = tmp_path / "grid.net.xml"
    subprocess.run([sumolib.checkBinary("netgenerate"), "--grid", "--grid.number=5", "--grid.length=200",
                    "--default.lanenumber", "2", "--tls.set", "B1,C2,D3,B3", "-o", str(out), "--no-warnings"],
                   check=True, capture_output=True)
    return sumolib.net.readNet(str(out), withPrograms=True, withConnections=True)


def test_covered_tls(net):
    n = len(net.getTrafficLights())
    assert n == 4
    assert covered_tls(net, 1, random.Random(0)) is None
    assert covered_tls(net, 0, random.Random(0)) == set()
    a = covered_tls(net, 0.5, random.Random(3))
    assert len(a) == round(n / 2) and a <= {t.getID() for t in net.getTrafficLights()}
    assert covered_tls(net, 0.5, random.Random(3)) == a


def cp_of(*tls):
    return SimpleNamespace(lights=[SimpleNamespace(tls=t) for t in tls])


def test_observe_cp(net):
    cpin = CPIn(10.0, 10.0, 5.0, 2 * SAT_VPS_LANE)
    cp = cp_of("B1")
    assert Sensing(net, None).observe_cp(0, cpin, cp) is cpin
    assert Sensing(net, set()).observe_cp(0, cpin, cp).queue_veh == 0.0
    assert Sensing(net, {"B1"}).observe_cp(0, cpin, cp) is cpin  # covered, no noise
    s = Sensing(net, {"zz", "B1"}, queue_sd=2.0, rng=random.Random(1))
    qs = [s.observe_cp(0, cpin, cp).queue_veh for _ in range(200)]
    assert min(qs) >= 0 and abs(statistics.mean(qs) - 10) < 0.5
    assert Sensing(net, {"B1"}, 2.0, rng=random.Random(1)).observe_cp(0, cpin, cp_of("C2")).queue_veh == 0.0
    assert Sensing(net, set(), 2.0, rng=random.Random(1)).observe_cp(0, cpin, cp).queue_veh == 0.0
    assert Sensing(net, set(), 2.0, rng=random.Random(1)).observe_cp(0, cpin, cp).sat_vps == cpin.sat_vps


def test_observe_cp_exit_fields(net):
    cpin = CPIn(10.0, 10.0, 5.0, 2 * SAT_VPS_LANE)
    full = dataclasses.replace(cpin, exit_free=4.0, exit_rate=0.2)
    cp = cp_of("B1")
    out = Sensing(net, set()).observe_cp(0, full, cp)  # unobserved: no exit information either
    assert (out.queue_veh, out.exit_free, out.exit_rate) == (0.0, math.inf, math.inf)
    # exit fields inf: the same single queue draw as before the exit model, and the same value
    rng, ref = random.Random(7), random.Random(7)
    s = Sensing(net, {"B1"}, queue_sd=2.0, speed_sd=0.3, rng=rng)
    got = s.observe_cp(0, cpin, cp)
    assert got.queue_veh == max(0.0, 10.0 + ref.gauss(0, 2.0 * math.sqrt(2)))
    assert (got.exit_free, got.exit_rate) == (math.inf, math.inf) and rng.getstate() == ref.getstate()
    # finite fields: noisy, free space never negative, rate stays positive
    s = Sensing(net, {"B1"}, queue_sd=2.0, speed_sd=0.3, rng=random.Random(1))
    outs = [s.observe_cp(0, full, cp) for _ in range(200)]
    assert all(o.exit_free >= 0 and o.exit_rate > 0 for o in outs)
    assert len({o.exit_free for o in outs}) > 100 and len({o.exit_rate for o in outs}) > 100
    # no noise: untouched
    assert Sensing(net, {"B1"}).observe_cp(0, full, cp) is full


def test_observe_cp_chain_fields(net):
    cpin = CPIn(10.0, 10.0, 5.0, 2 * SAT_VPS_LANE, room_veh=6.0, lag_s=4.0)
    cp = cp_of("B1")
    out = Sensing(net, set()).observe_cp(0, cpin, cp)  # unobserved: no chain information either
    assert (out.queue_veh, out.room_veh, out.lag_s) == (0.0, None, 0.0)
    assert Sensing(net, {"B1"}).observe_cp(0, cpin, cp) is cpin  # no noise: untouched
    s = Sensing(net, {"B1"}, queue_sd=2.0, rng=random.Random(1))
    outs = [s.observe_cp(0, cpin, cp) for _ in range(200)]
    assert all(o.room_veh >= 0 and o.lag_s == 4.0 for o in outs) and len({o.room_veh for o in outs}) > 100
    assert abs(statistics.mean(o.room_veh for o in outs) - 6) < 1.0


def test_is_truth(net):
    assert Sensing(net, None).is_truth()
    assert not Sensing(net, set()).is_truth()
    assert not Sensing(net, None, latency_s=1).is_truth()


def stub(monkeypatch, net, seq):
    """Costs.from_traci returns the next Costs of seq on each call."""
    it = iter(seq)
    monkeypatch.setattr(sm.Costs, "from_traci", classmethod(lambda cls, n, prev=None, alpha=None: next(it)))


def raw_costs(net, level):
    return Costs({e.getID(): free_tt(e) + level for e in net.getEdges()},
                 {k: TLS_TURN_S + level for k in tls_turns(net)}, None)


def test_costs_uncovered_is_free_flow(net, monkeypatch):
    stub(monkeypatch, net, [raw_costs(net, 20)])
    s = Sensing(net, set())
    c = s.costs(0)
    assert all(c.tt[e.getID()] == pytest.approx(free_tt(e)) for e in net.getEdges())
    assert all(v == TLS_TURN_S for v in c.turn.values())


def test_costs_covered_edges_only_at_covered_lights(net, monkeypatch):
    stub(monkeypatch, net, [raw_costs(net, 20)])
    c = Sensing(net, {"B1"}).costs(0)
    for e in net.getEdges():
        seen = e.getToNode().getID() == "B1"
        assert c.tt[e.getID()] == pytest.approx(free_tt(e) + (20 if seen else 0))
    for (frm, _), v in c.turn.items():
        assert v == pytest.approx(TLS_TURN_S + (20 if net.getEdge(frm).getToNode().getID() == "B1" else 0))


def test_costs_noise_keeps_free_flow_floor_and_is_seeded(net, monkeypatch):
    def one(seed):
        stub(monkeypatch, net, [raw_costs(net, 20)])
        return Sensing(net, None, queue_sd=1, speed_sd=0.3, rng=random.Random(seed)).costs(0)
    a, b = one(5), one(5)
    assert a.tt == b.tt and a.turn == b.turn
    assert a.tt != raw_costs(net, 20).tt
    assert all(v >= TLS_TURN_S for v in a.turn.values())


def test_costs_latency_and_smoothing(net, monkeypatch):
    levels = {0: 0, 5: 10, 10: 20, 15: 40}
    stub(monkeypatch, net, [raw_costs(net, v) for v in levels.values()])
    s = Sensing(net, None, latency_s=10)
    e = net.getEdges()[0]
    out = {t: s.costs(t) for t in levels}
    assert out[15].t == 5  # newest entry at or before 15 - 10
    assert out[0].t == 0 and out[5].t == 0 and out[10].t == 0  # nothing old enough yet: the oldest entry
    # smoothing: t=0 taken as is, then the entry of t=5 enters with alpha from dt = 5
    a = 1 - math.exp(-5 / TAU_S)
    assert out[0].tt[e.getID()] == pytest.approx(free_tt(e))
    assert out[15].tt[e.getID()] == pytest.approx(free_tt(e) + a * 10)
    k = next(iter(out[15].turn))
    assert out[15].turn[k] == pytest.approx(TLS_TURN_S + a * 10)

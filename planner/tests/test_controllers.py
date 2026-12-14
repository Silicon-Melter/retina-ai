from types import SimpleNamespace

import sim.controllers as C
from planner.schedule import CPIn


class FakeDriver:
    yellow, phases = 3.0, ["GGrr", "rrGG"]

    def __init__(self, tls):
        self.calls = []

    def go(self, tgt, t, resume_phase=None):
        self.calls.append((t, tgt, resume_phase))

    def cross_phase(self, approach):
        return 1

    def step(self, t):
        pass


def make(monkeypatch, *worlds, skip=(), max_hold=None):
    """One CP per world, saturation 0.5 veh/s; world = {"tt": s from the previous stop line, "q": queue veh,
    "free": free storage veh}, read at each re-plan."""
    monkeypatch.setattr(C, "Driver", FakeDriver)
    monkeypatch.setattr(C, "from_traci", lambda view, pos, todo, gs: [
        CPIn(tt_s=worlds[i]["tt"], queue_veh=worlds[i]["q"], free_veh=worlds[i].get("free", 0), sat_vps=0.5,
             green_since=gs.get(i)) for i in todo])
    cps = [SimpleNamespace(lights=[SimpleNamespace(tls=f"J{i}", approach=[0, 1])]) for i in range(len(worlds))]
    return C.PlannerFixed(cps, [[100.0 * (i + 1)] for i in range(len(worlds))], view=None, skip=skip,
                          max_hold=max_hold)


def test_hold_released_when_ambulance_falls_behind_then_served_again(monkeypatch):
    world = {"tt": 20, "q": 10}
    c = make(monkeypatch, world)
    c.decide(0, 0)                      # clear = 2 + 10/0.5 + 3 = 25 s > 20 s away: green now
    assert c.state == ["serving"] and c.log[-1][:3] == (0, 0, "serve")
    world.update(tt=60, q=0)            # ambulance stuck upstream: green needed at 61 - 5 = 56, 51 with the switch
    c.decide(1, 0)
    assert c.state == ["idle"] and c.log[-1] == (1, 0, "release") and c.green_since == {}
    c.decide(2, 0)                      # still far: not served again
    assert c.state == ["idle"]
    world.update(tt=10)                 # moving again: green due at 50 - 5 = 45, switch 5 s -> serve at 40
    c.decide(40, 0)
    assert c.state == ["serving"] and c.log[-1][:3] == (40, 0, "serve")


def test_hold_kept_while_queue_still_needs_it(monkeypatch):
    world = {"tt": 20, "q": 10}
    c = make(monkeypatch, world)
    c.decide(0, 0)
    world.update(tt=19, q=9)
    c.decide(1, 0)
    assert c.state == ["serving"] and [e[2] for e in c.log] == ["serve"]


def test_hold_ends_after_max_hold_then_cross_street_gets_its_turn(monkeypatch):
    c = make(monkeypatch, {"tt": 20, "q": 10})   # the queue never leaves: the plan wants green now, every time
    c.decide(0, 0)                               # served at 0, green from 0 + 3 s yellow + 2 s all-red = 5
    c.decide(94, 0)
    assert c.state == ["serving"]
    c.decide(95, 0)                              # held MAX_HOLD_S = 90 s
    assert c.state == ["idle"] and c.log[-1] == (95, 0, "release")
    c.decide(124, 0)                             # locked out for RELEASE_S = 30 s
    assert c.state == ["idle"]
    c.decide(125, 0)
    assert c.state == ["serving"]


def test_downstream_hold_kept_by_upstream_green(monkeypatch):
    # CP 1's link holds 4 cars: with CP 0 green from 5, CP 1 must go green by 5 + 30 + 4/0.5 = 43 (38 with the switch)
    c = make(monkeypatch, {"tt": 20, "q": 10}, {"tt": 30, "q": 0, "free": 4})
    c.decide(0, 0)
    c.decide(37, 0)
    assert c.state == ["serving", "idle"]
    c.decide(38, 0)
    assert c.state == ["serving", "serving"]
    c.decide(39, 0)  # judged with CP 0 still green (if CP 0 were red too, CP 1 wouldn't be due until 77: a release)
    assert c.state == ["serving", "serving"] and [e[2] for e in c.log] == ["serve", "serve"]


def test_skipped_cp_never_served(monkeypatch):
    c = make(monkeypatch, {"tt": 20, "q": 10}, {"tt": 5, "q": 10}, skip=[1])
    c.decide(0, 0)
    assert c.state == ["serving", "idle"]


def test_own_max_hold_ends_the_hold_earlier(monkeypatch):
    c = make(monkeypatch, {"tt": 20, "q": 10}, max_hold={0: 30})
    c.decide(0, 0)                               # clear 25 s > 20 s away: green now, from 5
    c.decide(34, 0)
    assert c.state == ["serving"]
    c.decide(35, 0)                              # held 30 s
    assert c.state == ["idle"] and c.log[-1] == (35, 0, "release")


def test_green_budget_used_up_then_never_served_again(monkeypatch):
    world = {"tt": 20, "q": 10}
    c = make(monkeypatch, world, max_hold={0: 30})
    c.decide(0, 0)                               # green from 5
    world.update(tt=60, q=0)                     # ambulance falls behind: released after 15 s of green
    c.decide(20, 0)
    assert c.state == ["idle"] and c.used == {0: 15}
    world.update(tt=20, q=10)                    # due again: served after the 30 s lockout, 15 s left
    c.decide(50, 0)
    assert c.state == ["serving"]                # green from 55
    c.decide(69, 0)
    assert c.state == ["serving"]
    c.decide(70, 0)
    assert c.state == ["idle"] and c.used == {0: 30}
    c.decide(200, 0)                             # budget gone: the queue still wants green, but none is given
    assert c.state == ["idle"]


def make_chain(monkeypatch, *worlds, near_m=None):
    """As make(), with the chain model: a world may give the "room" and "lag" of the link before its CP."""
    c = make(monkeypatch, *worlds)
    monkeypatch.setattr(C, "from_traci", lambda view, pos, todo, gs, chain=False: [
        CPIn(tt_s=worlds[i]["tt"], queue_veh=worlds[i]["q"], free_veh=worlds[i].get("free", 0), sat_vps=0.5,
             green_since=gs.get(i), room_veh=worlds[i].get("room") if chain else None,
             lag_s=worlds[i].get("lag", 0.0)) for i in todo])
    c.chain, c.near_m = True, near_m
    return c


def test_chain_serves_the_next_light_with_the_first_and_keeps_it(monkeypatch):
    # CP 0: 30 cars, 65 s to flush. They do not fit in the 5 cars of room before CP 1, whose queue's tail moves 10 s
    # after its green: CP 1 must be green by CP 0's green + 5 / 0.5 - 10, the same moment
    w0, w1 = {"tt": 71, "q": 30}, {"tt": 20, "q": 0, "room": 5, "lag": 10}
    c = make_chain(monkeypatch, w0, w1)
    c.decide(0, 0)          # CP 0 green due at 71 - 65 = 6, 1 with the 5 s switch
    assert c.state == ["idle", "idle"]
    w0.update(tt=70)
    c.decide(1, 0)
    assert c.state == ["serving", "serving"] and c.chain_held == {1}
    w0.update(tt=69, q=29)
    w1.update(room=40)      # now it fits: on its own CP 1 would not be due before 91 - 5 = 86, a release today
    c.decide(2, 0)
    assert c.state == ["serving", "serving"]  # kept while CP 0 is still discharging into its link
    c.restore(0, 3)         # the ambulance has passed CP 0
    w1.update(tt=120)
    c.decide(4, 0)
    assert c.state == ["done", "idle"] and c.log[-1] == (4, 1, "release")


def test_without_the_chain_model_the_next_light_waits(monkeypatch):
    c = make(monkeypatch, {"tt": 70, "q": 30}, {"tt": 20, "q": 0, "free": 5})
    c.decide(0, 0)          # today's rule: CP 1 by CP 0's green + 20 s of travel + 5 / 0.5 = 35
    assert c.state == ["serving", "idle"] and c.chain_held == set()


def test_near_rule_keeps_the_green_until_the_ambulance_has_passed(monkeypatch):
    c = make_chain(monkeypatch, {"tt": 20, "q": 10}, near_m=50)  # stop line at 100 m; the queue never leaves
    c.decide(0, 0)
    c.decide(95, 0)                              # far: the hold ends after MAX_HOLD_S
    assert c.state == ["idle"]
    c.decide(96, 49)                             # still far, locked out
    assert c.state == ["idle"]
    c.decide(97, 50)                             # within 50 m: served at once, lockout or not
    assert c.state == ["serving"] and c.log[-1][:3] == (97, 0, "serve")
    c.decide(97 + 200, 60)                       # and not given back, however long it takes
    assert c.state == ["serving"]


def test_near_rule_serves_an_idle_light_before_its_planned_green(monkeypatch):
    c = make_chain(monkeypatch, {"tt": 60, "q": 0}, near_m=150)  # planned green at 55, stop line 100 m away
    c.decide(0, 0)
    assert c.state == ["serving"]
    assert make_chain(monkeypatch, {"tt": 60, "q": 0}).near(0, 99) is False  # near_m None: rule off

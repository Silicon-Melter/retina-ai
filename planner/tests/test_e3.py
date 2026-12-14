import math

from sim.e3 import mid_xy, rid, starts, trips, trip_s
from sim.run import CAP
from tests.test_routes import make_grid


def test_trips_seeds_and_departures():
    a = trips(["e1", "e2"], per_start=3, seed=0)
    assert a == trips(["e1", "e2"], per_start=3, seed=0)
    assert [t["start"] for t in a] == ["e1"] * 3 + ["e2"] * 3
    assert [t["seed"] for t in a] == list(range(100, 106))
    assert all(800 <= t["depart"] <= 1400 for t in a)


def test_rid_and_censor():
    tr = {"start": "-12#3", "depart": 1037, "seed": 104}
    assert rid("planner", "mid", tr, "route1") == "planner_mid_104_inc_route1_from-12#3_t1037_fixed"
    assert trip_s({"amb_trip_s": None}, tr) == CAP - 1037 and trip_s({"amb_trip_s": 300.0}, tr) == 300.0


def test_starts_far_apart_and_in_range(tmp_path):
    net = make_grid(tmp_path, "--default.type", "highway.primary")
    goal = net.getEdge("A0B0")
    ss = starts(net, goal, n=4, seed=1, dist_m=(300, 1200), apart_m=250)
    assert len(ss) == 4 and len({e.getID() for e in ss}) == 4
    for e in ss:
        assert 300 <= math.dist(mid_xy(e), mid_xy(goal)) <= 1200
    assert all(math.dist(mid_xy(a), mid_xy(b)) >= 250 for i, a in enumerate(ss) for b in ss[i + 1:])


def test_rid_with_goal():
    tr = {"start": "-12#3", "depart": 1037, "seed": 504, "goal": "99#1"}
    assert rid("planner", "mid", tr, "none") == "planner_mid_504_from-12#3_t1037_to99#1_fixed"


def test_spread_starts_one_per_cell_every_goal(tmp_path):
    from sim.e3 import spread_starts
    net = make_grid(tmp_path, "--default.type", "highway.primary")
    goals = [net.getEdge("A0B0")]
    pairs = spread_starts(net, goals, cells=(2, 2), seed=0, min_route_m=0)
    assert 1 <= len(pairs) <= 4 and all(g is goals[0] for _, g in pairs)
    assert len({e.getID() for e, _ in pairs}) == len(pairs)
    two = [net.getEdge("A0B0"), net.getEdge("B1C1")]
    pairs = spread_starts(net, two, cells=(2, 2), seed=0, min_route_m=0)
    assert {g.getID() for _, g in pairs} == {"A0B0", "B1C1"}  # every goal gets a trip


def test_reach_pairs_every_goal_in_reach(tmp_path):
    from sim.e3 import reach_pairs
    net = make_grid(tmp_path, "--default.type", "highway.primary")
    s = net.getEdge("C2B2")
    goals = [net.getEdge("A0B0"), net.getEdge("B1C1")]
    assert {g.getID() for _, g in reach_pairs(net, [s], goals, reach_m=1e9, min_m=0)} == {"A0B0", "B1C1"}
    assert len(reach_pairs(net, [s], goals, reach_m=1, min_m=0)) == 1  # none in reach: the nearest only

import json
from pathlib import Path

import pytest
import sumolib
import yaml

from planner.netcfg import ROOT, load
from planner.routes import via_names
from sim.demand import BACKGROUND, ROAD_TYPES, background, write
from sim.incident import route_middle, stretch
from sim.run import route_info, run_id


class E:
    def __init__(self, i, length, name="a"):
        self.i, self.length, self.name = i, length, name

    def getID(self):
        return self.i

    def getLength(self):
        return self.length

    def getName(self):
        return self.name


def ids(edges, picked):
    return [edges[i].getID() for i in picked]


def test_stretch_grows_around_the_centre_to_300_m():
    edges = [E(f"e{i}", 100) for i in range(10)]
    assert ids(edges, stretch(edges, 0, 10, 500)) == ["e4", "e5", "e6"]  # the edge at the centre, then each side


def test_stretch_stays_in_range_and_under_max():
    edges = [E("a", 250), E("b", 250), E("c", 100), E("d", 400)]
    assert stretch(edges, 0, 3, 100) == [0, 1]
    assert stretch(edges, 0, 2, 100) == [0, 1]
    assert stretch(edges, 1, 4, 300, min_m=300, max_m=500) == [1, 2]  # 350 m: c is next, d (400) would pass 500
    assert stretch(edges, 0, 3, 100, max_m=400) == [0]  # growing to b would pass the max
    assert stretch([E("x", 600)], 0, 1, 10) == [0]  # one edge over max: taken as is


def test_route_middle_is_the_run_of_the_middle_street():
    edges = [E("a", 100, "A"), E("b", 100, "B"), E("c", 100, "B"), E("d", 100, "B"), E("e", 100, "C"), E("f", 100, "C")]
    assert route_middle(edges) == (1, 4, 300)


def test_via_names_collapses_repeats_and_skips_unnamed():
    edges = [E("a", 1, "A"), E("b", 1, ""), E("c", 1, "A"), E("d", 1, "B"), E("e", 1, "A")]
    assert via_names(edges) == ["A", "B", "A"]


def test_route_info_fields():
    corridor = [E("a", 100), E("b", 100)]
    info = route_info([E("a", 100, "A"), E("x", 100, "X")], corridor)
    assert info == {"edges": ["a", "x"], "length_m": 200, "via": ["A", "X"], "overlap_corridor": 0.5}
    json.dumps(info)


def test_run_id_suffixes():
    assert run_id("planner_fixed", "mid", 0) == "planner_fixed_mid_0"
    assert run_id("planner", "mid", 3, "route1") == "planner_mid_3_inc_route1"
    assert run_id("none", "mid", 1, "a,b", True) == "none_mid_1_noamb_inc_edges"


def test_narrow_demand_has_no_background():
    out = Path(__file__).parent / "x.rou.xml"
    try:
        write(out, ["a"], [], 600, 250)
        assert "<vehicle" not in out.read_text()
    finally:
        out.unlink(missing_ok=True)


def test_background_rates_are_set_for_every_level_and_wide_only():
    assert set(BACKGROUND) == {"low", "mid", "high"}
    assert yaml.safe_load((ROOT / "config/huachiew_wide.yaml").read_text())["background"]
    assert not yaml.safe_load((ROOT / "config/huachiew.yaml").read_text()).get("background")


@pytest.mark.skipif(not (ROOT / "data/net/huachiew_wide.net.xml").exists(), reason="run `python -m net.build` first")
def test_background_trips_start_and_end_on_main_roads(tmp_path):
    _, net_path, _, _ = load(ROOT / "config/huachiew_wide.yaml")
    net = sumolib.net.readNet(str(net_path))
    text = background(net_path, net, 300, tmp_path)  # a dozen trips
    import re
    routes = [r.split() for r in re.findall(r'<route edges="([^"]+)"', text)]
    assert len(routes) >= 10
    for r in routes:
        assert net.getEdge(r[0]).getType() in ROAD_TYPES and net.getEdge(r[-1]).getType() in ROAD_TYPES

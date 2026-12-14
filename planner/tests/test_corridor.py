from pathlib import Path

import pytest
import sumolib
import yaml

from planner.corridor import amb_lane, build, route_from_shape, route_shape

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config/huachiew.yaml").read_text())
NET_PATH = (ROOT / CFG["net"]).resolve()


@pytest.fixture(scope="module")
def net():
    return sumolib.net.readNet(str(NET_PATH), withPrograms=True, withConnections=True)


@pytest.fixture(scope="module")
def edges(net):
    return route_from_shape(net, route_shape(NET_PATH.with_name("huachiew.poi.xml")))


@pytest.fixture(scope="module")
def corridor(net, edges):
    return build(net, edges)


def test_route_from_shape(edges):
    ids = [e.getID() for e in edges]
    assert len(ids) == 45
    assert len(set(ids)) == 45
    assert all(b in a.getOutgoing() for a, b in zip(edges, edges[1:]))
    assert sum(e.getLength() for e in edges) == pytest.approx(2522, abs=5)
    assert ids[0] == "25715087"
    assert ids[-1] == "1059339518#1"


def test_cps(corridor):
    cps, _ = corridor
    assert [[l.tls for l in cp.lights] for cp in cps] == [
        ["GS_cluster_255711898_3568027049"],
        ["cluster_280387603_280387604", "1656024356", "312063278", "1656024367"],
        ["GS_1699503382"],
        ["1699503388"],
        ["GS_255712400"],
    ]
    assert [cp.pos_m for cp in cps] == pytest.approx([419, 985, 1349, 1550, 2442], abs=3)


def test_links(corridor):
    _, links = corridor
    assert len(links) == 6
    assert [l.length_m for l in links] == pytest.approx([419, 566, 319, 201, 893, 80], abs=3)
    assert all(l.storage_veh > 0 for l in links)


def test_lights(corridor):
    cps, _ = corridor
    for cp in cps:
        for light in cp.lights:
            assert light.route
            assert set(light.route) <= set(light.approach)


def test_amb_lane(net, edges):
    for a, b in zip(edges, edges[1:]):
        lane = amb_lane(a, b)
        connecting = {c.getFromLane().getIndex() for c in a.getConnections(b)}
        assert lane in connecting
        assert not any(i > lane for i in connecting)
    assert amb_lane(edges[-1], None) == edges[-1].getLaneNumber() - 1


def test_no_merge(net, edges):
    cps, links = build(net, edges, merge_m=0.0)
    assert len(cps) == 8
    assert len(links) == 9


def test_no_junction_visited_twice():
    # a wiggle in the polyline mapped to a U-turn on stub -899117781#2; the route goes straight on
    net = sumolib.net.readNet(str(NET_PATH), withConnections=True)
    ids = [e.getID() for e in route_from_shape(net, route_shape(NET_PATH.parent / "huachiew.poi.xml"))]
    assert "-899117781#2" not in ids and ids[ids.index("32111769#5") + 1] == "32111769#6"

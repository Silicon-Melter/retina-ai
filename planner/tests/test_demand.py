from pathlib import Path
from xml.etree import ElementTree

import sumolib
import yaml

from planner.corridor import build, route_from_shape, route_shape
from sim.demand import MIX, cross_routes, write

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config/huachiew.yaml").read_text())
NET_PATH = (ROOT / CFG["net"]).resolve()


def test_cross_routes_are_connected_and_off_route():
    net = sumolib.net.readNet(str(NET_PATH), withPrograms=True, withConnections=True)
    edges = route_from_shape(net, route_shape(NET_PATH.parent / "huachiew.poi.xml"))
    cps, _ = build(net, edges)
    routes = cross_routes(net, edges, cps)
    assert len(routes) == 11
    on_route = {e.getID() for e in edges}
    for name, ids, lanes in routes:
        cp = int(name.split("_")[0][2:])
        approach = name.split("_", 1)[1]
        assert approach in ids and approach not in on_route
        assert 1 <= lanes <= net.getEdge(approach).getLaneNumber()
        for a, b in zip(ids, ids[1:]):
            assert net.getEdge(a).getConnections(net.getEdge(b)), f"{name}: {a} -> {b} not connected"
        assert 0 <= cp < len(cps)


def test_written_demand_has_vehicle_mix(tmp_path):
    path = tmp_path / "d.rou.xml"
    write(path, ["a", "b"], [("cp0_x", ["x", "y"], 1)], 600, 250)
    root = ElementTree.parse(path).getroot()
    assert {v.get("id"): v.get("vClass") for v in root.iter("vType")} == {
        "car": "passenger", "motorcycle": "motorcycle", "truck": "truck", "bus": "bus"}
    dist = root.find("vTypeDistribution")
    assert dist.get("id") == "mix" and dist.get("vTypes").split() == list(MIX)
    probs = [float(p) for p in dist.get("probabilities").split()]
    assert probs == list(MIX.values()) and abs(sum(probs) - 1) < 1e-9
    assert {f.get("type") for f in root.iter("flow")} == {"mix"}


def test_has_uturn():
    from sim.demand import has_uturn
    route = lambda ids: ElementTree.fromstring(f'<vehicle><route edges="{ids}"/></vehicle>')  # noqa: E731
    assert has_uturn(route("a -b -b2")) is False and has_uturn(route("a b -b")) and has_uturn(route("-a b -b a"))

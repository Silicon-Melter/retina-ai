from pathlib import Path

import sumolib
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config/huachiew.yaml").read_text())


def test_net_loads():
    net = sumolib.net.readNet(str((ROOT / CFG["net"]).resolve()), withPrograms=True)
    assert net.hasGeoProj() or net.getLocationOffset()
    assert len(net.getTrafficLights()) == 16
    # start is on the road; goal is the hospital building, ~41 m from the nearest road
    for x, y in (CFG["start"], CFG["goal"]):
        assert net.getNeighboringEdges(x, y, 50)

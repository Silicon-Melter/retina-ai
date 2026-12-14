"""Twin server on the real 1654 net (needs `python -m net.build --config config/1654_wide.yaml` and the demand from
`python -m sim.demand --config config/1654_wide.yaml --levels mid`)."""
import math
from pathlib import Path

import pytest
import traci
from fastapi.testclient import TestClient
from sumolib.geomhelper import positionAtShapeOffset

from twin.server import Twin, create_app

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config/1654_wide.yaml"
pytestmark = pytest.mark.skipif(
    not ((ROOT / "data/net/1654_wide.net.xml").exists() and (ROOT / "data/wide_1654/demand/mid.rou.xml").exists()),
    reason="build the 1654 net and demand first")
LANE1 = "1427233544#9_3"


@pytest.fixture(scope="module")
def twin():
    t = Twin(CFG, "mid", seed=0, warmup_s=120)
    t.start()
    yield t
    t.close()


@pytest.fixture
def client(twin):
    with TestClient(create_app(twin, run=False)) as c:
        yield c


def obs(objects=(), view_ok=True, **extra):
    return {"cam": "1654", "ts": "2026-11-22T12:00:00+07:00", "view_ok": view_ok, "objects": list(objects),
            "lanes": [{"lane": "1", "count": 2, "queue": 1, "moto": 0}], **extra}


def point(twin, offset):
    """lat/lon of the point `offset` m along camera lane 1, and the same point in net x, y."""
    x, y = positionAtShapeOffset(twin.net.getLane(LANE1).getShape(), offset)
    lon, lat = twin.net.convertXY2LonLat(x, y)
    return lat, lon, x, y


def obj(twin, offset, cls="car", lane="1"):
    lat, lon, _, _ = point(twin, offset)
    return {"cls": cls, "lat": lat, "lon": lon, "lane": lane}


def clear_zone(twin):
    for v in twin.zone():
        traci.vehicle.remove(v)
    twin.tick()


def gap(twin, offset):
    """Distance (m) from the SUMO vehicle nearest the point at `offset` on lane 1 to that point."""
    _, _, x, y = point(twin, offset)
    return min(math.dist((x, y), traci.vehicle.getPosition(v)) for v in traci.vehicle.getIDList())


def test_extra_keys_are_rejected(client):
    good = obs([{"cls": "car", "lat": 13.79, "lon": 100.53, "lane": None}])
    assert client.post("/observations", json=good).status_code == 200
    assert client.post("/observations", json=obs(extra=1)).status_code == 422
    bad_obj = obs([{"cls": "car", "lat": 13.79, "lon": 100.53, "lane": "1", "id": 7}])
    assert client.post("/observations", json=bad_obj).status_code == 422
    bad_lane = obs()
    bad_lane["lanes"][0]["speed"] = 3
    assert client.post("/observations", json=bad_lane).status_code == 422
    assert client.post("/observations", json=obs([{"cls": "tram", "lat": 1, "lon": 1, "lane": None}])).status_code == 422


def test_only_the_latest_observation_is_kept(client, twin):
    client.post("/observations", json=obs([obj(twin, 150)]))
    client.post("/observations", json={**obs(), "ts": "later"})
    other = {**obs(), "cam": "9999"}
    client.post("/observations", json=other)
    assert twin.obs["1654"][0].ts == "later" and twin.obs["1654"][0].objects == []
    assert set(twin.obs) == {"1654", "9999"}


def test_scene(client, twin):
    sc = client.get("/scene").json()
    assert sc["label"] == "SIMULATION (SUMO)" and len(sc["center"]) == 2
    assert sc["camera"]["cam"] == "1654" and len(sc["camera"]["lanes"]) == 4 and LANE1 in sc["camera"]["lanes"]
    assert len(sc["tls"]) >= 1 and all(len(p) == 2 for t in sc["tls"] for p in t["links"])
    f = sc["roads"]["features"]
    assert f and f[0]["geometry"]["type"] == "LineString"
    assert {"edge", "lane", "width", "bridge"} <= set(f[0]["properties"])
    assert any(x["properties"]["bridge"] for x in f) and not all(x["properties"]["bridge"] for x in f)
    assert sc["junctions"] and all(len(ring) >= 3 and all(len(pt) == 2 for pt in ring) for ring in sc["junctions"])
    lons, lats = ([pt[i] for ring in sc["junctions"] for pt in ring] for i in (0, 1))
    box = [pt for x in f for pt in x["geometry"]["coordinates"]]
    pad = 0.0005  # ~50 m: a junction's outline reaches a little past the lane centre lines at the net's edge
    assert min(p[0] for p in box) - pad <= min(lons) and max(lons) <= max(p[0] for p in box) + pad
    assert min(p[1] for p in box) - pad <= min(lats) and max(lats) <= max(p[1] for p in box) + pad
    assert client.get("/buildings.geojson").status_code in (200, 404)


def test_ws_frame(client, twin):
    twin.tick()
    with client.websocket_connect("/ws") as ws:
        m = ws.receive_json()
    assert set(m) == {"t", "wall", "vehicles", "tls", "camera"}
    assert m["vehicles"] and all(len(r) == 6 for r in m["vehicles"])
    assert {r[1] for r in m["vehicles"]} <= {"car", "motorcycle", "bus", "truck", "ambulance"}
    assert all(len(t) == 2 for t in m["tls"])
    assert set(m["camera"]) == {"view_ok", "lanes", "age_s"}


def test_alignment_adds_moves_and_removes(client, twin):
    clear_zone(twin)
    a, b = obj(twin, 150), obj(twin, 175, "motorcycle")
    client.post("/observations", json=obs([a, b]))
    n0 = len(traci.vehicle.getIDList())
    ok = False
    for _ in range(2):  # the added vehicles are inserted by the step and sit on their points then
        twin.tick()
        ok = gap(twin, 150) < 2 and gap(twin, 175) < 2
        if ok:
            break
    assert ok and len(traci.vehicle.getIDList()) >= n0 + 2
    assert {"obs1", "obs2"} <= set(traci.vehicle.getIDList())

    # the same two cars 3 m further on: matched and moved, nothing added
    n1 = twin.n_added
    client.post("/observations", json=obs([obj(twin, 153), obj(twin, 178, "motorcycle")]))
    twin.tick()
    assert twin.n_added == n1 and gap(twin, 153) < 2 and gap(twin, 178) < 2

    # unmatched in 3 observations in a row: removed
    for i in range(3):
        assert {"obs1", "obs2"} <= set(traci.vehicle.getIDList())
        client.post("/observations", json=obs())
        twin.tick()
    assert not {"obs1", "obs2"} & set(traci.vehicle.getIDList())


def test_view_not_ok_and_null_lane_are_ignored(client, twin):
    clear_zone(twin)
    n = twin.n_added
    client.post("/observations", json=obs([obj(twin, 150)], view_ok=False))
    twin.tick()
    client.post("/observations", json=obs([{**obj(twin, 150), "lane": None}]))
    twin.tick()
    assert twin.n_added == n


def test_object_far_from_its_lane_is_not_added(client, twin):
    clear_zone(twin)
    n = twin.n_added
    far = {**obj(twin, 150), "lat": obj(twin, 150)["lat"] + 0.0005}  # ~55 m north
    client.post("/observations", json=obs([far]))
    twin.tick()
    assert twin.n_added == n


def test_matched_vehicle_takes_the_observed_class(client, twin):
    clear_zone(twin)
    client.post("/observations", json=obs([obj(twin, 150)]))
    twin.tick()  # adds a car at 150 m
    assert traci.vehicle.getTypeID("obs%d" % twin.n_added) == "car"
    vid = f"obs{twin.n_added}"
    client.post("/observations", json=obs([obj(twin, 152, "motorcycle")]))
    twin.tick()
    assert twin.n_added == int(vid[3:]) and traci.vehicle.getTypeID(vid) == "motorcycle"
    with client.websocket_connect("/ws") as ws:
        m = ws.receive_json()
    assert {r[0]: r[1] for r in m["vehicles"]}[vid] == "motorcycle"

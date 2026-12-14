"""A site camera (twin.site): the site file for the edge, and the twin aligned by position inside the calibration's
footprint. The twin part runs on the 1654 net with `camera_lanes` taken out of its config (needs the net and demand
of tests/test_twin_server.py)."""
import math
from pathlib import Path

import numpy as np
import pytest
import traci
import yaml
from sumolib.geomhelper import isWithin, positionAtShapeOffset

from cams import geo
from cams.site_file import site_file
from twin.server import Observation, Twin

ROOT = Path(__file__).resolve().parents[1]
LANE1 = "1427233544#9_3"
needs_net = pytest.mark.skipif(
    not ((ROOT / "data/net/1654_wide.net.xml").exists() and (ROOT / "data/wide_1654/demand/mid.rou.xml").exists()),
    reason="build the 1654 net and demand first")


def test_site_file_holds_the_calibration():
    calib = geo.load(1654)
    doc = site_file(calib, masks=[(1, 2, 3, 4)])
    assert yaml.safe_load(yaml.safe_dump(doc)) == doc  # plain lists and numbers only
    assert set(doc) == {"camera", "frame", "origin", "H", "k1", "far_m", "gap_m", "lanes", "masks"}
    assert np.allclose(doc["H"], geo.homography(calib)) and doc["frame"] == [352, 288]
    assert doc["far_m"] == geo.FAR_M and doc["k1"] == 0.0 and doc["lanes"] == [] and doc["masks"] == [[1, 2, 3, 4]]
    assert all(np.array(doc["H"])[2] @ [*p["px"], 1.0] > 0 for p in calib["points"])  # the edge drops w <= 0


def test_footprint_scales_with_the_frame():
    calib = geo.load(1654)
    H = geo.homography(calib)
    ring = geo.footprint(H, calib["origin"], far_m=80.0)
    assert len(ring) > 10
    assert all(math.hypot(*geo.latlon_to_m(calib["origin"], lat, lon)) <= 80.0 + 1e-6 for lat, lon in ring)
    big = geo.footprint(H @ np.diag([0.25, 0.25, 1.0]), calib["origin"], frame=(1408, 1152), far_m=80.0)
    assert np.allclose(big, ring, atol=1e-7)  # the same view at 4x the pixels covers the same ground


def site_cfg(tmp_path, camera):
    cfg = yaml.safe_load((ROOT / "config/1654_wide.yaml").read_text())
    del cfg["camera_lanes"]
    cfg["camera"] = camera
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@needs_net
def test_uncalibrated_site_has_no_zone(tmp_path):
    t = Twin(site_cfg(tmp_path, 9999))  # no calib/9999.yaml
    assert t.area is None and t.cam_lanes == {} and t.zone() == {}
    t.align(Observation(cam="9999", ts="t", view_ok=True, lanes=[],
                        objects=[{"cls": "car", "lat": 13.7919, "lon": 100.5378, "lane": None}]))  # nothing to do
    assert "footprint" not in t.scene()["camera"]


@needs_net
def test_site_alignment(tmp_path):
    t = Twin(site_cfg(tmp_path, 1654), "mid", seed=0, warmup_s=120)
    assert t.area and LANE1 in t.cam_lanes and all(k == v for k, v in t.cam_lanes.items())
    assert not any(k.startswith(":") is False and t.net.getLane(k).getEdge().getParam("bridge", "no") != "no"
                   for k in t.cam_lanes)
    shape, length = t.net.getLane(LANE1).getShape(), t.net.getLane(LANE1).getLength()
    offs = [o for o in np.arange(length - 5, 0, -12.0) if isWithin(positionAtShapeOffset(shape, o), t.area)][:3]
    assert len(offs) == 3
    pts = [positionAtShapeOffset(shape, o) for o in offs]
    objs = []
    for i, (x, y) in enumerate(pts):  # 1 m beside the centre line, as a calibration a little off would put them
        lon, lat = t.net.convertXY2LonLat(x + 0.7, y + 0.7)
        objs.append({"cls": ("car", "motorcycle", "bus")[i], "lat": lat, "lon": lon, "lane": None})
    t.start()

    def near():
        pos = [traci.vehicle.getPosition(v) for v in traci.vehicle.getIDList()]
        return all(min(math.dist(q, p) for p in pos) <= 2.0 for q in pts)  # on the centre line, by the observed point

    try:
        for v in t.zone():
            traci.vehicle.remove(v)
        t.tick()
        t.post(Observation(cam="1654", ts="t", view_ok=True, objects=objs, lanes=[]))
        for _ in range(2):  # the added vehicles are inserted by the step and sit on their points then
            t.tick()
            if near():
                break
        assert near() and t.n_added == 3
        t.post(Observation(cam="1654", ts="t", view_ok=True, objects=objs, lanes=[]))
        t.tick()  # the same objects again: matched and put back, none added
        assert near() and t.n_added == 3 and len(t.zone()) >= 3
        cam = t.camera()
        assert cam["objects"] == {"car": 1, "motorcycle": 1, "bus": 1, "truck": 0} and cam["lanes"] == []
        sc = t.scene()["camera"]
        assert len(sc["footprint"]) > 10 and LANE1 in sc["lanes"]
        for _ in range(3):  # the camera stops seeing them: after MISS_N empty observations they are gone
            t.post(Observation(cam="1654", ts="t", view_ok=True, objects=[], lanes=[]))
            t.tick()
        assert not {"obs1", "obs2", "obs3"} & set(traci.vehicle.getIDList())
    finally:
        t.close()


@needs_net
def test_observed_only_site(tmp_path):
    """observed_only: no background traffic; only the observed vehicles exist, and one that drives out of the footprint
    is removed. Every received observation is logged."""
    cfg = site_cfg(tmp_path, 1654)
    cfg.write_text(cfg.read_text() + "observed_only: true\n")
    t = Twin(cfg, "mid", seed=0, obs_log=tmp_path / "obs")
    shape, length = t.net.getLane(LANE1).getShape(), t.net.getLane(LANE1).getLength()
    off = next(o for o in np.arange(length - 5, 0, -12.0) if isWithin(positionAtShapeOffset(shape, o), t.area))
    lon, lat = t.net.convertXY2LonLat(*positionAtShapeOffset(shape, off))
    obs = Observation(cam="1654", ts="t", view_ok=True, lanes=[], objects=[{"cls": "car", "lat": lat, "lon": lon, "lane": None}])
    t.start()
    try:
        assert t.scene()["observed_only"] and traci.vehicle.getIDCount() == 0  # nothing but what the camera sees
        t.post(obs)
        t.tick(), t.tick()
        assert traci.vehicle.getIDList() == ("obs1",)
        for _ in range(120):  # unobserved from now on: it is dropped after MISS_N misses or on leaving the footprint
            t.post(Observation(cam="1654", ts="t", view_ok=True, lanes=[], objects=[]))
            t.tick()
        assert traci.vehicle.getIDCount() == 0
        far = next(e for e in t.net.getEdges() if e.allows("passenger") and not isWithin(e.getShape()[0], t.area)
                   and math.dist(e.getShape()[0], t.area[0]) > 500)
        traci.route.add("r_far", [far.getID()])
        traci.vehicle.add("far2", "r_far", typeID="car", depart="now")  # outside the footprint: removed at once
        t.tick(), t.tick()
        assert "far2" not in traci.vehicle.getIDList()
    finally:
        t.close()
    assert len((tmp_path / "obs").glob("*.jsonl").__next__().read_text().splitlines()) == 121


LENS_FIXTURE = [261.7218, 491.2848]  # geo.undistort([300, 478], (1280, 720), -0.32)


def test_lens_term():
    """k1 straightens the camera's pixels before the plane mapping; the fixture is the same in perception
    tests/test_observe_site.py, whose SiteGround applies the same formula on the edge."""
    frame = (1280, 720)
    assert geo.undistort([640, 360], frame, -0.32) == pytest.approx([640, 360])
    assert geo.undistort([300, 478], frame, -0.32) == pytest.approx(LENS_FIXTURE, abs=1e-3)
    pts = np.array([[300.0, 478.0], [640, 360], [1200, 700]])
    assert geo.distort(geo.undistort(pts, frame, -0.32), frame, -0.32) == pytest.approx(pts, abs=1e-6)
    assert geo.undistort(pts, frame, None) is not None and (geo.undistort(pts, frame, 0) == pts).all()
    calib = {"camera": 9001, "frame": [1280, 720], "origin": [13.7285, 100.778], "k1": -0.32, "points": [
        {"px": geo.distort(p, frame, -0.32).tolist(), "latlon": list(geo.m_to_latlon([13.7285, 100.778], x, y))}
        for p, (x, y) in zip([[200, 700], [1100, 690], [900, 420], [300, 430]], [(-8, 10), (8, 10), (6, 40), (-9, 40)])]}
    H = geo.homography(calib)  # exact through the four straightened points
    lat, lon = geo.image_to_latlon(calib, H, *calib["points"][2]["px"])
    assert geo.latlon_to_m(calib["origin"], lat, lon) == pytest.approx((6, 40), abs=0.01)
    u, v = geo.latlon_to_image(calib, H, [lat], [lon])
    assert (u[0], v[0]) == pytest.approx(calib["points"][2]["px"], abs=0.01)
    assert site_file(calib)["k1"] == -0.32 and site_file({**calib, "k1": None})["k1"] == 0.0


@needs_net
def test_fast_observed_only_twin(tmp_path):
    """--hz 10: SUMO steps of 0.1 s, one alignment a tick, a vehicle gone after a second without a match."""
    cfg = site_cfg(tmp_path, 1654)
    with pytest.raises(ValueError):
        Twin(cfg, hz=10)  # background traffic runs on 1 s steps
    cfg.write_text(cfg.read_text() + "observed_only: true\n")
    t = Twin(cfg, hz=10)
    assert t.miss_n == 10
    shape, length = t.net.getLane(LANE1).getShape(), t.net.getLane(LANE1).getLength()
    offs = [o for o in np.arange(length - 5, 0, -1.0) if isWithin(positionAtShapeOffset(shape, o), t.area)][:30]
    t.start()
    try:
        t0 = traci.simulation.getTime()
        for i, off in enumerate(offs):  # an object moving 1 m back along the lane per tick
            lon, lat = t.net.convertXY2LonLat(*positionAtShapeOffset(shape, off))
            t.post(Observation(cam="1654", ts="t", view_ok=True, lanes=[], objects=[{"cls": "car", "lat": lat, "lon": lon, "lane": None}]))
            t.tick()
            if i >= 3:  # inserted by then: the one vehicle sits on the observed point of the tick before
                assert traci.vehicle.getIDCount() == 1 and t.n_added == 1
        assert traci.simulation.getTime() - t0 == pytest.approx(3.0)
        x, y = traci.vehicle.getPosition("obs1")
        assert math.dist((x, y), positionAtShapeOffset(shape, offs[-1])) < 2.0
        for _ in range(11):
            t.post(Observation(cam="1654", ts="t", view_ok=True, lanes=[], objects=[]))
            t.tick()
        assert traci.vehicle.getIDCount() == 0
    finally:
        t.close()

from pathlib import Path
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest
import yaml

from cams import calib_ui, geo

# Satellite crops (data/sat/*.json, *.png) are not in the repository (imagery terms); make them with
# map/scripts/fetch_sat.py to run these tests.
_SAT = Path(__file__).resolve().parents[1] / "data" / "sat"
pytestmark = pytest.mark.skipif(not all((_SAT / f"{c}.json").exists() for c in (1506, 1768)),
                                reason="needs data/sat satellite crops (not in the repo)")



@pytest.fixture(scope="module")
def base():
    srv = calib_ui.make_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def get(url):
    return json.load(urllib.request.urlopen(url))


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


SAT_1654 = {"zoom": 19, "x0": 104591673, "y0": 61916060, "width": 828, "height": 828, "center": [13.79192, 100.53784],
            "m_per_px": 0.28997339421620033}


@pytest.fixture
def data_1654(tmp_path, monkeypatch):
    """1654's prepared files (cams.prepare_1654) as tiny stand-ins under tmp, so the tests need no data/."""
    d = tmp_path / "data"
    for sub in ("sat", "calib_frames", "det/1654_viewB"):
        (d / sub).mkdir(parents=True)
    (d / "sat/1654.json").write_text(json.dumps(SAT_1654))
    (d / "sat/1654.png").write_bytes(b"\x89PNG fake")
    (d / "calib_frames/1654_0900.jpg").write_bytes(b"\xff\xd8 fake")
    pd.DataFrame({"x1": [100.0, 150.0], "x2": [120.0, 170.0], "y2": [200.0, 250.0]}).to_parquet(d / "det/1654_viewB/1654.parquet")
    monkeypatch.setattr(calib_ui, "ROOT", tmp_path)
    monkeypatch.setitem(calib_ui.DET_DIRS, 1654, d / "det/1654_viewB")
    return tmp_path


def test_cams(base, data_1654):
    cams = get(base + "/api/cams")
    assert geo.UI_CAMS == [*geo.CAMS, 1654, *geo.SITE_CAMS]
    assert [c["id"] for c in cams] == [*geo.CAMS, 1654]  # a site camera is listed once its satellite crop exists
    assert geo.CAMS == [1768] and cams[1]["label"] == "showcase (view B)"


@pytest.mark.skipif(not calib_ui.NET_1654.exists(), reason="needs ../map/sumo/1654.net.xml")
def test_1654_lanes_use_its_own_net(base, data_1654):
    lanes = get(base + "/api/lanes/1654")
    lat0, lon0 = SAT_1654["center"]
    assert len(lanes) > 4 and any(l["name"] for l in lanes)
    for l in lanes:
        assert not l["id"].startswith(":")
        for lat, lon in l["latlon"]:
            assert abs(lat - lat0) < 0.003 and abs(lon - lon0) < 0.003
    assert get(base + "/api/pois/1654") == []  # data/osm/pois_raw.json covers Hua Chiew only


def test_1654_calib_frame_heat_save(base, data_1654, monkeypatch):
    monkeypatch.setattr(calib_ui, "CALIB_DIR", data_1654 / "calib")  # no calib/1654.yaml yet: the default; save lands in tmp
    c = get(base + "/api/calib/1654")
    assert c["origin"] == SAT_1654["center"] and c["sat_meta"]["zoom"] == 19 and c["points"] == [] and not c["reviewed"]
    assert c["frame_ref"] == "data/calib_frames/1654_0900.jpg"
    assert urllib.request.urlopen(base + "/frame/1654").read()[:2] == b"\xff\xd8"
    assert urllib.request.urlopen(base + "/sat/1654").read()[:4] == b"\x89PNG"
    assert urllib.request.urlopen(base + "/heat/1654").read()[:4] == b"\x89PNG"
    del c["sat_meta"]
    assert post(base + "/api/save/1654", {**c, "reviewed": True}) == {"ok": True}
    assert yaml.safe_load((data_1654 / "calib/1654.yaml").read_text())["reviewed"] is True
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base + "/api/save/1654", {**c, "camera": 1768})
    assert e.value.code == 400


def test_lanes_near_origin(base):
    lanes = get(base + "/api/lanes/1768")
    lat0, lon0 = calib_ui._meta(1768)["center"]
    assert lanes
    for l in lanes:
        assert not l["id"].startswith(":")
        for lat, lon in l["latlon"]:
            assert abs(lat - lat0) < 0.003 and abs(lon - lon0) < 0.003


def test_fit(base):
    origin = calib_ui._meta(1768)["center"]
    px = [[50, 250], [300, 250], [100, 120], [250, 120]]
    ll = [[float(a), float(b)] for a, b in (geo.m_to_latlon(origin, x, y) for x, y in [[-10, 5], [10, 5], [-8, 40], [8, 40]])]
    pts = [{"px": p, "latlon": q} for p, q in zip(px, ll)]
    assert post(base + "/api/fit/1768", {"points": pts[:3]})["ok"] is False
    r = post(base + "/api/fit/1768", {"points": pts})
    assert r["ok"] and len(r["loo_m"]) == 4 and isinstance(r["lanes_px"], dict) and r["grid_px"]


def test_save(base, tmp_path, monkeypatch):
    monkeypatch.setattr(calib_ui, "CALIB_DIR", tmp_path)
    c = {**calib_ui.default_calib(1768), "reviewed": True, "points": [{"px": [1, 2], "latlon": [13.7, 100.5], "note": "x"}]}
    assert post(base + "/api/save/1768", c) == {"ok": True}
    assert yaml.safe_load((tmp_path / "1768.yaml").read_text())["reviewed"] is True
    assert get(base + "/api/calib/1768")["points"][0]["note"] == "x"
    for bad in ({**c, "points": [{"px": [1, 2]}]}, {**c, "camera": 1506}):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/save/1768", bad)
        assert e.value.code == 400


def test_fit_oriented_keeps_ground_in_front():
    # either sign of H maps image -> ground the same; the inverse must still put ground points in front (not nan)
    from cams import geo
    origin = [13.75676, 100.50648]
    px = [[50, 250], [300, 250], [100, 120], [250, 120], [176, 180]]
    m = [[-10, 5], [10, 5], [-8, 40], [8, 40], [0, 15]]
    pts = [{"px": p, "latlon": list(map(float, geo.m_to_latlon(origin, *xy)))} for p, xy in zip(px, m)]
    calib = {"origin": origin, "points": pts}
    H = geo.homography(calib)
    for Hs in (H, -H):
        assert geo.fit_oriented(pts, origin)[2] @ [176, 180, 1] > 0
    lat, lon = geo.image_to_latlon(calib, H, 176.0, 180.0)
    u, v = geo.latlon_to_image(calib, H, lat, lon)
    assert abs(u - 176) < 1e-6 and abs(v - 180) < 1e-6


def test_footprint_in_front_of_camera(base):
    # camera looking north: the frame's bottom row lands near the origin, its far edge further north
    origin = calib_ui._meta(1768)["center"]
    px = [[50, 250], [300, 250], [100, 120], [250, 120], [176, 180]]
    m = [[-10, 5], [10, 5], [-8, 40], [8, 40], [0, 15]]
    ll = [[float(a), float(b)] for a, b in (geo.m_to_latlon(origin, x, y) for x, y in m)]
    r = post(base + "/api/fit/1768", {"points": [{"px": p, "latlon": q} for p, q in zip(px, ll)]})
    ring = r["footprint"]
    assert len(ring) > 4
    north = [geo.latlon_to_m(origin, a, b)[1] for a, b in ring]
    assert -3 < min(north) < 5 and max(north) > 40  # bottom row ~1 m south of the 5 m row, far edge well north


def test_pose_homography_and_fit():
    origin = [13.75, 100.5]
    pose = {"x": 3.0, "y": -4.0, "h": 9.0, "yaw": 120.0, "pitch": 25.0, "roll": 2.0, "f": 300.0}
    H = geo.pose_homography(pose)
    # optical axis: the image centre lands straight ahead, at h / tan(pitch) from the camera along the heading
    x, y = geo.apply(H, [176.0], [144.0])
    d = 9.0 / np.tan(np.radians(25.0))
    assert np.allclose([x[0], y[0]], [3 + d * np.sin(np.radians(120)), -4 + d * np.cos(np.radians(120))], atol=0.05)
    # pixels -> ground -> fit_pose from a rough start recovers the pose
    u, v = np.meshgrid([40.0, 176.0, 310.0], [160.0, 220.0, 280.0])
    gx, gy = geo.apply(H, u.ravel(), v.ravel())
    pts = [{"px": [a, b], "latlon": [float(la), float(lo)]}
           for a, b, la, lo in zip(u.ravel(), v.ravel(), *geo.m_to_latlon(origin, gx, gy))]
    got = geo.fit_pose(pts, origin, {**pose, "x": 0, "y": 0, "h": 12, "yaw": 100, "pitch": 35, "roll": 0, "f": 400})
    for k in pose:
        assert abs(got[k] - pose[k]) < 0.05 * max(1, abs(pose[k])), k
    assert abs(got["aspect"] - 1.0) < 0.01  # absent means square pixels


def test_pose_aspect():
    origin = [13.75, 100.5]
    pose = {"x": -2.0, "y": 3.0, "h": 8.0, "yaw": 300.0, "pitch": 20.0, "roll": -1.0, "f": 280.0}
    assert np.allclose(geo.pose_homography(pose), geo.pose_homography({**pose, "aspect": 1.0}))
    wide = {**pose, "aspect": 1.3}
    u, v = np.meshgrid([30.0, 120.0, 230.0, 330.0], [150.0, 200.0, 250.0, 285.0])
    gx, gy = geo.apply(geo.pose_homography(wide), u.ravel(), v.ravel())
    pts = [{"px": [a, b], "latlon": [float(la), float(lo)]}
           for a, b, la, lo in zip(u.ravel(), v.ravel(), *geo.m_to_latlon(origin, gx, gy))]
    got = geo.fit_pose(pts, origin, {**pose, "x": 0, "y": 0, "h": 10, "yaw": 290, "pitch": 25, "f": 320})
    assert abs(got["aspect"] - 1.3) < 0.02 and abs(got["h"] - 8.0) < 0.3


def test_pose_fit_heat_pois(base):
    origin = calib_ui._meta(1768)["center"]
    pose = {"x": 0, "y": 0, "h": 10, "yaw": 90, "pitch": 30, "roll": 0, "f": 300}
    r = post(base + "/api/fit/1768", {"points": [], "pose": pose, "origin": origin})
    assert r["ok"] and len(r["footprint"]) > 4 and len(r["H"]) == 3
    east = [geo.latlon_to_m(origin, a, b)[0] for a, b in r["footprint"]]
    assert min(east) > 0  # looking east: the whole view is east of the camera
    assert post(base + "/api/fitpose/1768", {"points": [], "pose": pose, "origin": origin})["ok"] is False
    assert urllib.request.urlopen(base + "/heat/1768").read()[:4] == b"\x89PNG"
    assert isinstance(get(base + "/api/pois/1768"), list)
    assert all("name" in l for l in get(base + "/api/lanes/1768"))


def _line(origin, px, m, note=""):
    ll = [[float(a), float(b)] for a, b in (geo.m_to_latlon(origin, x, y) for x, y in m)]
    return {"px": px, "latlon": ll, "note": note}


def test_fit_with_lines(base):
    origin = calib_ui._meta(1768)["center"]
    lines = [_line(origin, [[50, 250], [100, 120]], [[-10, 5], [-8, 40]]),  # along the road, left kerb
             _line(origin, [[300, 250], [250, 120]], [[10, 5], [8, 40]]),  # along the road, right kerb
             _line(origin, [[60, 250], [290, 250]], [[-9, 5], [9, 5]]),  # across: stop line
             _line(origin, [[110, 120], [240, 120]], [[-7, 40], [7, 40]])]  # across: far crosswalk edge
    r = post(base + "/api/fit/1768", {"points": [], "lines": lines})
    assert r["ok"] and len(r["line_err_m"]) == 4 and all(e < 1.5 for e in r["line_err_m"])
    assert r["err_m"] == [] and r["loo_m"] == [] and r["line_loo_m"] == [None] * 4 and r["mean_loo_m"] is None
    assert r["grid_px"] and len(r["H"]) == 3
    r = post(base + "/api/fit/1768", {"points": [{"px": [176, 180], "latlon": lines[0]["latlon"][0]}], "lines": lines})
    assert r["ok"] and len(r["err_m"]) == 1 and len(r["line_loo_m"]) == 4 and r["mean_loo_m"] is not None
    r = post(base + "/api/fit/1768", {"points": [], "lines": lines[:2] + [lines[0], lines[1]]})
    assert r["ok"] is False and "across" in r["reason"]
    r = post(base + "/api/fit/1768", {"points": [], "lines": []})
    assert r["ok"] is False and r["reason"].startswith("need at least 4 points")


def test_fit_without_lines_keeps_line_keys(base):
    origin = calib_ui._meta(1768)["center"]
    px = [[50, 250], [300, 250], [100, 120], [250, 120]]
    ll = [[float(a), float(b)] for a, b in (geo.m_to_latlon(origin, x, y) for x, y in [[-10, 5], [10, 5], [-8, 40], [8, 40]])]
    r = post(base + "/api/fit/1768", {"points": [{"px": p, "latlon": q} for p, q in zip(px, ll)]})
    assert r["ok"] and r["line_err_m"] == [] and r["line_loo_m"] == []


def test_validate_lines(base, tmp_path, monkeypatch):
    monkeypatch.setattr(calib_ui, "CALIB_DIR", tmp_path)
    c = {**calib_ui.default_calib(1768), "points": []}
    good = {"px": [[1, 2], [3, 4]], "latlon": [[13.7, 100.5], [13.71, 100.5]], "note": "kerb"}
    assert post(base + "/api/save/1768", {**c, "lines": [good]}) == {"ok": True}
    assert get(base + "/api/calib/1768")["lines"] == [good]  # save/load round trip keeps lines
    assert calib_ui.validate(1768, {**c, "lines": [{**good, "px": [[1, 2]]}]}) == "line 0: px must be at least 2 [number, number] pairs"
    for bad in ({**good, "px": [[1, 2]]}, {**good, "latlon": [[1, "a"], [2, 3]]}, {"px": good["px"]}):
        with pytest.raises(urllib.error.HTTPError) as e:
            post(base + "/api/save/1768", {**c, "lines": [bad]})
        assert e.value.code == 400
    assert calib_ui.validate(1768, {**c, "lines": "x"}) == "lines must be a list"

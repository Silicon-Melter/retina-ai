"""Site files (a lane file with `origin`): positions from the file's own matrix, no lanes and no other repo."""
import math

import numpy as np
import pytest

from perception.observe import SiteGround, geo, observation

# a camera 1280x720 whose horizon is row 300: x = 5 (u - 640) / (v - 300) m east, y = 6000 / (v - 300) m north
CFG = {"camera": 9001, "frame": [1280, 720], "origin": [13.7285, 100.778], "far_m": 100.0, "gap_m": 5, "lanes": [],
       "H": np.array([[5.0, 0, -3200.0], [0, 0, 6000.0], [0, 1.0, -300.0]]), "masks": [[0, 600, 100, 720]]}
TS = "2026-12-07T10:00:00.000+07:00"


def box_at(u, v, cls="car"):  # a box whose bottom-centre is (u, v)
    return (cls, 0.9, u - 20, v - 30, u + 20, v)


def test_position_from_the_site_matrix():
    lat, lon = SiteGround(CFG).latlon(box_at(840, 500), (0, 0))  # 5 m east, 30 m north
    assert lat == pytest.approx(13.7285 + math.degrees(30 / 6378137.0), abs=1e-5)
    assert lon == pytest.approx(100.778 + math.degrees(5 / (6378137.0 * math.cos(math.radians(13.7285)))), abs=1e-5)


def test_horizon_and_far_limit():
    g = SiteGround(CFG)
    assert g.latlon(box_at(640, 250), (0, 0)) is None  # above the horizon
    assert g.latlon(box_at(640, 300), (0, 0)) is None  # on it
    assert g.latlon(box_at(640, 355), (0, 0)) is None  # 109 m away
    assert g.latlon(box_at(640, 365), (0, 0)) is not None  # 92 m


def test_observation_without_lanes():
    dets = [box_at(840, 500), box_at(640, 250), box_at(50, 700, "motorcycle"), box_at(600, 650, "bus")]
    obs = observation("9001", TS, (0.0, 0.0), dets, [], SiteGround(CFG), CFG)
    assert set(obs) == {"cam", "ts", "view_ok", "objects", "lanes"} and obs["lanes"] == [] and obs["view_ok"]
    assert [o["cls"] for o in obs["objects"]] == ["car", "bus"]  # above the horizon and masked ones dropped
    assert all(set(o) == {"cls", "lat", "lon", "lane"} and o["lane"] is None for o in obs["objects"])


@pytest.mark.skipif(geo is None, reason="needs planner next to this repo")
def test_same_positions_as_the_planner_calibration():
    calib = geo.load(1654)
    H = geo.homography(calib)
    g = SiteGround({"H": H, "origin": calib["origin"], "far_m": 150.0})
    for u, v in [(120, 270), (200, 220), (230, 160)]:
        lat, lon = geo.image_to_latlon(calib, H, u, v)
        assert g.latlon(box_at(u, v), (0, 0)) == pytest.approx((float(lat), float(lon)), abs=1.1e-5)


def test_lens_term():
    """`k1` in the site file: the pixel is straightened first (same fixture as planner tests/test_site.py)."""
    g = SiteGround({**CFG, "k1": -0.32})
    u, v = 261.7218, 491.2848  # planner geo.undistort([300, 478], (1280, 720), -0.32)
    plain = SiteGround(CFG)
    assert g.latlon(box_at(300, 478), (0, 0)) == plain.latlon(box_at(u, v), (0, 0))
    assert g.latlon(box_at(640, 360), (0, 0)) == plain.latlon(box_at(640, 360), (0, 0))  # the centre does not move
    assert SiteGround({**CFG, "k1": 0.0}).latlon(box_at(300, 478), (0, 0)) == plain.latlon(box_at(300, 478), (0, 0))

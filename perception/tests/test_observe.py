import importlib.util
import json
import pytest
from pathlib import Path

import numpy as np

from perception import lanes
from perception.observe import MIN_V, Ground, geo, observation
from perception.queue import LaneState

spec = importlib.util.spec_from_file_location("showcase_1654", Path(__file__).resolve().parents[1] / "scripts" / "showcase_1654.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

CFG = lanes.load("1654")
CO = (1.5, -2.0)  # stand-in for the calibration frame's offset from the reference


class StubView:
    def offset(self, img):
        return CO


GROUND = Ground(1654, StubView())
TS = "2026-10-19T17:20:00.409+07:00"
STATES = [LaneState(lane_id=l.id, count=3, queue_len=2, motorcycles=1, blocked=False, ts=TS) for l in CFG["lanes"]]
OBS_KEYS = {"cam", "ts", "view_ok", "objects", "lanes"}
OBJ_KEYS = {"cls", "lat", "lon", "lane"}
LANE_KEYS = {"lane", "count", "queue", "moto"}


def box_at(u, v):  # a box whose bottom-centre is (u, v)
    return ("car", 0.9, u - 8, v - 12, u + 8, v)


def test_schema_exact():
    mid = CFG["lanes"][0].stop_line.mean(0)
    dets = [box_at(*mid), box_at(10, 20), box_at(200, 150)]  # in lane, above MIN_V, in lane far up
    obs = observation("1654", TS, (0, 0), dets, STATES, GROUND, CFG)
    assert set(obs) == OBS_KEYS
    assert obs["view_ok"] is True and obs["cam"] == "1654" and obs["ts"] == TS
    assert len(obs["objects"]) == 2 and obs["objects"][0]["lane"] == CFG["lanes"][0].id
    assert all(set(o) == OBJ_KEYS for o in obs["objects"])
    assert len(obs["lanes"]) == len(CFG["lanes"]) and all(set(l) == LANE_KEYS for l in obs["lanes"])
    assert obs["lanes"][0] == {"lane": CFG["lanes"][0].id, "count": 3, "queue": 2, "moto": 1}
    json.dumps(obs)


def test_lane_null_outside_lanes():
    obs = observation("1654", TS, (0, 0), [box_at(20, 250)], STATES, GROUND, CFG)
    assert obs["objects"][0]["lane"] is None


def test_view_off_gives_empty_lists():
    obs = observation("1654", TS, None, [box_at(170, 220)], STATES, GROUND, CFG)
    assert obs == {"cam": "1654", "ts": TS, "view_ok": False, "objects": [], "lanes": []}


def test_lane_follows_view_offset():  # the lane test is done in reference coordinates
    mid = CFG["lanes"][1].stop_line.mean(0)
    off = (-2.0, -9.5)
    obs = observation("1654", TS, off, [box_at(mid[0] + off[0], mid[1] + off[1])], STATES, GROUND, CFG)
    assert obs["objects"][0]["lane"] == CFG["lanes"][1].id


@pytest.mark.skipif(not (Path(sc.PLANNER) / GROUND.calib["satellite"]).exists(), reason="needs the satellite crop (not in the repo)")
def test_latlon_matches_showcase_sat_chain():
    calib, H = GROUND.calib, GROUND.H
    meta = json.loads((Path(sc.PLANNER) / calib["satellite"]).read_text())
    for lane in CFG["lanes"]:
        mid = lane.stop_line.mean(0)
        for off in [(0.0, 0.0), (-2.0, -9.5)]:
            lat, lon = GROUND.latlon(box_at(mid[0] + off[0], mid[1] + off[1]), off)
            x, y = sc.sat_xy(calib, H, meta, mid[0] + CO[0], mid[1] + CO[1])  # showcase: reference px + co
            lat2, lon2 = geo.sat_to_latlon(meta, x, y)
            e, n = geo.latlon_to_m((lat, lon), lat2, lon2)
            assert np.hypot(e, n) < 3, (lane.id, off, np.hypot(e, n))


def test_latlon_none_above_min_v():
    assert GROUND.latlon(box_at(200, MIN_V - 1), (0, 0)) is None
    assert GROUND.latlon(box_at(200, MIN_V + 1), (0, 0)) is not None
    assert GROUND.latlon(box_at(200, MIN_V - 1 - 9.5), (0, -9.5)) is None  # reference v (frame v + 9.5), not frame v
    assert GROUND.latlon(box_at(200, MIN_V - 1), (0, -9.5)) is not None


def test_rounded_to_5_decimals():
    obs = observation("1654", TS, (0.3, -0.7), [box_at(173.37, 221.91)], STATES, GROUND, CFG)
    o = obs["objects"][0]
    assert o["lat"] == round(o["lat"], 5) and o["lon"] == round(o["lon"], 5)
    assert len(f"{o['lat']:.10f}".rstrip("0").split(".")[1]) <= 5

"""H3b checks: hub/trafficmap.py turns camera detections into a congestion level per road segment, and
GET /api/trafficmap serves it on the ingest socket.

A synthetic camera and road network sit in a tmp TRAFFICMAP_DIR (camera 9001: an east-west road with 2 lanes heading
west, a north-south road with 1 lane heading south, a road behind the camera, a wiggly road drawn with 61 points;
camera 9002: one east-west lane). The real hub/cams/1768 files are used for the parity checks. Positions are in metres
east and north of the camera's origin and `pixel()` finds the pixel that projects there, so the tests don't depend on
what the camera's H looks like.
"""
import json
import math
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import AUTH, INGEST, METHODS, rows

ROOT = Path(__file__).resolve().parent.parent
R = 6378137.0
ORIGIN = (13.75, 100.5)
H = [[0.5, 0.0, -88.0], [0.0, -0.25, 72.0], [0.0, 0.01, -0.4]]  # pixel -> metres; the horizon is at v = 40
EW_Y, EW_END = (10.0, 13.5), -15.0  # the two lanes of the east-west road; their downstream end, 30 m from their start
T0 = 1793431200.0  # 2026-10-31T14:20:00+07:00


# --- the synthetic world --------------------------------------------------------------------------------------------

def det(M):
    (a, b, c), (d, e, f), (g, h, i) = M
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def inverse(M):
    (a, b, c), (d, e, f), (g, h, i) = M
    k = det(M)
    return [[(e * i - f * h) / k, (c * h - b * i) / k, (b * f - c * e) / k],
            [(f * g - d * i) / k, (a * i - c * g) / k, (c * d - a * f) / k],
            [(d * h - e * g) / k, (b * g - a * h) / k, (a * e - b * d) / k]]


def pixel(x, y, matrix=None):
    """The pixel (u, v) whose ground point is x, y metres east and north of the origin."""
    p = [row[0] * x + row[1] * y + row[2] for row in inverse(matrix or H)]
    return p[0] / p[2], p[1] / p[2]


def lonlat(origin, x, y):
    lat = origin[0] + math.degrees(y / R)
    lon = origin[1] + math.degrees(x / (R * math.cos(math.radians(origin[0]))))
    return [round(lon, 6), round(lat, 6)]


def latlon5(origin, x, y):
    """The [lat, lon] pair the API gives for a point of the world: the file's 6 decimals, rounded to 5."""
    lon, lat = lonlat(origin, x, y)
    return [round(lat, 5), round(lon, 5)]


def path(a, b, step=2.0):
    n = math.ceil(math.dist(a, b) / step)
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]


CAMERAS = {"9001": ("Test camera", ORIGIN), "9002": ("Second camera", (13.76, 100.51))}
EW0, EW1 = path((15, 10), (-15, 10)), path((15, 13.5), (-15, 13.5))
NS = path((22, 40), (22, 8))
BEHIND = path((10, -231.7), (-10, -231.7))  # where the pixels above the horizon would land if w were ignored
WIGGLE = [(float(x), 70 + 3 * math.sin(x / 5)) for x in range(-30, 31)]
MAIN = path((10, 20), (-10, 20))


def feature(cam, edge, name, lanes, drawn=None):
    origin = CAMERAS[cam][1]
    middle = lanes[len(lanes) // 2]
    drawn = drawn or [middle[0], middle[-1]]
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [lonlat(origin, *p) for p in drawn]},
            "properties": {"id": f"{cam}:{edge}", "cam": cam, "edge": edge, "name": name,
                           "lanes": [{"index": i, "line": [lonlat(origin, *p) for p in lane]}
                                     for i, lane in enumerate(lanes)]}}


FEATURES = [feature("9001", "ew", "East-West Road", [EW0, EW1]), feature("9001", "ns", "North-South Road", [NS]),
            feature("9001", "behind", "", [BEHIND]), feature("9001", "wiggle", "Wiggle Road", [WIGGLE], drawn=WIGGLE),
            feature("9002", "main", "Main Road", [MAIN])]


def write_world(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for cam_id, (name, origin) in CAMERAS.items():
        doc = {"id": cam_id, "name": name, "lat": origin[0], "lon": origin[1], "origin": list(origin), "H": H,
               "frame_size": [352, 288], "check": []}
        (directory / f"{cam_id}.json").write_text(json.dumps(doc), encoding="utf-8")
    (directory / "segments.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": FEATURES}),
                                                encoding="utf-8")


def box(x, y, cls="car", score=0.9):
    """A detection whose bottom centre is the pixel of the ground point x, y."""
    u, v = pixel(x, y)
    return [u - 8, v - 20, u + 8, v, cls, score]


def ew(lane, d, cls="car", score=0.9):
    """A vehicle d metres from the downstream end of lane 0 or 1 of the east-west road."""
    return box(EW_END + d, EW_Y[lane], cls, score)


def frame(boxes=(), cam="9001", **extra):
    return {"timestamp": "2026-10-31T14:20:00.000+07:00", "source": cam, "event": "detections",
            "frame_size": [352, 288], "boxes": list(boxes), **extra}


def bunched(lane, n, start=0.5):
    """n motorcycles one behind the other from the downstream end: no gap, 2 m each."""
    return [ew(lane, start + 2.0 * i, "motorcycle") for i in range(n)]


def seg(snapshot, segment_id):
    return next(s for s in snapshot["segments"] if s["id"] == segment_id)


@pytest.fixture
def cams_dir(tmp_path, monkeypatch):
    write_world(tmp_path / "cams")
    monkeypatch.setenv("TRAFFICMAP_DIR", str(tmp_path / "cams"))
    return tmp_path / "cams"


@pytest.fixture
def tm(cams_dir, hub):
    """The traffic-map module of a fresh hub, loaded from the synthetic files."""
    import trafficmap

    trafficmap.load()
    return trafficmap


@pytest.fixture
def ingest(cams_dir, hub):
    """The ingest client, started only once TRAFFICMAP_DIR points at the synthetic files."""
    with TestClient(hub.app, base_url=INGEST) as client:
        yield client


# --- boxes to segments ----------------------------------------------------------------------------------------------

def test_a_box_on_a_lane_lands_on_that_segment(tm):
    tm.add(frame([ew(0, 3.0)]), T0)
    snap = tm.snapshot(None, T0)
    assert (seg(snap, "9001:ew")["vehicles"], seg(snap, "9001:ew")["queue"]) == (1, 1)
    assert [s["vehicles"] for s in snap["segments"] if s["id"] != "9001:ew"] == [0, 0, 0]  # zeros are listed too
    tm.add(frame([box(22, 20.0)]), T0 + 100)  # the north-south road, in a window of its own
    snap = tm.snapshot(None, T0 + 100)
    assert (seg(snap, "9001:ns")["vehicles"], seg(snap, "9001:ew")["vehicles"]) == (1, 0)


def test_a_vehicle_is_counted_on_the_nearest_lane_within_6_m(tm):
    tm.add(frame([box(-5, 19.0)]), T0)  # 5.5 m north of lane 1: counted
    assert seg(tm.snapshot(None, T0), "9001:ew")["vehicles"] == 1
    tm.add(frame([box(-5, 20.0)]), T0 + 100)  # 6.5 m north of lane 1: dropped
    assert seg(tm.snapshot(None, T0 + 100), "9001:ew")["vehicles"] == 0


@pytest.mark.parametrize("vehicle", [
    pytest.param(ew(0, 3.0, score=0.29), id="score under 0.3"),
    pytest.param(ew(0, 3.0, cls="person"), id="a person"),
    pytest.param(ew(0, 3.0, cls="bicycle"), id="a bicycle"),
    pytest.param(ew(0, 3.0, cls="Car"), id="a class spelled differently"),
    pytest.param([168, -10, 184, 10, "car", 0.9], id="above the horizon, w <= 0, where it would land on a lane"),
])
def test_a_box_that_is_not_a_counted_vehicle_is_dropped(tm, vehicle):
    tm.add(frame([vehicle]), T0)
    snap = tm.snapshot(None, T0)
    assert [s["vehicles"] for s in snap["segments"]] == [0, 0, 0, 0]
    assert snap["cameras"][0]["age_s"] == 0  # the frame itself was taken


@pytest.mark.parametrize("cls", ["car", "motorcycle", "bus", "truck"])
def test_the_four_vehicle_classes_and_a_score_of_exactly_0_3_are_counted(tm, cls):
    tm.add(frame([ew(0, 3.0, cls=cls, score=0.3)]), T0)
    assert seg(tm.snapshot(None, T0), "9001:ew")["vehicles"] == 1


def test_a_point_with_w_at_or_below_0_has_no_ground_position(tm):
    camera = tm.cameras["9001"]
    assert tm.project(camera["H"], 176, 10) is None  # w = -0.3, above the horizon
    assert tm.project([[1, 0, 0], [0, 1, 0], [0, 0, 0]], 5, 7) is None  # w = 0
    assert tm.project([[1, 0, 0], [0, 1, 0], [0, 0, -1]], 5, 7) is None
    assert tm.project([[1, 0, 0], [0, 1, 0], [0, 0, 2]], 5, 7) == (2.5, 3.5)
    x, y = tm.project(camera["H"], *pixel(3.0, 4.0))
    assert (x, y) == pytest.approx((3.0, 4.0), abs=1e-9)


def test_malformed_boxes_are_skipped_and_the_rest_of_the_frame_counts(tm):
    junk = [None, "car", [], [1, 2, 3], [1, 2, 3, 4, "car"], ["a", 1, 2, 3, "car", 0.9],
            [float("nan"), 0, 0, 0, "car", 0.9], [1, 2, 3, 4, "car", "high"], [1, 2, 3, 4, 5, 0.9],
            [True, 1, 2, 3, "car", 0.9], {"x1": 1}, [1, 2, 3, 4, "car", None], [1, 2, 3, 4, ["car"], 0.9],
            [float("inf"), 0, 0, 0, "car", 0.9], [1e308, 0, 1e308, 0, "car", 0.9],  # valid JSON, absurd or overflowing
            [10**400, 0, 0, 0, "car", 0.9], [0, 0, 0, 0, "car", -(10**400)]]  # integers too big for a float
    tm.add(frame(junk + [ew(0, 3.0)]), T0)
    assert seg(tm.snapshot(None, T0), "9001:ew")["vehicles"] == 1


def test_add_never_raises_whatever_the_json(tm):
    """A record that is odd in any field must cost that record or box, never the ingest call that carries it."""
    import random
    rng = random.Random(7)
    atoms = [None, True, 0, -1, 1.5, 1e308, float("nan"), float("inf"), 10**400, -(10**400), "", "car", "9001",
             "detections", "replay", [], {}, [[]], [352, 288]]

    def odd(depth=0):
        if depth < 2 and rng.random() < 0.25:
            return [odd(depth + 1) for _ in range(rng.randint(0, 7))]
        return rng.choice(atoms)

    def box():  # a good box with one thing odd about it, so that the checks after the odd thing get reached too
        parts = [rng.uniform(0, 352), rng.uniform(80, 288), rng.uniform(0, 352), rng.uniform(80, 288),
                 rng.choice(["car", "bus", "truck", "motorcycle"]), rng.uniform(0.3, 1.0)]
        if rng.random() < 0.7:
            parts[rng.randrange(7) % 6] = odd()
        return parts if rng.random() < 0.9 else odd()

    for i in range(3000):
        record = {"timestamp": odd(), "source": rng.choice(["9001", "9001", odd()]),
                  "event": rng.choice(["detections", "detections", odd()]),
                  "frame_size": rng.choice([[352, 288], [352, 288], odd(), None]), "feed": odd(),
                  "boxes": [box() for _ in range(rng.randint(0, 6))]}
        if rng.random() < 0.1:
            record["boxes"] = odd()
        tm.add(record, T0 + i)
    tm.snapshot(None, T0 + 3000)


def test_records_for_nobody_are_ignored_quietly(tm):
    tm.add(frame([ew(0, 3.0)], cam="1234"), T0)  # not a loaded camera
    tm.add({**frame([ew(0, 3.0)]), "event": "snapshot"}, T0)
    tm.add({**frame(), "boxes": None}, T0)  # no list of boxes: not a frame
    tm.add({**frame([ew(0, 3.0)]), "frame_size": [1280, 720]}, T0)  # not the size the camera was calibrated on
    snap = tm.snapshot(None, T0)
    assert snap["segments"] == []
    assert [(c["id"], c["online"], c["age_s"]) for c in snap["cameras"]] == [
        ("9001", False, None), ("9002", False, None)]
    tm.add({k: v for k, v in frame([ew(0, 3.0)]).items() if k != "frame_size"}, T0)  # no size at all is fine
    assert seg(tm.snapshot(None, T0), "9001:ew")["vehicles"] == 1


# --- the queue ------------------------------------------------------------------------------------------------------

def test_lane_queue_rule(tm):
    cases = [  # (distance from the downstream end, class) of each vehicle, lane length -> queue, blocked
        ([], 30, (0, False)),
        ([(0.5, "car")], 30, (1, False)),
        ([(5.0, "car")], 30, (1, False)),  # a gap of exactly 5 m still joins
        ([(5.5, "car")], 30, (0, False)),  # the first vehicle more than 5 m from the end: no queue
        ([(0.5, "car"), (5.5, "car"), (10.5, "car"), (21.0, "car")], 30, (3, False)),  # 6 m after the last rear: stops
        ([(10.5, "car"), (0.5, "car"), (5.5, "car")], 30, (3, False)),  # in any order
        ([(1.0, "bus"), (14.0, "truck"), (20.0, "car")], 30, (3, False)),  # rear 24.5
        ([(1.0, "bus"), (14.0, "truck"), (20.0, "car"), (25.0, "car")], 30, (4, True)),  # rear 29.5 >= 30 - 5
        ([(0.0, "motorcycle")], 2, (1, True)),  # a lane as short as a gap is blocked by anything queued
        ([(0.5, "car"), (1.0, "car")], 30, (2, False)),  # overlapping vehicles: rear is the larger
        ([(1.0, "bus"), (2.0, "motorcycle"), (10.0, "car")], 30, (3, False)),  # a short vehicle doesn't shorten the rear
    ]
    for cars, length, want in cases:
        assert tm.lane_queue(cars, length) == want, (cars, length)


def test_vehicles_bunched_from_the_downstream_end_are_a_queue_and_a_gap_over_5_m_stops_it(tm):
    tm.add(frame([ew(0, 0.5), ew(0, 5.5), ew(0, 10.5), ew(0, 21.0)]), T0)
    s = seg(tm.snapshot(None, T0), "9001:ew")
    assert (s["vehicles"], s["queue"]) == (4, 3)
    tm.add(frame([ew(0, 6.0)]), T0 + 100)  # alone, and more than 5 m from the end
    s = seg(tm.snapshot(None, T0 + 100), "9001:ew")
    assert (s["vehicles"], s["queue"], s["level"]) == (1, 0, "free")


def test_the_queue_of_a_segment_is_the_sum_over_its_lanes(tm):
    tm.add(frame([ew(0, 0.5), ew(0, 5.5), ew(1, 0.5), ew(1, 5.5), ew(1, 10.5), ew(1, 30.0 - 1)]), T0)
    s = seg(tm.snapshot(None, T0), "9001:ew")
    assert (s["vehicles"], s["queue"]) == (6, 5)


def test_a_queue_that_reaches_5_m_from_the_start_of_the_lane_is_blocked(tm):
    jam = [ew(0, 1.0, "bus"), ew(0, 14.0, "truck"), ew(0, 20.0)]
    tm.add(frame(jam), T0)
    s = seg(tm.snapshot(None, T0), "9001:ew")
    assert (s["queue"], s["level"]) == (3, "free")  # rear at 24.5 m of 30
    tm.add(frame(jam + [ew(0, 25.0)]), T0 + 100)
    s = seg(tm.snapshot(None, T0 + 100), "9001:ew")
    assert (s["queue"], s["level"]) == (4, "blocked")  # rear at 29.5 m: a slow queue is a blocked road


def test_the_level_thresholds_are_at_4_10_and_20(tm):
    steps = [(3, "free"), (4, "slow"), (9, "slow"), (10, "jam"), (19, "jam"), (20, "blocked")]
    for k, (queue, level) in enumerate(steps):
        now = T0 + 100 * k  # each frame is the only one of its window
        tm.add(frame(bunched(0, (queue + 1) // 2) + bunched(1, queue // 2)), now)
        s = seg(tm.snapshot(None, now), "9001:ew")
        assert (s["queue"], s["level"]) == (queue, level)


def test_level_function(tm):
    assert [tm.level(q, False) for q in (0, 3, 4, 9, 10, 19, 20, 99)] == [
        "free", "free", "slow", "slow", "jam", "jam", "blocked", "blocked"]
    assert tm.level(0, True) == "blocked"


# --- the window -----------------------------------------------------------------------------------------------------

def test_vehicles_is_the_median_and_queue_the_75th_percentile_over_the_window(tm):
    for t, n in enumerate([1, 5, 2, 8, 3]):
        tm.add(frame(bunched(0, n)), T0 + t)
    s = seg(tm.snapshot(None, T0 + 4), "9001:ew")  # queues 1 2 3 5 8: the 75th percentile is 5, not the maximum 8
    assert (s["vehicles"], s["queue"], s["level"]) == (3, 5, "slow")
    tm.add(frame(bunched(0, 4)), T0 + 5)  # six frames: the median of 1 2 3 4 5 8 is 3.5
    s = seg(tm.snapshot(None, T0 + 5), "9001:ew")
    assert (s["vehicles"], s["queue"]) == (round(3.5), 5)


def test_the_percentile_is_the_sorted_value_at_index_floor_of_three_quarters_of_the_frames(tm):
    """Q18, the method of the 'P75 queue' rows of its table: sorted(queues)[int(0.75 * n)], no interpolation."""
    for t, n in enumerate([8, 1, 7, 2, 6, 3, 5, 4]):  # sorted 1..8, index 6 of 8 is 7 (interpolating would give 6)
        tm.add(frame(bunched(0, n)), T0 + t)
    s = seg(tm.snapshot(None, T0 + 7), "9001:ew")
    assert (s["queue"], type(s["queue"])) == (7, int)
    # n=1: index 0; n=2: index 1; n=3: index 2; n=4: index 3 (the maximum, for windows this small); n=5: index 3
    for frames, want in (([3], 3), ([3, 9], 9), ([9, 3, 1], 9), ([9, 3, 1, 2], 9), ([9, 3, 1, 2, 4], 4)):
        base = T0 + 1000 * (len(frames) + want)  # a window of its own
        for t, n in enumerate(frames):
            tm.add(frame(bunched(0, n)), base + t)
        assert seg(tm.snapshot(None, base + len(frames)), "9001:ew")["queue"] == want, frames


def test_one_spike_frame_no_longer_sets_the_level_for_a_minute(tm):
    quiet, spike = bunched(0, 2), bunched(0, 12)
    for t in range(20):
        tm.add(frame(spike if t == 7 else quiet), T0 + t)
    s = seg(tm.snapshot(None, T0 + 19), "9001:ew")
    assert (s["queue"], s["level"]) == (2, "free")  # the maximum would say 12, jam, until the spike leaves the window
    t = 20
    for want in (2, 2, 2, 2, 2, 2, 12):  # frames 20 to 26, a spike in every one but the first
        tm.add(frame(spike if t > 20 else quiet), T0 + t)
        assert seg(tm.snapshot(None, T0 + t), "9001:ew")["queue"] == want, t
        t += 1
    s = seg(tm.snapshot(None, T0 + 26), "9001:ew")  # 7 spikes in 27 frames: index 20 of the sorted 27 is the first 12
    assert (s["queue"], s["level"]) == (12, "jam")


# --- blocked only on long lanes (Q18) ---------------------------------------------------------------------------------

def lanes_of(tm, tmp_path, *lengths):
    """Camera 9001 with one segment `l<length>` per length: a straight lane of that many metres, its downstream end at
    x = 0 and its row at y = 10 + 7 i."""
    directory = tmp_path / "lengths"
    write_world(directory)
    features = [feature("9001", f"l{length}", f"{length} m", [path((length, 10 + 7 * i), (0, 10 + 7 * i))])
                for i, length in enumerate(lengths)]
    (directory / "segments.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}),
                                                encoding="utf-8")
    tm.load(directory)
    return [10 + 7 * i for i in range(len(lengths))]


def queued(y, n, step=2.0):
    """n motorcycles one behind the other from the downstream end (x = 0) of the lane at y."""
    return [box(0.5 + step * i, y, "motorcycle") for i in range(n)]


def test_a_short_lane_never_makes_its_segment_blocked_and_a_long_one_does(tm, tmp_path):
    assert tm.MIN_BLOCKED_LANE_M == 20
    y15, y25 = lanes_of(tm, tmp_path, 15, 25)
    assert [round(tm.segments[f"9001:l{n}"]["lanes"][0]["length"]) for n in (15, 25)] == [15, 25]
    for t in range(5):
        # 6 motorcycles reach 12.5 m on the 15 m lane, 10 reach 20.5 m on the 25 m one: both within 5 m of their start
        tm.add(frame(queued(y15, 6) + queued(y25, 10)), T0 + t)
    snap = tm.snapshot(None, T0 + 4)
    assert (seg(snap, "9001:l15")["queue"], seg(snap, "9001:l15")["level"]) == (6, "slow")
    assert (seg(snap, "9001:l25")["queue"], seg(snap, "9001:l25")["level"]) == (10, "blocked")  # jam by queue alone


def test_the_20_m_limit_is_between_a_19_m_lane_and_a_21_m_one(tm, tmp_path):
    y19, y21 = lanes_of(tm, tmp_path, 19, 21)
    tm.add(frame(queued(y19, 8) + queued(y21, 8)), T0)  # 8 motorcycles reach 16.5 m: within 5 m of the start of both
    snap = tm.snapshot(None, T0)
    assert (seg(snap, "9001:l19")["level"], seg(snap, "9001:l21")["level"]) == ("slow", "blocked")


def test_a_lane_of_exactly_20_m_counts_and_one_a_hair_shorter_does_not(tm, tmp_path):
    (y,) = lanes_of(tm, tmp_path, 20)
    lane = tm.segments["9001:l20"]["lanes"][0]
    for k, (length, level) in enumerate([(20.0, "blocked"), (19.999, "slow")]):
        lane["length"] = length  # within the 6-decimal rounding of the file's coordinates, so the cars still fit
        tm.add(frame(queued(y, 8)), T0 + 100 * k)
        assert seg(tm.snapshot(None, T0 + 100 * k), "9001:l20")["level"] == level, length


def test_a_queue_of_20_is_blocked_on_a_short_lane_too(tm, tmp_path):
    (y,) = lanes_of(tm, tmp_path, 15)
    tm.add(frame(queued(y, 20, step=0.25)), T0)  # 20 motorcycles packed into the last 5.5 m
    assert seg(tm.snapshot(None, T0), "9001:l15")["level"] == "blocked"


# --- the reply ------------------------------------------------------------------------------------------------------

def test_the_snapshot_has_the_documented_shape(tm):
    tm.add(frame([ew(0, 3.0)]), T0)
    snap = tm.snapshot(None, T0 + 2)
    assert list(snap) == ["generated_at", "window_s", "source", "segments", "cameras"]
    assert snap["generated_at"] == "2026-10-31T14:20:02+07:00" and snap["window_s"] == 60 and snap["source"] == "live"
    keys = ["id", "name", "line", "level", "queue", "vehicles", "cam", "age_s", "source"]
    assert [list(s) for s in snap["segments"]] == [keys] * 4
    assert [s["id"] for s in snap["segments"]] == ["9001:ew", "9001:ns", "9001:behind", "9001:wiggle"]
    assert seg(snap, "9001:ew")["name"] == "East-West Road" and seg(snap, "9001:behind")["name"] == ""
    assert (seg(snap, "9001:ew")["cam"], seg(snap, "9001:ew")["age_s"]) == ("9001", 2)
    assert {s["source"] for s in snap["segments"]} == {"camera"}
    assert snap["cameras"] == [
        {"id": "9001", "name": "Test camera", "lat": 13.75, "lon": 100.5, "online": True, "age_s": 2},
        {"id": "9002", "name": "Second camera", "lat": 13.76, "lon": 100.51, "online": False, "age_s": None}]


def test_lines_are_lat_lon_pairs_rounded_to_5_decimals_with_at_most_20_points(tm):
    tm.add(frame(), T0)
    snap = tm.snapshot(None, T0)
    for s in snap["segments"]:
        assert 2 <= len(s["line"]) <= 20, s["id"]
        for lat, lon in s["line"]:
            assert 13 < lat < 14.5 and 100 < lon < 101.5  # lat first: the reverse of GeoJSON
            assert (lat, lon) == (round(lat, 5), round(lon, 5))
    # drawn from the middle lane, lane 1: from (15, 13.5) to (-15, 13.5)
    assert seg(snap, "9001:ew")["line"] == [latlon5(ORIGIN, 15, 13.5), latlon5(ORIGIN, -15, 13.5)]
    wiggle = seg(snap, "9001:wiggle")["line"]  # 61 points in the file
    assert len(wiggle) <= 20
    assert wiggle[0] == latlon5(ORIGIN, *WIGGLE[0]) and wiggle[-1] == latlon5(ORIGIN, *WIGGLE[-1])  # ends kept
    assert [p[1] for p in wiggle] == sorted(p[1] for p in wiggle)  # still runs west to east


def test_a_segment_is_omitted_after_300_s_but_its_camera_stays_listed_offline(tm):
    tm.add(frame([ew(0, 3.0)]), T0)
    assert [c["online"] for c in tm.snapshot(None, T0 + 10)["cameras"]] == [True, False]
    assert [c["online"] for c in tm.snapshot(None, T0 + 11)["cameras"]] == [False, False]
    snap = tm.snapshot(None, T0 + 300)
    assert seg(snap, "9001:ew")["age_s"] == 300
    snap = tm.snapshot(None, T0 + 301)
    assert snap["segments"] == []
    assert snap["cameras"][0] == {"id": "9001", "name": "Test camera", "lat": 13.75, "lon": 100.5, "online": False,
                                  "age_s": 301}
    tm.add(frame(), T0 + 400)  # the camera is back
    assert len(tm.snapshot(None, T0 + 400)["segments"]) == 4


def test_source_is_replay_only_if_every_listed_camera_replays(tm):
    assert tm.snapshot(None, T0)["source"] == "live"  # nothing is listed
    tm.add(frame(feed="replay"), T0)
    assert tm.snapshot(None, T0)["source"] == "replay"
    tm.add(frame(cam="9002", feed="live"), T0)
    assert tm.snapshot(None, T0)["source"] == "live"  # one live camera is enough
    tm.add(frame(cam="9002", feed="replay"), T0 + 1)
    assert tm.snapshot(None, T0 + 1)["source"] == "replay"
    tm.add(frame(cam="9002", feed="weird"), T0 + 2)  # an unknown feed counts as live
    assert tm.snapshot(None, T0 + 2)["source"] == "live"
    tm.add(frame(), T0 + 400)  # 9001 live (default), 9002 replay
    tm.add(frame(cam="9002", feed="replay"), T0 + 400)
    assert tm.snapshot(None, T0 + 400)["source"] == "live"
    tm.add(frame(cam="9002", feed="replay"), T0 + 800)  # 9001 is now stale and unlisted: only 9002 counts
    assert tm.snapshot(None, T0 + 800)["source"] == "replay"


def test_a_bbox_keeps_segments_with_a_point_inside_and_cameras_inside(tm):
    tm.add(frame(), T0)
    tm.add(frame(cam="9002"), T0)
    everything = tm.snapshot(None, T0)
    assert len(everything["segments"]) == 5 and len(everything["cameras"]) == 2
    east_west = tm.snapshot((13.7499, 100.4990, 13.7502, 100.5001), T0)  # reaches only part of the east-west road
    assert [s["id"] for s in east_west["segments"]] == ["9001:ew"]
    assert [c["id"] for c in east_west["cameras"]] == ["9001"]
    nowhere = tm.snapshot((13.80, 100.60, 13.81, 100.61), T0)
    assert nowhere["segments"] == [] and nowhere["cameras"] == []
    second = tm.snapshot((13.7599, 100.5099, 13.7603, 100.5101), T0)
    assert [s["id"] for s in second["segments"]] == ["9002:main"] and [c["id"] for c in second["cameras"]] == ["9002"]


@pytest.mark.parametrize("text, want", [
    ("13.7,100.4,13.8,100.6", (13.7, 100.4, 13.8, 100.6)),
    (" 13.7 , 100.4 , 13.8 , 100.6 ", (13.7, 100.4, 13.8, 100.6)),
    (None, None),
])
def test_parse_bbox(tm, text, want):
    assert tm.parse_bbox(text) == want


@pytest.mark.parametrize("text", ["", "1,2,3", "1,2,3,4,5", "a,b,c,d", "13.8,100.4,13.7,100.6", "13.7,100.6,13.8,100.4",
                                  "13.7,100.4,13.7,100.6", "nan,100.4,13.8,100.6", "13.7,100.4,inf,100.6",
                                  "13.7,100.4,13.8,"])
def test_a_bad_bbox_is_refused(tm, text):
    with pytest.raises(ValueError):
        tm.parse_bbox(text)


def test_load_skips_what_it_cannot_read_and_runs_without_files(tm, tmp_path, capsys):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "9001.json").write_text("{not json", encoding="utf-8")
    (broken / "9002.json").write_text(json.dumps({"id": "9002"}), encoding="utf-8")
    (broken / "segments.geojson").write_text(json.dumps({"features": [FEATURES[0]]}), encoding="utf-8")
    tm.load(broken)
    assert tm.cameras == {} and tm.snapshot(None, T0)["segments"] == []  # a feature of no loaded camera is ignored
    shown = capsys.readouterr().out
    assert "9001.json" in shown and "9002.json" in shown
    tm.load(tmp_path / "nothing")  # no such folder: the hub still runs
    assert tm.cameras == {} and tm.snapshot(None, T0)["cameras"] == []
    tm.load(tmp_path / "cams")  # and it can be loaded again
    assert sorted(tm.cameras) == ["9001", "9002"]


def test_a_camera_without_a_geojson_has_no_segments(tm, tmp_path):
    only = tmp_path / "only"
    only.mkdir()
    (only / "9001.json").write_text(json.dumps({"id": "9001", "name": "x", "lat": 13.75, "lon": 100.5,
                                                "origin": [13.75, 100.5], "H": H, "frame_size": [352, 288]}))
    tm.load(only)
    tm.add(frame([ew(0, 3.0)]), T0)
    snap = tm.snapshot(None, T0)
    assert snap["segments"] == [] and snap["cameras"][0]["online"] is True


# --- the real camera, 1768 ------------------------------------------------------------------------------------------

def test_the_runtime_projection_reproduces_every_check_row_of_the_real_1768_export(tm):
    tm.load(ROOT / "hub" / "cams")
    camera = tm.cameras["1768"]
    check = json.loads((ROOT / "hub" / "cams" / "1768.json").read_text(encoding="utf-8"))["check"]
    assert len(check) == 8
    for u, v, lat, lon in check:
        x, y = tm.project(camera["H"], u, v)
        assert tm.to_latlon(camera["origin"], x, y) == pytest.approx((lat, lon), abs=1e-7), (u, v)
        assert tm.to_m(camera["origin"], lat, lon) == pytest.approx((x, y), abs=2e-2)


def test_a_vehicle_on_a_real_1768_lane_is_counted_on_its_segment(tm):
    tm.load(ROOT / "hub" / "cams")
    camera = tm.cameras["1768"]
    features = json.loads((ROOT / "hub" / "cams" / "segments.geojson").read_text(encoding="utf-8"))["features"]
    assert len(features) >= 5
    for k, feature in enumerate(features):
        lane = feature["properties"]["lanes"][0]["line"]
        lon, lat = lane[len(lane) // 2]
        x, y = tm.to_m(camera["origin"], lat, lon)
        u, v = pixel(x, y, camera["H"])
        now = T0 + 100 * k  # each vehicle is alone in its window
        tm.add(frame([[u - 8, v - 20, u + 8, v, "car", 0.8]], cam="1768"), now)
        snap = tm.snapshot(None, now)
        assert seg(snap, feature["properties"]["id"])["vehicles"] == 1, feature["properties"]["id"]
        assert sum(s["vehicles"] for s in snap["segments"]) == 1


# --- over HTTP ------------------------------------------------------------------------------------------------------

def test_get_trafficmap_answers_with_the_snapshot(ingest, tmp_path):
    bridge = {**AUTH, "X-Retina-Caller": "bridge"}
    r = ingest.get("/api/trafficmap", headers=bridge)
    assert r.status_code == 200
    body = r.json()
    assert list(body) == ["generated_at", "window_s", "source", "segments", "cameras"] and body["segments"] == []
    assert [c["id"] for c in body["cameras"]] == ["9001", "9002"]
    ingest.post("/api/ingest", json=frame([ew(0, 3.0)]), headers=AUTH)
    r = ingest.get("/api/trafficmap", params={"bbox": "13.7499,100.4990,13.7502,100.5001"}, headers=bridge)
    assert [(s["id"], s["vehicles"], s["queue"], s["level"], s["age_s"]) for s in r.json()["segments"]] == [
        ("9001:ew", 1, 1, "free", 0)]
    for bad in ("1,2,3", "a,b,c,d", "13.8,100.4,13.7,100.6", ""):
        r = ingest.get("/api/trafficmap", params={"bbox": bad}, headers=bridge)
        assert r.status_code == 400 and "bbox" in r.json()["detail"]
    assert ingest.post("/api/trafficmap", headers=bridge).status_code == 405
    assert rows(tmp_path, "SELECT count(*) FROM access_log") == [(0,)]  # see the test below


TRAFFICMAP_PATHS = ["/api/trafficmap", "/api/trafficmap/", "/api/trafficmap/1768", "/api/trafficmap/sumo"]


@pytest.mark.parametrize("path", TRAFFICMAP_PATHS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("headers", [{}, AUTH], ids=["no token", "good token"])
def test_every_request_to_a_trafficmap_path_is_404_on_the_public_socket(public, method, path, headers):
    r = public.request(method, path, headers=headers, follow_redirects=False)
    assert r.status_code == 404 and r.json() == {"detail": "Not Found"}


@pytest.mark.parametrize("path", TRAFFICMAP_PATHS)
@pytest.mark.parametrize("method", METHODS)
def test_without_a_token_every_trafficmap_path_is_401_and_not_logged(ingest, tmp_path, method, path):
    assert ingest.request(method, path, follow_redirects=False).status_code == 401
    assert rows(tmp_path, "SELECT count(*) FROM access_log") == [(0,)]


def test_trafficmap_calls_add_no_access_log_row_but_a_cases_call_still_does(ingest, tmp_path):
    """The map is polled every second or two and carries no patient data: it is guarded, not audited."""
    assert ingest.get("/api/trafficmap", headers=AUTH).status_code == 200
    assert ingest.get("/api/trafficmap").status_code == 401
    assert ingest.get("/api/trafficmap", params={"bbox": "x"}, headers=AUTH).status_code == 400
    assert ingest.post("/api/trafficmap", headers=AUTH).status_code == 405
    assert rows(tmp_path, "SELECT count(*) FROM access_log") == [(0,)]
    assert ingest.get("/api/cases", headers=AUTH).status_code == 200
    assert ingest.get("/api/cases").status_code == 401
    assert rows(tmp_path, "SELECT method, path, status FROM access_log ORDER BY rowid") == [
        ("GET", "/api/cases", 200), ("GET", "/api/cases", 401)]


def test_a_wrong_token_is_401_on_the_trafficmap(ingest):
    for auth in ("Bearer wrong", "Basic test-token", "test-token"):
        assert ingest.get("/api/trafficmap", headers={"Authorization": auth}).status_code == 401


def test_the_trafficmap_route_is_guarded_but_not_logged(hub):
    import store
    import trafficmap

    assert [route.path for route in trafficmap.router.routes] == ["/api/trafficmap", "/api/trafficmap/sumo"]
    assert all(store.GUARDED.fullmatch(route.path) for route in trafficmap.router.routes)
    assert not any(store.LOGGED.fullmatch(route.path) for route in trafficmap.router.routes)


# --- detections stay off the dashboard ------------------------------------------------------------------------------

@pytest.mark.parametrize("source", ["9001", "cam1"], ids=["a loaded camera", "a source the map doesn't know"])
def test_detections_feed_only_the_map_not_latest_the_websocket_or_the_logs(ingest, public, tmp_path, source):
    record = frame([ew(0, 3.0), ew(0, 8.0)], cam=source, feed="replay")
    snapshot_record = {"timestamp": "2026-10-31T14:20:01.000+07:00", "source": "cam1", "event": "snapshot",
                       "traffic": {"total_vehicles": 3}}
    with ingest.websocket_connect("/ws") as ws:
        r = ingest.post("/api/ingest", json=record, headers=AUTH)
        assert r.status_code == 200 and r.json() == {"ok": True, "received": 1}
        assert ingest.post("/api/ingest", json=snapshot_record, headers=AUTH).status_code == 200
        message = ws.receive_json()  # the first thing the viewer gets is the snapshot, so the detections weren't sent
    assert message == {"type": "record", "record": snapshot_record}
    latest = ingest.get("/api/latest").json()
    assert list(latest) == ["cam1"] and latest["cam1"]["record"] == snapshot_record
    # the day logs are public (GET /api/logs): only the snapshot is in them
    assert logs_of(tmp_path) == {"cam1/2026-10-31.jsonl": [snapshot_record]}
    assert set(public.get("/api/logs").json()) == {"cam1"}
    body = ingest.get("/api/trafficmap", headers=AUTH).json()
    if source == "9001":
        assert (seg(body, "9001:ew")["vehicles"], body["source"]) == (2, "replay")
    else:
        assert body["segments"] == [] and body["source"] == "live"


def logs_of(tmp_path):
    """{'<source>/<day>.jsonl': [records]} for every day log on disk."""
    root = tmp_path / "logs"
    return {p.relative_to(root).as_posix(): [json.loads(line) for line in p.read_text().splitlines()]
            for p in sorted(root.rglob("*.jsonl"))}


def test_detections_are_never_written_to_the_day_logs(ingest, public, tmp_path):
    """/api/logs is public through Funnel, and no vehicle-level data leaves the hub."""
    snapshot_record = {"timestamp": "2026-10-31T14:20:01.000+07:00", "source": "cam1", "event": "snapshot"}
    lane_record = {"timestamp": "2026-10-31T14:20:02.000+07:00", "source": "9001", "event": "lane_state", "lanes": []}
    batch = [frame([ew(0, 3.0)]), snapshot_record, frame([ew(0, 3.0)], cam="9002", feed="replay"),
             frame([ew(0, 3.0)], cam="cam7"), lane_record]  # a loaded camera, a snapshot, another camera, a stranger
    assert ingest.post("/api/ingest", json=batch, headers=AUTH).json() == {"ok": True, "received": 5}
    assert logs_of(tmp_path) == {"cam1/2026-10-31.jsonl": [snapshot_record], "9001/2026-10-31.jsonl": [lane_record]}
    assert all("detections" not in p.read_text() for p in (tmp_path / "logs").rglob("*.jsonl"))
    assert set(public.get("/api/logs").json()) == {"cam1", "9001"}  # no file or folder made by detections alone
    assert [f["file"] for f in public.get("/api/logs").json()["9001"]] == ["2026-10-31.jsonl"]
    assert ingest.post("/api/ingest", json=frame([ew(0, 3.0)], cam="9002"), headers=AUTH).status_code == 200
    assert not (tmp_path / "logs" / "9002").exists()  # a batch of detections only leaves nothing behind
    assert seg(ingest.get("/api/trafficmap", headers=AUTH).json(), "9001:ew")["vehicles"] == 1  # but the map has them


def test_a_bad_detections_record_still_fails_the_whole_batch(ingest, tmp_path):
    batch = [{"timestamp": "2026-10-31T14:20:01.000+07:00", "source": "cam1", "event": "snapshot"},
             {**frame([ew(0, 3.0)]), "source": "../9001"}]
    assert ingest.post("/api/ingest", json=batch, headers=AUTH).status_code == 400
    assert logs_of(tmp_path) == {} and ingest.get("/api/trafficmap", headers=AUTH).json()["segments"] == []


def test_a_batch_mixes_detections_and_other_records(ingest):
    batch = [frame([ew(0, 3.0)]), {"timestamp": "2026-10-31T14:20:01.000+07:00", "source": "cam1", "event": "snapshot"},
             frame([ew(0, 3.0), ew(0, 8.0), ew(0, 13.0)])]
    assert ingest.post("/api/ingest", json=batch, headers=AUTH).json() == {"ok": True, "received": 3}
    body = ingest.get("/api/trafficmap", headers=AUTH).json()
    assert seg(body, "9001:ew")["vehicles"] == 2  # the median of the 1 and the 3 vehicles of the two frames
    assert "9001" not in ingest.get("/api/latest").json()


def test_adding_a_frame_is_fast(tm):
    started = time.perf_counter()
    for t in range(200):
        tm.add(frame([ew(i % 2, 0.5 + 1.2 * i) for i in range(20)] + [box(-5, 20.5)] * 20), T0 + t)
    assert (time.perf_counter() - started) / 200 < 0.02  # 40 boxes in far under 20 ms: it runs in the event loop


# --- the SUMO layer (Q22) -------------------------------------------------------------------------------------------

def sumo_seg(seg_id, level="slow", queue=None, lat=13.75, **kw):
    doc = {"id": seg_id, "line": [[lat, 100.5], [lat + 0.001, 100.501]], "level": level}
    if queue is not None:
        doc["queue"] = queue
    doc.update(kw)
    return doc


def sumo_doc(*segments, **kw):
    return {"generated_at": "2026-10-31T14:20:00+07:00", "segments": list(segments), **kw}


def test_sumo_segments_join_the_map_with_a_source_and_the_top_level_source_says_sumo(tm):
    tm.add(frame([ew(0, 3.0)]), T0)
    tm.set_sumo(sumo_doc(sumo_seg("2001#0", "jam", 12), sumo_seg("2002", "free")), T0)
    snap = tm.snapshot(None, T0 + 5)
    assert snap["source"] == "sumo"
    assert [(s["id"], s["source"]) for s in snap["segments"]] == [
        ("9001:ew", "camera"), ("9001:ns", "camera"), ("9001:behind", "camera"), ("9001:wiggle", "camera"),
        ("2001#0", "sumo"), ("2002", "sumo")]
    assert seg(snap, "2001#0") == {"id": "2001#0", "name": "", "line": [[13.75, 100.5], [13.751, 100.501]],
                                   "level": "jam", "queue": 12, "vehicles": 0, "cam": "", "age_s": 5, "source": "sumo"}
    assert seg(snap, "2002")["queue"] == 0  # queue is optional
    assert list(snap) == ["generated_at", "window_s", "source", "segments", "cameras"]


def test_a_camera_segment_wins_where_a_sumo_segment_is_the_same_road(tm):
    tm.add(frame(bunched(0, 12)), T0)  # 9001:ew is a jam by the camera
    tm.set_sumo(sumo_doc(sumo_seg("ew", "free"), sumo_seg("9001:ns", "free"), sumo_seg("9001:ew", "free"),
                         sumo_seg("ns", "blocked", lat=13.76), sumo_seg("other", "slow", lat=13.77)), T0)
    snap = tm.snapshot(None, T0)
    # "ew" (the SUMO edge id of 9001:ew) and "9001:ns" (the camera segment's own id) and "9001:ew" are the camera's
    assert sorted(s["id"] for s in snap["segments"] if s["source"] == "sumo") == ["other"]
    assert seg(snap, "9001:ew")["source"] == "camera" and seg(snap, "9001:ew")["level"] != "free"
    assert snap["source"] == "sumo"


def test_when_every_sumo_segment_is_a_camera_road_the_source_stays_live(tm):
    tm.add(frame([ew(0, 3.0)]), T0)
    tm.set_sumo(sumo_doc(sumo_seg("ew"), sumo_seg("ns")), T0)
    snap = tm.snapshot(None, T0)
    assert snap["source"] == "live" and {s["source"] for s in snap["segments"]} == {"camera"}


def test_a_replay_feed_and_sumo_report_sumo(tm):
    tm.add(frame([ew(0, 3.0)], feed="replay"), T0)
    assert tm.snapshot(None, T0)["source"] == "replay"
    tm.set_sumo(sumo_doc(sumo_seg("2001")), T0)
    assert tm.snapshot(None, T0)["source"] == "sumo"


def test_a_silent_camera_leaves_its_roads_to_sumo(tm):
    tm.add(frame([ew(0, 3.0)]), T0)
    tm.set_sumo(sumo_doc(sumo_seg("ew", "jam", 11)), T0 + 299)
    assert [s["source"] for s in tm.snapshot(None, T0 + 300)["segments"]] == ["camera"] * 4  # camera 299 + 1 s old
    tm.set_sumo(sumo_doc(sumo_seg("ew", "jam", 11)), T0 + 300)
    snap = tm.snapshot(None, T0 + 301)  # the camera's last frame is 301 s old: left out, SUMO's ew shows
    assert [(s["id"], s["source"]) for s in snap["segments"]] == [("ew", "sumo")]


def test_the_sumo_layer_is_dropped_after_60_s_by_receive_time(tm):
    tm.set_sumo(sumo_doc(sumo_seg("2001")), T0)
    assert [s["id"] for s in tm.snapshot(None, T0 + 60)["segments"]] == ["2001"]
    snap = tm.snapshot(None, T0 + 60.5)
    assert snap["segments"] == [] and snap["source"] == "live"
    assert tm.snapshot(None, T0 + 3600)["source"] == "live"
    tm.set_sumo(sumo_doc(sumo_seg("2001")), T0 + 100)  # a new PUT brings it back
    assert [s["age_s"] for s in tm.snapshot(None, T0 + 130)["segments"]] == [30]


def test_a_new_put_replaces_the_whole_sumo_layer(tm):
    tm.set_sumo(sumo_doc(sumo_seg("2001"), sumo_seg("2002")), T0)
    tm.set_sumo(sumo_doc(sumo_seg("2003")), T0 + 1)
    assert [s["id"] for s in tm.snapshot(None, T0 + 2)["segments"]] == ["2003"]
    tm.set_sumo(sumo_doc(), T0 + 3)  # an empty layer clears it
    snap = tm.snapshot(None, T0 + 4)
    assert snap["segments"] == [] and snap["source"] == "live"


def test_the_bbox_filters_sumo_segments_by_their_line_points(tm):
    tm.set_sumo(sumo_doc(sumo_seg("in", lat=13.755), sumo_seg("out", lat=13.8),
                         sumo_seg("crossing", line=[[13.7, 100.5], [13.754, 100.5]])), T0)
    snap = tm.snapshot((13.75, 100.49, 13.76, 100.51), T0)
    assert sorted(s["id"] for s in snap["segments"]) == ["crossing", "in"]
    assert tm.snapshot((13.9, 100.49, 13.95, 100.51), T0)["source"] == "live"  # no SUMO segment in the reply


def test_a_bbox_does_not_change_which_sumo_segments_are_camera_roads(tm):
    tm.add(frame([ew(0, 3.0)]), T0)
    tm.set_sumo(sumo_doc(sumo_seg("ew", lat=13.755)), T0)  # the camera's road, but drawn inside this bbox
    snap = tm.snapshot((13.7549, 100.49, 13.76, 100.51), T0)
    assert snap["segments"] == [] and snap["source"] == "live"  # the camera's own ew line lies at 13.75


def test_load_forgets_the_sumo_layer(tm):
    tm.set_sumo(sumo_doc(sumo_seg("2001")), T0)
    tm.load()
    assert tm.sumo == {}


def put_sumo(client, body, headers=AUTH, **kw):
    return client.put("/api/trafficmap/sumo", json=body, headers=headers, **kw)


def test_put_sumo_then_get_trafficmap_shows_it(ingest, tmp_path):
    r = put_sumo(ingest, sumo_doc(sumo_seg("2001", "blocked", 22), sumo_seg("2002", "free", 0.4)))
    assert r.status_code == 200 and r.json() == {"ok": True, "segments": 2}
    body = ingest.get("/api/trafficmap", headers=AUTH).json()
    assert body["source"] == "sumo"
    assert [(s["id"], s["level"], s["queue"], s["source"]) for s in body["segments"]] == [
        ("2001", "blocked", 22, "sumo"), ("2002", "free", 0, "sumo")]
    assert ingest.get("/api/trafficmap", params={"bbox": "13.9,100.4,13.95,100.6"}, headers=AUTH).json()[
        "source"] == "live"
    assert rows(tmp_path, "SELECT count(*) FROM access_log") == [(0,)]  # guarded, not logged
    put_sumo(ingest, sumo_doc(sumo_seg("2003")))
    assert [s["id"] for s in ingest.get("/api/trafficmap", headers=AUTH).json()["segments"]] == ["2003"]


def test_put_sumo_needs_the_token_and_the_ingest_socket(ingest, public):
    assert put_sumo(ingest, sumo_doc(sumo_seg("2001")), headers={}).status_code == 401
    assert put_sumo(ingest, sumo_doc(sumo_seg("2001")), headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert put_sumo(public, sumo_doc(sumo_seg("2001"))).status_code == 404
    assert ingest.get("/api/trafficmap", headers=AUTH).json()["source"] == "live"


BAD_SUMO = [
    pytest.param([], "JSON object", id="a list"),
    pytest.param({"segments": []}, "generated_at", id="no generated_at"),
    pytest.param({"generated_at": 5, "segments": []}, "generated_at", id="generated_at a number"),
    pytest.param({"generated_at": "x"}, "segments", id="no segments"),
    pytest.param({"generated_at": "x", "segments": {}}, "segments", id="segments an object"),
    pytest.param(sumo_doc(5), "segments[0]", id="segment a number"),
    pytest.param(sumo_doc(sumo_seg("")), "segments[0].id", id="empty id"),
    pytest.param(sumo_doc(sumo_seg(7)), "segments[0].id", id="numeric id"),
    pytest.param(sumo_doc(sumo_seg("x" * 129)), "segments[0].id", id="long id"),
    pytest.param(sumo_doc(sumo_seg("a"), sumo_seg("a")), "segments[1].id", id="repeated id"),
    pytest.param(sumo_doc(sumo_seg("a", line=[[13.75, 100.5]])), "segments[0].line", id="one point"),
    pytest.param(sumo_doc(sumo_seg("a", line=[[13.75, 100.5]] * 201)), "segments[0].line", id="201 points"),
    pytest.param(sumo_doc(sumo_seg("a", line=[[13.75, 100.5], ["x", 1]])), "segments[0].line", id="point text"),
    pytest.param(sumo_doc(sumo_seg("a", line=[[13.75, 100.5], [13.75]])), "segments[0].line", id="point of 1"),
    pytest.param(sumo_doc(sumo_seg("a", line=[[13.75, 100.5], [13.0, 99.0]])), "Bangkok", id="outside Bangkok"),
    pytest.param(sumo_doc(sumo_seg("a", line="abc")), "segments[0].line", id="line a string"),
    pytest.param(sumo_doc(sumo_seg("a", level="red")), "segments[0].level", id="unknown level"),
    pytest.param(sumo_doc({"id": "a", "line": [[13.75, 100.5], [13.76, 100.5]]}), "level", id="no level"),
    pytest.param(sumo_doc(sumo_seg("a", queue=-1)), "segments[0].queue", id="negative queue"),
    pytest.param(sumo_doc(sumo_seg("a", queue="3")), "segments[0].queue", id="queue text"),
    pytest.param(sumo_doc(sumo_seg("a"), sumo_seg("b", level=None)), "segments[1].level", id="the second bad"),
]


@pytest.mark.parametrize("body, fragment", BAD_SUMO)
def test_a_bad_sumo_body_is_400_and_keeps_the_old_layer(ingest, body, fragment):
    assert put_sumo(ingest, sumo_doc(sumo_seg("keep"))).status_code == 200
    r = put_sumo(ingest, body)
    assert r.status_code == 400 and fragment in r.json()["detail"]
    assert [s["id"] for s in ingest.get("/api/trafficmap", headers=AUTH).json()["segments"]] == ["keep"]


@pytest.mark.parametrize("raw", [b"", b"{", b"NaN", b'{"generated_at": NaN}'])
def test_a_malformed_sumo_body_is_400(ingest, raw):
    assert ingest.put("/api/trafficmap/sumo", content=raw, headers=AUTH).status_code == 400


def test_5000_sumo_segments_fit_and_5001_do_not(ingest):
    many = [sumo_seg(f"e{i}", line=[[13.75, 100.5], [13.7501, 100.5001], [13.7502, 100.5002]]) for i in range(5001)]
    assert put_sumo(ingest, sumo_doc(*many[:5000])).json() == {"ok": True, "segments": 5000}
    r = put_sumo(ingest, sumo_doc(*many))
    assert r.status_code == 400 and "5000" in r.json()["detail"]
    assert len(ingest.get("/api/trafficmap", headers=AUTH).json()["segments"]) == 5000


def test_a_sumo_body_over_2_mb_is_413(ingest):
    big = b'{"generated_at": "x", "segments": [], "pad": "' + b"x" * (2 * 1024 * 1024) + b'"}'
    r = ingest.put("/api/trafficmap/sumo", content=big, headers=AUTH)
    assert r.status_code == 413 and "2048 KB" in r.json()["detail"]

"""H3b, the traffic map: camera detections become a congestion level per road segment, served by GET /api/trafficmap.

`load()` reads at startup what scripts/export_cams.py
wrote into hub/cams/ (or TRAFFICMAP_DIR): per camera its calibration, and the road lanes it sees. A `detections`
record, one per frame, is `add`ed: each box's ground point (bottom centre, through the camera's H) snaps to the nearest
lane within 6 m, perception's queue rule gives each lane its queue and blocked flag, and every segment of the camera
gets one sample for the frame. `snapshot` reads the last 60 s of samples. Boxes only, never images; no vehicle leaves
the hub. Standard library only (apart from the router): the Docker image has no numpy.

Detections record: {"timestamp", "source": <camera id>, "event": "detections", "frame_size": [352, 288],
"boxes": [[x1, y1, x2, y2, class, score], ...], "feed"?: "replay" | "live"}. Times here are the hub's own (epoch
seconds when the record arrived), so a replay with old timestamps works and clock skew doesn't matter.
"""
import json
import math
import os
import statistics
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

import store  # read_json (the body reader with a size cap) and check (400); hub.py imports both flat

BKK = timezone(timedelta(hours=7))
R = 6378137.0  # map cam2map.geo: local metres are equirectangular around the camera's origin
DEFAULT_DIR = Path(__file__).resolve().parent / "cams"
WINDOW_S = 60  # the samples a segment's level is read from
MIN_SCORE = 0.3
# The counted classes and their lengths (perception perception/queue.py):
LENGTH_M = {"car": 4.5, "motorcycle": 2.0, "bus": 12.0, "truck": 8.0}
SNAP_M = 6.0  # a vehicle farther than this from every lane is dropped (map scripts/replay_sumo.py)
GAP_M = 5.0  # perception's gap_m: the queue ends at the first gap longer than this
MIN_BLOCKED_LANE_M = 20  # a lane counts as blocked only if it is this long as clipped in segments.geojson (Q18)
ONLINE_S = 10  # a camera whose last frame is older than this is offline
STALE_S = 300  # a segment whose camera's last frame is older than this is left out
MAX_POINTS = 20  # of a segment's line
FEEDS = ("replay", "live")
SUMO_LEVELS = ("free", "slow", "jam", "blocked")
SUMO_STALE_S = 60  # the SUMO layer is dropped when it was received longer ago than this (Q22)
MAX_SUMO_SEGMENTS = 5000
MAX_SUMO_POINTS = 200  # of a SUMO segment's line
MAX_SUMO_BODY = 2 * 1024 * 1024  # 5000 segments don't fit the hub's usual 256 KB

cameras = {}  # id -> {name, lat, lon, origin, H, frame_size, lanes, segments}
segments = {}  # id -> {id, name, cam, line: [[lat, lon], ...], lanes: [lane]}; a lane: {pts, cum, length, box}
samples = {}  # segment id -> deque of (received_at, vehicles, queue, blocked), the last WINDOW_S seconds
frames = {}  # camera id -> (received_at of its last frame, its feed)
sumo = {}  # the SUMO layer, replaced whole by each PUT /api/trafficmap/sumo: {"at": received_at, "segments": [...]}


# --- geometry ------------------------------------------------------------------------------------------------------

def to_m(origin, lat, lon):
    """East and north metres of a lat/lon around the origin [lat, lon] (cam2map.geo.latlon_to_m)."""
    return (math.radians(lon - origin[1]) * R * math.cos(math.radians(origin[0])), math.radians(lat - origin[0]) * R)


def to_latlon(origin, x, y):
    """(lat, lon) of a point x, y metres east and north of the origin (cam2map.geo.m_to_latlon)."""
    return (origin[0] + math.degrees(y / R), origin[1] + math.degrees(x / (R * math.cos(math.radians(origin[0])))))


def project(H, u, v):
    """Metres east and north of the pixel (u, v) through the homography H, or None when w <= 0 (not on the ground)."""
    w = H[2][0] * u + H[2][1] * v + H[2][2]
    if w <= 0:
        return None
    return (H[0][0] * u + H[0][1] * v + H[0][2]) / w, (H[1][0] * u + H[1][1] * v + H[1][2]) / w


def closest(px, py, a, b):
    """(distance from the point to the segment a-b, how far along it, from 0 to 1, the nearest point is)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / n))
    return math.hypot(px - a[0] - t * dx, py - a[1] - t * dy), t


def nearest(lane, x, y):
    """(distance, metres from the lane's start) of the point of the lane nearest to x, y."""
    best = (math.inf, 0.0)
    pts, cum = lane["pts"], lane["cum"]
    for i in range(len(pts) - 1):
        d, t = closest(x, y, pts[i], pts[i + 1])
        if d < best[0]:
            best = (d, cum[i] + t * (cum[i + 1] - cum[i]))
    return best


def snap(cam, x, y):
    """(lane, metres from its start) of the camera's lane nearest to x, y within SNAP_M, else None."""
    best = None
    for lane in cam["lanes"]:
        x0, y0, x1, y1 = lane["box"]
        if x < x0 - SNAP_M or x > x1 + SNAP_M or y < y0 - SNAP_M or y > y1 + SNAP_M:
            continue
        d, along = nearest(lane, x, y)
        if d <= SNAP_M and (best is None or d < best[0]):
            best = (d, lane, along)
    return best and (best[1], best[2])


def simplify(points):
    """Douglas-Peucker: the indices of the fewest points of [(x, y)] that keep the rest within a tolerance that starts
    at 0.5 m and doubles until at most MAX_POINTS are left."""
    n = len(points)
    tolerance = 0.5
    while True:
        keep = [False] * n
        keep[0] = keep[-1] = True
        todo = [(0, n - 1)]
        while todo:
            i, j = todo.pop()
            far, at = 0.0, None
            for k in range(i + 1, j):
                d = closest(*points[k], points[i], points[j])[0]
                if d > far:
                    far, at = d, k
            if at is not None and far > tolerance:
                keep[at] = True
                todo += [(i, at), (at, j)]
        kept = [k for k in range(n) if keep[k]]
        if len(kept) <= MAX_POINTS:
            return kept
        tolerance *= 2


# --- loading -------------------------------------------------------------------------------------------------------

def lane_of(origin, line):
    """A lane from its GeoJSON [lon, lat] points: metres around the camera's origin, running length, bounding box."""
    pts = [to_m(origin, lat, lon) for lon, lat in line]
    if len(pts) < 2:
        raise ValueError("a lane needs 2 points")
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    xs, ys = zip(*pts)
    return {"pts": pts, "cum": cum, "length": cum[-1], "box": (min(xs), min(ys), max(xs), max(ys))}


def drawn_line(origin, coordinates):
    """The segment's geometry as [lat, lon] pairs to 5 decimals (the API's order, the reverse of GeoJSON), at most
    MAX_POINTS (the export already keeps to that; a file with more is simplified), without repeated points."""
    if len(coordinates) > MAX_POINTS:
        coordinates = [coordinates[i] for i in simplify([to_m(origin, lat, lon) for lon, lat in coordinates])]
    line = [[round(lat, 5), round(lon, 5)] for lon, lat in coordinates]
    return [p for k, p in enumerate(line) if k == 0 or p != line[k - 1]]


def load(directory=None):
    """(Re)reads <id>.json for every camera and segments.geojson from `directory`: TRAFFICMAP_DIR, else hub/cams.
    What can't be read is skipped with a line in the log, so a bad file costs a camera, not the hub."""
    directory = Path(directory or os.environ.get("TRAFFICMAP_DIR") or DEFAULT_DIR)
    for state in (cameras, segments, samples, frames, sumo):
        state.clear()
    for path in sorted(directory.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            H = [[float(x) for x in row] for row in doc["H"]]
            if len(H) != 3 or any(len(row) != 3 for row in H):
                raise ValueError("H is not 3x3")
            cameras[str(doc["id"])] = {
                "name": doc["name"], "lat": float(doc["lat"]), "lon": float(doc["lon"]),
                "origin": [float(doc["origin"][0]), float(doc["origin"][1])], "H": H,
                "frame_size": list(doc["frame_size"]), "lanes": [], "segments": []}
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            print(f"trafficmap: skipped {path.name}: {type(e).__name__}: {e}", flush=True)
    try:
        features = json.loads((directory / "segments.geojson").read_text(encoding="utf-8"))["features"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"trafficmap: no segments from {directory}: {type(e).__name__}: {e}", flush=True)
        features = []
    for feature in features:
        try:
            props = feature["properties"]
            cam = cameras.get(props["cam"])
            if cam is None:  # a camera that wasn't loaded
                continue
            lanes = [lane_of(cam["origin"], lane["line"]) for lane in props["lanes"]]
            segment = {"id": props["id"], "name": props["name"], "cam": props["cam"],
                       "line": drawn_line(cam["origin"], feature["geometry"]["coordinates"]), "lanes": lanes}
        except (ValueError, KeyError, TypeError) as e:
            print(f"trafficmap: skipped a segment: {type(e).__name__}: {e}", flush=True)
            continue
        segments[segment["id"]] = segment
        samples[segment["id"]] = deque()
        cam["segments"].append(segment["id"])
        cam["lanes"] += lanes
    print(f"trafficmap: {len(cameras)} cameras, {len(segments)} segments from {directory}", flush=True)


# --- detections in -------------------------------------------------------------------------------------------------

def number(value):
    """A real JSON number of sane size (not a bool). NaN, infinities and integers too big for a float fail the
    comparison; math.isfinite would raise on the integers."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and -1e9 < value < 1e9


def vehicle(box):
    """(u, v, class) of a box worth counting, else None. A box is [x1, y1, x2, y2, class, score]; the ground point is
    its bottom centre (map's documented bias)."""
    if not isinstance(box, (list, tuple)) or len(box) < 6:
        return None
    x1, y1, x2, y2, cls, score = box[:6]
    if not (isinstance(cls, str) and cls in LENGTH_M and all(number(v) for v in (x1, y1, x2, y2, score))):
        return None
    return ((x1 + x2) / 2, y2, cls) if score >= MIN_SCORE else None


def lane_queue(cars, length):
    """(queue, blocked) of one lane: perception's rule (perception perception/queue.py). `cars` is
    [(metres from the lane's downstream end, class)]. Walking back from the end, the queue stops at the first vehicle
    more than GAP_M beyond the rear of those before it; the lane is blocked when the queue reaches within GAP_M of its
    start."""
    queue, rear = 0, 0.0
    for d, cls in sorted(cars):
        if d - rear > GAP_M:
            break
        queue += 1
        rear = max(rear, d + LENGTH_M[cls])
    return queue, queue > 0 and rear >= length - GAP_M


def add(record, received_at):
    """Takes a `detections` record received at `received_at` (epoch seconds) and gives every segment of its camera a
    sample, zeros included. A record that is not for a loaded camera, has no list of boxes, or whose frame size isn't
    the one the camera was calibrated on is ignored; so is any box that is malformed, scores under MIN_SCORE, is not a
    car, motorcycle, bus or truck, has no ground position (w <= 0) or is farther than SNAP_M from every lane."""
    cam_id = record.get("source")
    cam = cameras.get(cam_id) if isinstance(cam_id, str) else None
    boxes, size = record.get("boxes"), record.get("frame_size")
    if cam is None or record.get("event") != "detections" or not isinstance(boxes, list):
        return
    if size is not None and size != cam["frame_size"]:
        return
    cars = {}  # id(lane) -> [(metres from the lane's downstream end, class)]
    for box in boxes:
        found = vehicle(box)
        ground = found and project(cam["H"], found[0], found[1])
        hit = ground and snap(cam, *ground)
        if hit:
            lane, along = hit
            cars.setdefault(id(lane), []).append((lane["length"] - along, found[2]))
    for segment_id in cam["segments"]:
        vehicles, queue, blocked = 0, 0, False
        for lane in segments[segment_id]["lanes"]:
            on_lane = cars.get(id(lane), [])
            lane_q, lane_blocked = lane_queue(on_lane, lane["length"])
            lane_blocked = lane_blocked and lane["length"] >= MIN_BLOCKED_LANE_M  # a short clipped lane is always full
            vehicles, queue, blocked = vehicles + len(on_lane), queue + lane_q, blocked or lane_blocked
        window = samples[segment_id]
        window.append((received_at, vehicles, queue, blocked))
        while received_at - window[0][0] >= WINDOW_S:
            window.popleft()
    feed = record.get("feed")
    frames[cam_id] = (received_at, feed if feed in FEEDS else "live")


# --- the map out ---------------------------------------------------------------------------------------------------

def level(queue, blocked):
    if blocked or queue >= 20:
        return "blocked"
    return "free" if queue < 4 else "slow" if queue < 10 else "jam"


def parse_bbox(text):
    """'minLat,minLon,maxLat,maxLon' as four finite floats with each min below its max; None when there is none."""
    if text is None:
        return None
    try:
        box = tuple(float(part) for part in text.split(","))
    except ValueError:
        box = ()
    if len(box) != 4 or not all(math.isfinite(v) for v in box) or not (box[0] < box[2] and box[1] < box[3]):
        raise ValueError("bbox must be minLat,minLon,maxLat,maxLon: four finite numbers, each min below its max")
    return box


def inside(bbox, lat, lon):
    return bbox[0] <= lat <= bbox[2] and bbox[1] <= lon <= bbox[3]


def set_sumo(doc, received_at):
    """Replaces the whole SUMO layer with a validated PUT body {generated_at, segments: [{id, line, level, queue?}]}
    received at `received_at` (epoch seconds); 400 on bad input. Lines are [lat, lon] to 5 decimals."""
    store.check(isinstance(doc, dict), "body must be a JSON object {generated_at, segments}")
    store.check(isinstance(doc.get("generated_at"), str) and doc["generated_at"], "generated_at must be a time string")
    items = doc.get("segments")
    store.check(isinstance(items, list) and len(items) <= MAX_SUMO_SEGMENTS,
                f"segments must be a list of at most {MAX_SUMO_SEGMENTS} {{id, line, level, queue?}}")
    layer, seen = [], set()
    for i, item in enumerate(items):
        what = f"segments[{i}]"
        store.check(isinstance(item, dict), f"{what} must be an object {{id, line, level, queue?}}")
        seg_id, line, queue = item.get("id"), item.get("line"), item.get("queue")
        store.check(isinstance(seg_id, str) and 0 < len(seg_id) <= 128,
                    f"{what}.id must be a string of 1 to 128 characters")
        store.check(seg_id not in seen, f"{what}.id {seg_id[:40]} is repeated")
        seen.add(seg_id)
        store.check(isinstance(line, list) and 2 <= len(line) <= MAX_SUMO_POINTS
                    and all(store.is_point(p) for p in line),
                    f"{what}.line must be 2 to {MAX_SUMO_POINTS} [lat, lon] pairs")
        (lat0, lat1), (lon0, lon1) = store.LAT_RANGE, store.LON_RANGE
        store.check(all(lat0 <= lat <= lat1 and lon0 <= lon <= lon1 for lat, lon in line),
                    f"{what}.line must lie in the Bangkok area")
        store.check(item.get("level") in SUMO_LEVELS, f"{what}.level must be one of " + ", ".join(SUMO_LEVELS))
        store.check(queue is None or (store.number(queue) is not None and queue >= 0),
                    f"{what}.queue must be a number, 0 or more, or left out")
        layer.append({"id": seg_id, "line": [[round(lat, 5), round(lon, 5)] for lat, lon in line],
                      "level": item["level"], "queue": round(queue or 0)})
    sumo.clear()
    sumo.update(at=received_at, segments=layer)


def camera_road_ids(listed):
    """The ids a SUMO segment can have to be the same road as one of these camera segments: the camera segment's own id
    (`<cam>:<edge>`) or its SUMO edge id (`<edge>`, what the planner's sim knows)."""
    ids = set()
    for segment in listed:
        ids.add(segment["id"])
        ids.add(segment["id"].partition(":")[2] or segment["id"])
    return ids


def snapshot(bbox=None, now=None):
    """The traffic map at `now` (epoch seconds, default the clock), limited to a bbox (minLat, minLon, maxLat, maxLon)
    if given: segments with a line point inside and cameras inside. Per segment over its window, vehicles is the
    median of the per-frame counts and queue the 75th percentile of the per-frame queues (not the maximum: one noisy
    frame must not set the level for a minute; Q18); it is blocked when blocked in at least half the frames or its
    queue reaches 20."""
    now = time.time() if now is None else now
    ages = {cam_id: round(max(0.0, now - frames[cam_id][0])) for cam_id in frames}
    listed = []
    for segment in segments.values():
        age = ages.get(segment["cam"])
        if age is None or age > STALE_S or (bbox and not any(inside(bbox, *p) for p in segment["line"])):
            continue
        window = samples[segment["id"]]
        queues = sorted(s[2] for s in window)
        queue = queues[int(0.75 * len(queues))]  # 75th percentile: sorted value at index floor(0.75 n), no interpolation
        blocked = 2 * sum(s[3] for s in window) >= len(window) or queue >= 20
        listed.append({"id": segment["id"], "name": segment["name"], "line": segment["line"],
                       "level": level(queue, blocked), "queue": queue,
                       "vehicles": round(statistics.median(s[1] for s in window)), "cam": segment["cam"],
                       "age_s": age, "source": "camera"})
    if sumo and now - sumo["at"] <= SUMO_STALE_S:
        # the same road as a camera segment (see camera_road_ids) is the camera's, whether or not the bbox shows it
        roads = camera_road_ids(s for s in segments.values() if ages.get(s["cam"], STALE_S + 1) <= STALE_S)
        age = round(max(0.0, now - sumo["at"]))
        listed += [{"id": s["id"], "name": "", "line": s["line"], "level": s["level"], "queue": s["queue"],
                    "vehicles": 0, "cam": "", "age_s": age, "source": "sumo"}
                   for s in sumo["segments"]
                   if s["id"] not in roads and (not bbox or any(inside(bbox, *p) for p in s["line"]))]
    return {
        "generated_at": datetime.fromtimestamp(now, BKK).isoformat(timespec="seconds"),
        "window_s": WINDOW_S,
        "source": "sumo" if any(s["source"] == "sumo" for s in listed)
        else "replay" if listed and {frames[s["cam"]][1] for s in listed} == {"replay"} else "live",
        "segments": listed,
        "cameras": [{"id": cam_id, "name": cam["name"], "lat": cam["lat"], "lon": cam["lon"],
                     "online": cam_id in ages and ages[cam_id] <= ONLINE_S, "age_s": ages.get(cam_id)}
                    for cam_id, cam in sorted(cameras.items()) if not bbox or inside(bbox, cam["lat"], cam["lon"])],
    }


router = APIRouter()


@router.get("/api/trafficmap")
async def get_trafficmap(request: Request):
    try:
        bbox = parse_bbox(request.query_params.get("bbox"))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return snapshot(bbox)


@router.put("/api/trafficmap/sumo")
async def put_sumo(request: Request):
    """The planner's sim writes its segment levels here (Q22); each PUT replaces the whole layer."""
    set_sumo(await store.read_json(request, MAX_SUMO_BODY), time.time())
    return {"ok": True, "segments": len(sumo["segments"])}

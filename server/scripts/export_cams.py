#!/usr/bin/env python3
"""Exports the map geometry and calibration the hub needs for the traffic map (H3) into hub/cams/:

    <id>.json         per camera: name, position, the calibration (H maps a pixel of the 352x288 frame to east/north
                      metres around `origin`) and 8 [u, v, lat, lon] rows to test the hub's own projection against
    segments.geojson  the road lanes each camera sees (SUMO net of the Hua Chiew corridor), clipped to its ground
                      footprint within 100 m, one feature per edge, every coordinate [lon, lat]

    python scripts/export_cams.py

Needs numpy, cv2, pandas, yaml and sumolib (the hub's own venv has none of them, which is why the output is committed).
Cameras: every planner calib/<id>.yaml with `reviewed: true`. It reads planner (calibrations, cams/),
map (cam2map, the net) and perception (data/raw/<id>/camera.json) and changes none of them. What it
writes is map geometry and calibration only, no frames.
"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # planner/, map/ and perception/ are read-only here: leave no __pycache__ in them

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "hub" / "cams"


def sibling(name):
    """Another RETINA folder (planner/, map/, perception/), a sibling of hub/ or of one of its parents."""
    for parent in ROOT.parents:
        if (parent / name).is_dir():
            return parent / name
    raise SystemExit(f"{name} not found next to {ROOT}")


PLANNER, MAP, PERCEPTION = sibling("planner"), sibling("map"), sibling("perception")
sys.path[:0] = [str(PLANNER), str(MAP)]

import numpy as np  # noqa: E402
import sumolib  # noqa: E402
from cam2map.geo import image_to_latlon  # noqa: E402
from cams import geo  # noqa: E402
from cams.calib_ui import footprint  # noqa: E402

NET = MAP / "sumo" / "groups" / "huachiew" / "huachiew.net.xml"
FRAME = [352, 288]
FAR_M = 100.0  # the camera sync zone of planner cams/sync.py
DENSE_M = 0.9  # lane shapes are cut into steps of at most this: every second point is then within 2 m after rounding
MIN_RUN_M = 5.0  # a stretch of lane shorter than this inside the footprint is dropped
MAX_POINTS = 20  # of the line that draws an edge
CHECK_PIXELS = [(20, 150), (330, 150), (100, 185), (250, 185), (175, 230), (20, 285), (175, 285), (330, 285)]


# --- lanes and the footprint ------------------------------------------------------------------------------------------

def ground(lane):
    """map scripts/replay_sumo.py, copied (that script parses its arguments on import): a lane that allows
    passenger cars and is not on an elevated motorway or trunk road."""
    e = lane.getEdge()
    hw = e.getType().removeprefix("highway.")
    elevated = e.getParam("bridge", "no") != "no" or int(e.getParam("layer", "0")) > 0
    return lane.allows("passenger") and not (hw.startswith(("motorway", "trunk")) and elevated)


def densify(shape, step=DENSE_M):
    """The polyline with extra points so that no two neighbours are more than `step` apart."""
    pts = [shape[0]]
    for a, b in zip(shape[:-1], shape[1:]):
        k = max(1, math.ceil(math.dist(a, b) / step))
        pts += [a + (b - a) * (i / k) for i in range(1, k + 1)]
    return np.array(pts)


def inside(polygon, pts):
    """Which of pts (n, 2) lie inside the polygon (m, 2): the even-odd rule."""
    x, y = pts[:, 0], pts[:, 1]
    odd = np.zeros(len(pts), bool)
    j = len(polygon) - 1
    for i in range(len(polygon)):
        (xi, yi), (xj, yj) = polygon[i], polygon[j]
        if yi != yj:
            odd ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
        j = i
    return odd


def length(pts):
    return float(np.hypot(*np.diff(pts, axis=0).T).sum())


def clip(lane, polygon):
    """The longest stretch of the lane inside the polygon, in driving direction (so its last point is downstream), as
    points at most DENSE_M apart; None if there is none of at least MIN_RUN_M."""
    shape = np.array(lane.getShape())[:, :2]
    if (shape.max(0) < polygon.min(0)).any() or (shape.min(0) > polygon.max(0)).any():
        return None
    dense = densify(shape)
    flags = inside(polygon, dense)
    best, i = None, 0
    while i < len(dense):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(dense) and flags[j + 1]:
            j += 1
        if best is None or length(dense[i:j + 1]) > length(best):
            best = dense[i:j + 1]
        i = j + 1
    return best if best is not None and length(best) >= MIN_RUN_M else None


def simplify(pts, tolerance):
    """Douglas-Peucker: the fewest points of pts (n, 2) that keep every other point within `tolerance` of the line."""
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    todo = [(0, len(pts) - 1)]
    while todo:
        i, j = todo.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        t = np.clip(((pts[i + 1:j] - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        d = np.hypot(*(pts[i + 1:j] - (a + t[:, None] * ab)).T)
        k = int(d.argmax())
        if d[k] > tolerance:
            keep[i + 1 + k] = True
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[keep]


def thin(pts):
    """Every second point, and the last: with steps of at most DENSE_M, neighbours are then at most 2 m apart."""
    return pts[::2] if len(pts) % 2 else np.vstack([pts[::2], pts[-1:]])


def lonlat(net, pts):
    out = []
    for x, y in pts:
        lon, lat = net.convertXY2LonLat(float(x), float(y))
        out.append([round(lon, 6), round(lat, 6)])
    return out


def segments(net, cam_id, polygon):
    """One GeoJSON feature per edge that keeps a lane inside the polygon, and (name, lanes, metres) to print."""
    features, report = [], []
    for edge in sorted(net.getEdges(), key=lambda e: e.getID()):
        kept = []
        for lane in edge.getLanes():
            run = clip(lane, polygon) if ground(lane) else None
            if run is not None:
                kept.append((lane.getIndex(), run))
        if not kept:
            continue
        kept.sort(key=lambda lane: lane[0])
        middle = kept[len(kept) // 2][1]  # of the lanes kept, ordered by index
        tolerance = 0.5
        while len(line := simplify(middle, tolerance)) > MAX_POINTS:
            tolerance *= 2
        lanes = [{"index": index, "line": lonlat(net, thin(run))} for index, run in kept]
        features.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": lonlat(net, line)},
                         "properties": {"id": f"{cam_id}:{edge.getID()}", "cam": cam_id, "edge": edge.getID(),
                                        "name": edge.getName() or "", "lanes": lanes}})
        report.append((edge.getName() or "", edge.getID(), len(kept), length(middle)))
    return features, report


# --- cameras ------------------------------------------------------------------------------------------------------------

def skip_reason(calib, source):
    if calib.get("reviewed") is not True:
        return "reviewed is not true"
    if source is None:
        return "no camera.json in perception data/raw"
    if source.get("frame_size") != FRAME:
        return f"camera.json frame size is {source.get('frame_size')}, not {FRAME}"
    if not calib.get("pose") and len(calib.get("points", [])) < 4:
        return "no pose and fewer than 4 calibration points"
    return None


def camera_doc(cam_id, calib, source, H):
    origin = [float(calib["origin"][0]), float(calib["origin"][1])]
    check = []
    for u, v in CHECK_PIXELS:
        if H[2] @ [u, v, 1.0] <= 0:
            raise SystemExit(f"{cam_id}: pixel ({u}, {v}) is not on the ground in front of the camera")
        lat, lon = image_to_latlon(H, origin, float(u), float(v))
        check.append([u, v, round(float(lat), 8), round(float(lon), 8)])
    return {"id": cam_id, "name": source["name_th"], "lat": source["lat"], "lon": source["lon"], "origin": origin,
            "H": H.tolist(), "frame_size": FRAME, "check": check}


def write_camera(doc):
    lines = [f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}" for key, value in doc.items()]
    (OUT / f"{doc['id']}.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def write_segments(features):
    body = ",\n".join(json.dumps(f, ensure_ascii=False, separators=(",", ":")) for f in features)
    (OUT / "segments.geojson").write_text('{"type":"FeatureCollection","features":[\n' + body + "\n]}\n",
                                          encoding="utf-8")


def main():
    cameras = {}
    for path in sorted((PLANNER / "calib").glob("*.yaml")):
        cam_id = path.stem
        calib = geo.load(cam_id)
        source_file = PERCEPTION / "data" / "raw" / cam_id / "camera.json"
        source = json.loads(source_file.read_text(encoding="utf-8")) if source_file.is_file() else None
        reason = skip_reason(calib, source)
        if reason:
            print(f"skip {cam_id}: {reason}")
        else:
            cameras[cam_id] = (calib, source)
    if not cameras:
        raise SystemExit("no reviewed calibration to export")
    net = sumolib.net.readNet(str(NET), withInternal=False)
    OUT.mkdir(parents=True, exist_ok=True)
    features = []
    for cam_id, (calib, source) in cameras.items():
        H = geo.homography(calib)
        doc = camera_doc(cam_id, calib, source, H)
        write_camera(doc)
        ring = footprint(H, doc["origin"], far_m=FAR_M)  # [lat, lon]
        polygon = np.array([net.convertLonLat2XY(lon, lat) for lat, lon in ring])
        found, report = segments(net, cam_id, polygon)
        features += found
        print(f"{cam_id} {doc['name']}: {len(found)} segments")
        for name, edge_id, lanes, metres in report:
            print(f"  {name or '(no name)'}  [{edge_id}]  {lanes} lane{'s' if lanes != 1 else ''}  {metres:.1f} m")
    write_segments(features)
    print(f"wrote {len(cameras)} camera file(s) and {len(features)} segments to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

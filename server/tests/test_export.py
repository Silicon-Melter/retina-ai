"""H3a checks: the camera export in hub/cams/ (scripts/export_cams.py), read as files. Standard library only: the
script needs numpy, sumolib and the planner/, map/ and perception/ folders, so the tests don't run it, they check what it wrote.

Per camera <id>.json: the calibration (H maps a pixel of the 352x288 frame to east/north metres around `origin`) and
8 [u, v, lat, lon] rows the hub's own projection will be tested against. segments.geojson: the road lanes in view of
each camera, clipped to its ground footprint. All map geometry and calibration, no frames.
"""
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CAMS = ROOT / "hub" / "cams"
KEYS = ["id", "name", "lat", "lon", "origin", "H", "frame_size", "check"]
LAT_RANGE, LON_RANGE = (13.0, 14.5), (100.0, 101.5)
R = 6378137.0  # map cam2map.geo: equirectangular metres around the origin
TOLERANCE_PX = 2
FAR_M = 100.0  # how far from its origin a camera's footprint reaches (planner's sync zone)


def exported():
    """{id: camera json}; fails (rather than passing on nothing) when the export hasn't been run."""
    cams = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(CAMS.glob("*.json"))}
    assert cams, "no hub/cams/<id>.json: run scripts/export_cams.py"
    return cams


def segments():
    path = CAMS / "segments.geojson"
    assert path.is_file(), "no hub/cams/segments.geojson: run scripts/export_cams.py"
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def finite(*values):
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)


def to_metres(origin, lat, lon):
    return (math.radians(lon - origin[1]) * R * math.cos(math.radians(origin[0])), math.radians(lat - origin[0]) * R)


def apply(H, u, v):
    p = [H[r][0] * u + H[r][1] * v + H[r][2] for r in range(3)]
    return p[0] / p[2], p[1] / p[2]


def det(H):
    (a, b, c), (d, e, f), (g, h, i) = H
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def inverse(H):
    (a, b, c), (d, e, f), (g, h, i) = H
    k = det(H)
    return [[(e * i - f * h) / k, (c * h - b * i) / k, (b * f - c * e) / k],
            [(f * g - d * i) / k, (a * i - c * g) / k, (c * d - a * f) / k],
            [(d * h - e * g) / k, (b * g - a * h) / k, (a * e - b * d) / k]]


def to_pixel(cam, lat, lon):
    """(u, v, w) of a lat/lon through the inverse of the camera's H; w <= 0 means behind the camera."""
    x, y = to_metres(cam["origin"], lat, lon)
    p = [row[0] * x + row[1] * y + row[2] for row in inverse(cam["H"])]
    return p[0] / p[2], p[1] / p[2], p[2]


def in_area(lat, lon):
    return LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LON_RANGE[0] <= lon <= LON_RANGE[1]


def distance_m(a, b):
    """Metres between two [lon, lat] points."""
    x, y = to_metres((a[1], a[0]), b[1], b[0])
    return math.hypot(x, y)


# --- hub/cams/<id>.json ---------------------------------------------------------------------------------------------

def test_the_cameras_are_exported():
    assert "1768" in exported()  # the one calibration reviewed so far


def test_a_camera_file_has_its_keys_a_finite_3x3_H_and_8_check_rows():
    for cam_id, cam in exported().items():
        assert list(cam) == KEYS, cam_id
        assert cam["id"] == cam_id and isinstance(cam["id"], str)
        assert isinstance(cam["name"], str) and cam["name"]
        assert finite(cam["lat"], cam["lon"]) and in_area(cam["lat"], cam["lon"])
        assert len(cam["origin"]) == 2 and finite(*cam["origin"]) and in_area(*cam["origin"])
        assert len(cam["H"]) == 3 and all(len(row) == 3 and finite(*row) for row in cam["H"]), cam_id
        assert cam["frame_size"] == [352, 288]
        assert len(cam["check"]) == 8, cam_id
        for row in cam["check"]:
            assert len(row) == 4 and finite(*row)
            u, v, lat, lon = row
            assert 20 <= u <= 330 and 150 <= v <= 285 and in_area(lat, lon), (cam_id, row)
        assert len({(u, v) for u, v, _, _ in cam["check"]}) == 8, "8 different pixels"
        assert abs(det(cam["H"])) > 1e-12, f"{cam_id}: H can't be inverted"


def test_the_camera_position_and_name_are_those_of_camera_json():
    sources = [p / "perception" / "data" / "raw" for p in ROOT.parents if (p / "perception" / "data" / "raw").is_dir()]
    if not sources:
        pytest.skip("no perception/data/raw (the recorded cameras' camera.json files are not published)")
    for cam_id, cam in exported().items():
        source = json.loads((sources[0] / cam_id / "camera.json").read_text(encoding="utf-8"))
        assert (cam["lat"], cam["lon"]) == (source["lat"], source["lon"]), cam_id
        assert cam["name"] == source["name_th"], cam_id


def test_the_check_rows_follow_from_H_and_origin():
    for cam_id, cam in exported().items():
        for u, v, lat, lon in cam["check"]:
            x, y = apply(cam["H"], u, v)
            want_lat = cam["origin"][0] + math.degrees(y / R)
            want_lon = cam["origin"][1] + math.degrees(x / (R * math.cos(math.radians(cam["origin"][0]))))
            assert (lat, lon) == pytest.approx((want_lat, want_lon), abs=1e-7), (cam_id, u, v)


def test_the_check_pixels_are_on_the_ground_in_front_of_the_camera():
    for cam_id, cam in exported().items():
        for u, v, lat, lon in cam["check"]:
            back_u, back_v, w = to_pixel(cam, lat, lon)
            assert w > 0 and (back_u, back_v) == pytest.approx((u, v), abs=0.05), (cam_id, u, v)


# --- hub/cams/segments.geojson --------------------------------------------------------------------------------------

def test_segments_are_well_formed():
    cams = exported()
    features = segments()
    assert features, "no segments"
    ids = set()
    for feature in features:
        assert feature["type"] == "Feature"
        props = feature["properties"]
        assert sorted(props) == ["cam", "edge", "id", "lanes", "name"], props.get("id")
        assert props["cam"] in cams and props["id"] == f"{props['cam']}:{props['edge']}"
        assert props["id"] not in ids
        ids.add(props["id"])
        assert isinstance(props["name"], str)
        assert props["lanes"], props["id"]
        assert [lane["index"] for lane in props["lanes"]] == sorted({lane["index"] for lane in props["lanes"]})
        geometry = feature["geometry"]
        assert geometry["type"] == "LineString" and 2 <= len(geometry["coordinates"]) <= 20, props["id"]
        for lon, lat in geometry["coordinates"]:
            assert in_area(lat, lon) and (lon, lat) == (round(lon, 6), round(lat, 6)), props["id"]
        for lane in props["lanes"]:
            assert isinstance(lane["index"], int) and len(lane["line"]) >= 2
            for lon, lat in lane["line"]:
                assert in_area(lat, lon) and (lon, lat) == (round(lon, 6), round(lat, 6)), props["id"]


def test_every_camera_has_segments():
    cams = exported()
    seen = {f["properties"]["cam"] for f in segments()}
    assert seen == set(cams)


def test_a_lane_has_points_at_most_2_m_apart_and_the_edge_is_drawn_from_its_middle_lane():
    for feature in segments():
        props = feature["properties"]
        for lane in props["lanes"]:
            gaps = [distance_m(a, b) for a, b in zip(lane["line"], lane["line"][1:])]
            assert max(gaps) <= 2.0, (props["id"], lane["index"], max(gaps))
        middle = props["lanes"][len(props["lanes"]) // 2]["line"]
        coordinates = feature["geometry"]["coordinates"]
        assert coordinates[0] == middle[0] and coordinates[-1] == middle[-1], props["id"]


def test_every_lane_point_lies_in_the_footprint_of_its_camera():
    """Ground truth from the exported H: the lane point projects into the 352x288 frame, in front of the camera, and
    is within 100 m of the origin (a frame sees the ground to the horizon, the footprint stops at 100 m)."""
    cams = exported()
    checked = 0
    for feature in segments():
        props = feature["properties"]
        cam = cams[props["cam"]]
        for lane in props["lanes"]:
            for lon, lat in lane["line"] + feature["geometry"]["coordinates"]:
                u, v, w = to_pixel(cam, lat, lon)
                assert w > 0, (props["id"], lane["index"], lat, lon)
                assert -TOLERANCE_PX <= u <= 352 + TOLERANCE_PX, (props["id"], lane["index"], lat, lon, u)
                assert -TOLERANCE_PX <= v <= 288 + TOLERANCE_PX, (props["id"], lane["index"], lat, lon, v)
                assert math.hypot(*to_metres(cam["origin"], lat, lon)) <= FAR_M + 0.5, (props["id"], lat, lon)
                checked += 1
    assert checked > 100

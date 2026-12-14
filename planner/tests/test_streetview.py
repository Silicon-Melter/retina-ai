import numpy as np
import pytest
import requests

from cams import geo
from cams import streetview as sv


def test_angles():
    b, e = sv.angles(350.0, 5.0, 90.0, 640.0, 320.0)  # right edge of a 90 deg view: heading + 45
    assert abs(b - 35.0) < 1e-9 and abs(e - 5.0) < 1e-9
    b, e = sv.angles(90.0, 0.0, 60.0, 320.0, 0.0)  # top edge: pitch + fov / 2
    assert abs(b - 90.0) < 1e-9 and abs(e - 30.0) < 1e-9


def test_triangulate():
    x, miss, ahead = sv.triangulate([(0, 0, 45.0), (10, 0, 315.0), (5, -10, 0.0)])
    assert np.allclose(x, [5, 5]) and np.allclose(miss, 0) and all(ahead)
    _, _, ahead = sv.triangulate([(0, 0, 45.0), (10, 0, 135.0)])  # the second ray points away from (5, 5)
    assert ahead == [True, False]


def test_overlay_projection_matches_pose_homography():
    pose = sv.sv_pose({"e": 3.0, "n": -2.0}, heading=70.0, pitch=-10.0, fov=80.0)
    u, v = geo.project3d(pose, [[20.0, 5.0, 0.0]], (640, 640))
    x, y = geo.apply(geo.pose_homography(pose, (640, 640)), u, v)
    assert np.allclose([x[0], y[0]], [20.0, 5.0])
    _, v_up = geo.project3d(pose, [[20.0, 5.0, 1.0]], (640, 640))
    assert v_up[0] < v[0]  # a point 1 m up is higher in the image


def test_errors_never_carry_the_key(tmp_path, monkeypatch):
    key = "AIzaSECRET-123"
    f = tmp_path / "k"
    f.write_text(key + "\n")
    monkeypatch.setattr(sv, "KEY_FILE", f)

    def boom(url, params, timeout):
        raise requests.ConnectionError(f"Max retries exceeded with url: /maps/api/streetview?key={params['key']}")

    monkeypatch.setattr(sv.requests, "get", boom)
    with pytest.raises(sv.StreetViewError) as ei:
        sv.metadata(lat=13.7, lon=100.5)
    assert key not in str(ei.value) and ei.value.__cause__ is None and ei.value.__suppress_context__

    class Denied:
        status_code, text = 403, f"The provided API key {key} is invalid."

    monkeypatch.setattr(sv.requests, "get", lambda url, params, timeout: Denied())
    with pytest.raises(sv.StreetViewError) as ei:
        sv.metadata(lat=13.7, lon=100.5)
    assert key not in str(ei.value) and "403" in str(ei.value)


def test_find_panos_marks_user_photo_spheres(tmp_path, monkeypatch):
    monkeypatch.setattr(sv, "CACHE", tmp_path)
    monkeypatch.setattr(sv, "_meta", lambda cam: {"center": [13.75, 100.5]})
    calls = iter(range(100))

    def fake(lat, lon, radius):
        g = next(calls) % 2 == 0
        return {"pano_id": "G" if g else "U", "location": {"lat": lat, "lng": lon}, "date": "2024-04",
                "copyright": "© 2026 Google" if g else "© Someone"}

    monkeypatch.setattr(sv, "metadata", fake)
    ps = sv.find_panos(1, r_m=10, step=10)
    assert {p["pano_id"]: p["by"] for p in ps} == {"G": "google", "U": "user"}
    assert sv.name({"id": "p2", "date": "1970-08", "by": "user"}) == "p2 1970-08 user photo sphere"
    assert sv.name({"id": "p1", "date": "2024-04", "by": "google"}) == "p1 2024-04"

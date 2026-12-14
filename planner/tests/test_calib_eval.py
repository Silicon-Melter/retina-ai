from pathlib import Path
import pytest
import numpy as np

from cams import calib_eval, geo
from cams.calib_ui import _meta

# Satellite crops (data/sat/*.json, *.png) are not in the repository (imagery terms); make them with
# map/scripts/fetch_sat.py to run these tests.
_SAT = Path(__file__).resolve().parents[1] / "data" / "sat"
pytestmark = pytest.mark.skipif(not all((_SAT / f"{c}.json").exists() for c in (1506, 1768)),
                                reason="needs data/sat satellite crops (not in the repo)")


CAM = 1506
POSE = {"x": 0.0, "y": 0.0, "h": 9.0, "yaw": 80.0, "pitch": 22.0, "roll": 0.0, "f": 300.0, "aspect": 1.1}


def calib(**kw):
    return {"origin": _meta(CAM)["center"], "points": [], "pose": {**POSE, **kw}}


def test_identical_scores_zero():
    r = calib_eval.compare(CAM, calib(), calib())
    assert r["lane_px"]["median"] == 0 and r["ground_m"]["p90"] == 0 and r["same_lane"] == 1.0
    assert r["lane_coverage"] == 1.0 and r["detections_scored"] > 100


def test_shifted_camera_moves_every_ground_point_by_the_shift():
    ref, cand = calib(), calib(x=1.0)  # the camera 1 m east: every pixel's ground point moves 1 m east
    _, e, across, along, _, _ = calib_eval.ground_errors(CAM, cand, ref)
    assert np.allclose(e, 1.0) and np.allclose(np.hypot(across, along), 1.0)
    r = calib_eval.compare(CAM, cand, ref)
    assert r["lane_px"]["median"] > 0 and abs(r["ground_m"]["median"] - 1.0) < 1e-6


def test_noise_floor_of_exact_points_is_zero():
    origin = _meta(CAM)["center"]
    u, v = np.meshgrid([40.0, 120.0, 200.0, 280.0, 330.0], [170.0, 240.0])
    x, y = geo.apply(geo.pose_homography(POSE), u.ravel(), v.ravel())
    lat, lon = geo.m_to_latlon(origin, x, y)
    ref = {"origin": origin, "points": [{"px": [a, b], "latlon": [float(c), float(d)]}
                                        for a, b, c, d in zip(u.ravel(), v.ravel(), lat, lon)]}
    f = calib_eval.floor(CAM, ref, n=3)
    assert f["refits"] == 6 and f["lane_px_median"] < 0.05 and f["ground_m_median"] < 0.05

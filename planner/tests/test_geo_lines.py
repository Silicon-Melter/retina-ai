"""Line correspondences in the camera calibration: fit_full, item_errors, loo_items (synthetic ground-truth camera)."""
import numpy as np
import pytest

from cams.geo import (apply, fit_full, fit_oriented, homography, item_errors, latlon_to_m, loo_items, m_to_latlon,
                      pose_homography)

ORIGIN = [13.79192, 100.53784]
# Camera 83.5 m north / 11.65 m east of the origin, looking along compass 195 deg (so the origin is on the road
# axis ~45 m ahead). With h=10, pitch=12, f=400, aspect=1.45 the ground is visible from ~22 m to the horizon.
POSE = dict(x=11.65, y=83.5, h=10, yaw=195, pitch=12, roll=0, f=400, aspect=1.45)
H_TRUE = pose_homography(POSE)
G_TRUE = np.linalg.inv(H_TRUE)
FWD = np.array([np.sin(np.radians(195)), np.cos(np.radians(195))])  # road direction (ground, east/north)
RIGHT = np.array([np.cos(np.radians(195)), -np.sin(np.radians(195))])
CAM = np.array([POSE["x"], POSE["y"]])


def ground(s, o):
    """Road frame (s metres ahead of the camera, o metres to its right) -> local metres."""
    return CAM + np.outer(s, FWD) + np.outer(o, RIGHT)


def project(g):
    p = G_TRUE @ np.vstack([np.asarray(g).T, np.ones(len(g))])
    assert np.all(p[2] > 0)
    uv = (p[:2] / p[2]).T
    assert np.all((uv[:, 0] > 0) & (uv[:, 0] < 352) & (uv[:, 1] > 0) & (uv[:, 1] < 288)), uv
    return uv


def ll(g):
    return [list(map(float, c)) for c in zip(*m_to_latlon(ORIGIN, g[:, 0], g[:, 1]))]


def make_line(sat_g, cam_g, rng, n=None, noise=0.3):
    """sat_g: ground polyline (satellite trace). cam_g: ground polyline sampled at 3-6 points, a different stretch."""
    n = n or int(rng.integers(3, 7))
    px = project(cam_g[np.linspace(0, len(cam_g) - 1, n).round().astype(int)]) + rng.normal(0, noise, (n, 2))
    return {"px": px.tolist(), "latlon": ll(sat_g)}


def straight(a, b, n=60):
    return np.linspace(a, b, n)


def along(o, sat=(25, 80), cam=(35, 70), rng=None):
    s = lambda r: ground(np.linspace(*r, 60), np.full(60, o))  # noqa: E731
    return make_line(s(sat)[[0, -1]], s(cam), rng)


def across(s0, sat=(-6, 6), cam=(-4, 3), rng=None):
    g = lambda r: ground(np.full(60, s0), np.linspace(*r, 60))  # noqa: E731
    return make_line(g(sat)[[0, -1]], g(cam), rng)


def road_lines(rng, sat=(25, 80), cam=(35, 70)):
    return [along(o, sat, cam, rng) for o in (-4.8, -1.6, 1.6, 4.8)] + [across(35, rng=rng), across(55, rng=rng)]


def accuracy(H, rng, n=20):
    s, o = rng.uniform(25, 60, n), rng.uniform(-6, 6, n)
    g = ground(s, o)
    uv = project(g)
    x, y = apply(H, uv[:, 0], uv[:, 1])
    return np.hypot(x - g[:, 0], y - g[:, 1])


def check(err):
    assert np.median(err) < 0.5 and err.max() < 1.5, (np.median(err), err.max())
    return np.median(err), err.max()


def test_lines_only():
    rng = np.random.default_rng(1)
    H = fit_full([], road_lines(rng), ORIGIN)
    print("lines only", check(accuracy(H, rng)))


def test_satellite_traces_shorter_than_camera_traces():
    rng = np.random.default_rng(2)
    H = fit_full([], road_lines(rng, sat=(40, 60), cam=(30, 75)), ORIGIN)
    print("short satellite", check(accuracy(H, rng)))


def test_mixed_points_and_lines():
    rng = np.random.default_rng(3)
    g = ground(np.array([30., 40, 50]), np.array([-3., 4, 0]))
    pts = [{"px": p.tolist(), "latlon": c} for p, c in zip(project(g) + rng.normal(0, .3, (3, 2)), ll(g))]
    lines = [along(-1.6, rng=rng), across(45, rng=rng)]
    H = fit_full(pts, lines, ORIGIN)
    print("3 points + 2 lines", check(accuracy(H, rng)))


def test_curved_kerb():
    rng = np.random.default_rng(4)
    # arc of radius 25 m, bending right, kerb 7 m right of the road axis at its start
    th = np.linspace(0, 0.9, 60)
    arc = ground(30 + 25 * np.sin(th), 7 + 25 * (1 - np.cos(th)))
    sat = arc[np.linspace(0, 59, 6).round().astype(int)]
    kerb = make_line(sat, arc[8:50], rng, n=6)
    lines = [along(o, rng=rng) for o in (-4.8, -1.6, 1.6)] + [across(40, rng=rng), kerb]
    H = fit_full([], lines, ORIGIN)
    _, lerr = item_errors([], lines, ORIGIN, H)
    print("curved kerb line error", lerr[-1], "all", np.round(lerr, 2))
    assert lerr[-1] < 0.3


def test_only_parallel_lines_need_a_cross():
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError, match="across"):
        fit_full([], [along(o, rng=rng) for o in (-4.8, -1.6, 1.6, 4.8, 7)], ORIGIN)


def test_too_few_constraints():
    rng = np.random.default_rng(6)
    with pytest.raises(ValueError):
        fit_full([], [along(-1.6, rng=rng), across(40, rng=rng), across(50, rng=rng)], ORIGIN)  # 3 items
    g = ground(np.array([30., 40, 50]), np.array([-3., 4, 0]))
    pts = [{"px": p.tolist(), "latlon": c} for p, c in zip(project(g), ll(g))]
    with pytest.raises(ValueError):
        fit_full(pts, [], ORIGIN)  # 3 items, 6 equations
    two_vertex = [{"px": [[10, 10], [20, 20]], "latlon": ll(ground(np.array([30., 40]), np.array([0., 1])))}]
    with pytest.raises(ValueError):
        fit_full(pts[:2], two_vertex, ORIGIN)  # 3 items, 2*2 + 2 < 8


def test_homography_without_lines_is_unchanged():
    rng = np.random.default_rng(7)
    g = ground(rng.uniform(25, 60, 6), rng.uniform(-6, 6, 6))
    pts = [{"px": p.tolist(), "latlon": c} for p, c in zip(project(g) + rng.normal(0, .3, (6, 2)), ll(g))]
    calib = {"points": pts, "origin": ORIGIN}
    ref = fit_oriented(pts, ORIGIN)
    assert np.array_equal(homography(calib), ref)
    assert np.array_equal(homography({**calib, "lines": []}), ref)
    calib["lines"] = road_lines(rng)
    assert np.allclose(apply(homography(calib), 176, 150), apply(fit_full(pts, calib["lines"], ORIGIN), 176, 150))


def test_item_errors_loo_and_orientation():
    rng = np.random.default_rng(8)
    g = ground(np.array([30., 45, 60]), np.array([-3., 4, 0]))
    pts = [{"px": p.tolist(), "latlon": c} for p, c in zip(project(g) + rng.normal(0, .3, (3, 2)), ll(g))]
    lines = road_lines(rng)
    # a satellite trace moved 3 m sideways (along RIGHT), on the 2nd lane line
    bad = lines[1]
    shifted = np.stack(latlon_to_m(ORIGIN, *np.array(bad["latlon"]).T), axis=1) + 3 * RIGHT
    bad["latlon"] = ll(shifted)
    H = fit_full(pts, lines, ORIGIN)
    uv = np.array([p["px"] for p in pts] + [v for ln in lines for v in ln["px"]])
    assert np.all(H[2] @ np.vstack([uv.T, np.ones(len(uv))]) > 0)
    perr, lerr = item_errors(pts, lines, ORIGIN, H)
    ploo, lloo = loo_items(pts, lines, ORIGIN)
    assert (len(perr), len(lerr), len(ploo), len(lloo)) == (3, 6, 3, 6)
    print("shifted-line loo", np.round(lloo, 2), "points loo", np.round(ploo, 2), "fit errs", np.round(lerr, 2))
    assert lloo[1] > 2
    assert all(e < 1 for i, e in enumerate(lloo) if i != 1)
    assert all(e < 1 for e in ploo)


def test_behind_camera_is_none():
    rng = np.random.default_rng(9)
    H = fit_full([], road_lines(rng), ORIGIN)
    bad = [{"px": [[5, 20], [100, 10], [200, 5]], "latlon": ll(ground(np.array([30., 40]), np.array([0., 1])))}]
    # above the horizon the pixel maps behind the camera (w <= 0)
    assert item_errors([], bad, ORIGIN, H)[1] == [None]

"""Camera pixel <-> lat/lon <-> SUMO x, y for the Hua Chiew cameras: one ground-plane homography per camera.

The maths is map's `cam2map.geo` (read-only import from ../map). A calibration is
`calib/<id>.yaml`: point pairs (camera pixel in the 352x288 frame, lat/lon read off `data/sat/<id>.png`).
"""
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "map"))
from cam2map.geo import apply, fit, latlon_to_m, latlon_to_sat, loo_errors, m_to_latlon, sat_to_latlon  # noqa: E402,F401

CAMS = [1768]  # the only camera in use: the others (1506 1650 1159 1782 1039 1589 1439) were dropped 2026-11-03

# Cameras the calibration UI offers. 1654 (Pradiphat junction) is a separate vision showcase, not in the Hua Chiew
# SUMO model, so it stays out of CAMS (sync, detect); its calibration feeds the camera-to-map video in perception.
# Field cameras of our own (e.g. 9001): each has a config/site_<id>.yaml written by twin.site, a 1280x720 frame and no
# lane file; the twin aligns to them by position inside the calibration's footprint.
SITE_CAMS = sorted(int(p.stem[5:]) for p in (ROOT / "config").glob("site_*.yaml") if p.stem[5:].isdigit())
UI_CAMS = [*CAMS, 1654, *SITE_CAMS]
UI_LABELS = {1654: "showcase (view B)", **{c: "field site" for c in SITE_CAMS}}
FAR_M = 100.0  # a site camera's positions are used up to this far from its origin (calib `far_m` overrides)


def load(cam):
    return yaml.safe_load((ROOT / "calib" / f"{cam}.yaml").read_text())


def save(calib):
    (ROOT / "calib" / f"{calib['camera']}.yaml").write_text(yaml.safe_dump(calib, sort_keys=False, allow_unicode=True))


def fit_oriented(points, origin):
    """fit(), with the sign chosen so the calibration pixels map with w > 0. A homography is defined only up to
    scale, sign included; with the wrong sign latlon_to_image puts every visible ground point behind the camera."""
    H = fit(points, origin)
    uv1 = np.array([[*p["px"], 1.0] for p in points])
    return -H if np.median(uv1 @ H[2]) < 0 else H


def pose_homography(pose, frame=(352, 288)):
    """Image (u, v) -> local metres for a pinhole camera at pose: x, y (m east/north of the origin), h (m above the
    road), yaw (compass heading, deg), pitch (down tilt, deg), roll (deg), f (horizontal focal length, px; principal
    point at the frame centre), aspect (fy / fx, default 1: 352x288 CIF pixels are rarely square, ~1.09 from a 4:3
    source, ~1.45 from 16:9). No lens distortion. Oriented by construction: ground in front has w > 0."""
    K, R, C = camera(pose, frame)
    ground_to_image = K @ np.column_stack([R[:, 0], R[:, 1], -R @ C])
    return np.linalg.inv(ground_to_image)


def camera(pose, frame=(352, 288)):
    """(K, R, C) of a pose: intrinsics, world -> camera rotation (rows: right, down, forward), centre (m)."""
    yaw, pitch, roll = np.radians([pose["yaw"], pose["pitch"], pose["roll"]])
    fwd = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    right0 = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    right = np.cos(roll) * right0 + np.sin(roll) * np.cross(fwd, right0)
    R = np.stack([right, np.cross(fwd, right), fwd])
    K = np.array([[pose["f"], 0, frame[0] / 2], [0, pose["f"] * pose.get("aspect", 1.0), frame[1] / 2], [0, 0, 1]])
    return K, R, np.array([pose["x"], pose["y"], pose["h"]], float)


def project3d(pose, xyz, frame=(352, 288)):
    """Pixels (u, v) of 3D points (east, north, up metres around the origin); nan behind the camera."""
    K, R, C = camera(pose, frame)
    p = K @ R @ (np.atleast_2d(np.asarray(xyz, float)) - C).T
    w = np.where(p[2] > 1e-9, p[2], np.nan)
    return p[0] / w, p[1] / w


POSE_KEYS = ["x", "y", "h", "yaw", "pitch", "roll", "f", "aspect"]
POSE_BOUNDS = ([-300, -300, 2, -720, 1, -30, 50, 0.7], [300, 300, 60, 720, 89, 30, 3000, 1.7])


def fit_pose(points, origin, pose0, frame=(352, 288)):
    """Refine pose0 so the points' lat/lon reproject onto their pixels (least squares, px)."""
    from scipy.optimize import least_squares
    px = np.array([p["px"] for p in points], float)
    gx, gy = latlon_to_m(origin, *np.array([p["latlon"] for p in points], float).T)

    def resid(q):
        G = np.linalg.inv(pose_homography(dict(zip(POSE_KEYS, q)), frame))
        w = G[2, 0] * gx + G[2, 1] * gy + G[2, 2]
        w = np.where(w > 1e-3, w, 1e-3)  # behind the camera: pushed far off the frame
        return np.concatenate([(G[0, 0] * gx + G[0, 1] * gy + G[0, 2]) / w - px[:, 0],
                               (G[1, 0] * gx + G[1, 1] * gy + G[1, 2]) / w - px[:, 1]])

    q0 = np.clip([pose0.get(k, 1.0 if k == "aspect" else None) for k in POSE_KEYS], *POSE_BOUNDS)
    q = least_squares(resid, q0, bounds=POSE_BOUNDS, x_scale=[5, 5, 1, 5, 2, 2, 50, 0.05]).x
    out = dict(zip(POSE_KEYS, map(float, q)))
    out["yaw"] %= 360
    return out


def undistort(px, frame, k1):
    """Image points (N, 2) with the lens's barrel distortion taken out: the division model about the frame centre,
    r in half frame widths, p' = c + (p - c) / (1 + k1 r^2). k1 < 0 for a wide lens; 0 or None leaves the points."""
    px = np.asarray(px, float)
    if not k1:
        return px
    c, s = np.asarray(frame, float) / 2, frame[0] / 2
    d = (px - c) / s
    return c + s * d / (1 + k1 * (d * d).sum(-1, keepdims=True))


def distort(px, frame, k1):
    """Inverse of undistort: where a straightened point sits in the camera image."""
    px = np.asarray(px, float)
    if not k1:
        return px
    c, s = np.asarray(frame, float) / 2, frame[0] / 2
    u = (px - c) / s
    ru = np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    rd = (1 - np.sqrt(np.maximum(1 - 4 * k1 * ru * ru, 0))) / (2 * k1 * ru)
    return c + s * u * rd / ru


def straight(calib):
    """(points, lines) of a calibration with their camera pixels undistorted by its `k1` (as they are without one).
    Every homography of a calibration with k1 maps these straightened pixels, not the camera's."""
    k1, frame = calib.get("k1"), calib.get("frame", (352, 288))
    return ([{**p, "px": undistort(p["px"], frame, k1).tolist()} for p in calib.get("points") or []],
            [{**ln, "px": undistort(ln["px"], frame, k1).tolist()} for ln in calib.get("lines") or []])


def homography(calib):
    """Image (u, v) -> local metres (east, north) around calib['origin']: from the camera pose when the calibration
    has one, else from the point pairs. With `k1` in the calibration, (u, v) are undistorted pixels (undistort)."""
    if calib.get("pose"):
        return pose_homography(calib["pose"], calib.get("frame", (352, 288)))
    points, lines = straight(calib)
    if lines:
        return fit_full(points, lines, calib["origin"])
    return fit_oriented(points, calib["origin"])


def _hnorm(xy):
    """Hartley normalisation: 3x3 T moving the points' centroid to 0 and their mean distance to sqrt(2)."""
    c = xy.mean(axis=0)
    d = np.linalg.norm(xy - c, axis=1).mean()
    s = math.sqrt(2) / d if d > 1e-12 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def _poly_dist(pts, poly):
    """Distance from each of pts (N, 2) to the polyline poly (M >= 2, 2); the first and last segments run on as
    infinite rays, so a trace longer than the polyline is not penalised for the overhang."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = ((pts[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18)[None]
    lo = np.zeros(len(ab))
    hi = np.ones(len(ab))
    lo[0] = -np.inf
    hi[-1] = np.inf
    t = np.clip(t, lo[None], hi[None])
    d = np.linalg.norm(pts[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1)
    return d.min(axis=1)


def _ground(origin, latlon):
    return np.stack(latlon_to_m(origin, *np.atleast_2d(np.asarray(latlon, float)).T), axis=1)


def _check_constraints(points, lines, origin):
    if 2 * len(points) + sum(len(ln["px"]) for ln in lines) < 8 or len(points) + len(lines) < 4:
        raise ValueError("Not enough to fix the camera: add more points or lines (at least 4 in all, e.g. 4 points, "
                         "or lines each traced with several clicks on the camera image).")
    if not points:
        ang = []
        for ln in lines:
            g = _ground(origin, ln["latlon"])
            d = g[-1] - g[0]
            ang.append(math.atan2(d[1], d[0]))
        spread = max(abs((a - b + math.pi / 2) % math.pi - math.pi / 2) for a in ang for b in ang)
        if spread <= math.radians(20):
            raise ValueError("All the lines run the same way, so the camera's depth is undetermined: add a line "
                             "across the road, e.g. a stop line or crosswalk edge, or a point.")


def fit_full(points, lines, origin):
    """Homography image (u, v) -> local metres from point pairs and line pairs (a line is a polyline traced on the
    camera image and another on the satellite; their vertices need not correspond, the line does). Linear start
    (normalised DLT: points give 2 equations, each satellite vertex of a line gives l.G.X = 0 with l the line through
    its camera vertices), then robust least squares in image pixels. Oriented like fit_oriented."""
    from scipy.optimize import least_squares
    points, lines = list(points), list(lines)
    _check_constraints(points, lines, origin)
    gp = _ground(origin, [p["latlon"] for p in points]) if points else np.zeros((0, 2))
    ip = np.array([p["px"] for p in points], float).reshape(-1, 2)
    gl = [_ground(origin, ln["latlon"]) for ln in lines]
    il = [np.array(ln["px"], float) for ln in lines]
    Tg = _hnorm(np.vstack([gp, *gl]))
    Ti = _hnorm(np.vstack([ip, *il]))
    hom = lambda a, T: (np.column_stack([a, np.ones(len(a))]) @ T.T)  # noqa: E731
    rows = []
    for X, x in zip(hom(gp, Tg), hom(ip, Ti)):
        z = np.zeros(3)
        rows.append(np.concatenate([-X, z, x[0] * X]))
        rows.append(np.concatenate([z, -X, x[1] * X]))
    for g, i in zip(gl, il):
        q = hom(i, Ti)[:, :2]
        c = q.mean(axis=0)
        n = np.linalg.svd(q - c)[2][-1]  # line normal: smallest direction of the camera vertices
        line = np.array([n[0], n[1], -n @ c])
        for X in hom(g, Tg):
            rows.append(np.concatenate([line[0] * X, line[1] * X, line[2] * X]))
    Gn = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    G = np.linalg.inv(Ti) @ Gn @ Tg
    if abs(G[2, 2]) < 1e-12:
        raise ValueError("The origin maps to the horizon of the camera image: the calibration is degenerate.")
    G /= G[2, 2]

    def project(G, g):
        p = hom(g, G)
        return p[:, :2] / np.where(np.abs(p[:, 2:]) > 1e-9, p[:, 2:], 1e-9), p[:, 2]

    def resid(q):
        G = np.append(q, 1.0).reshape(3, 3)
        out = []
        if len(gp):
            out.append((project(G, gp)[0] - ip).ravel())
        for g, i in zip(gl, il):
            uv, w = project(G, g)
            uv = uv[w > 0]
            out.append(_poly_dist(i, uv) if len(uv) >= 2 else np.full(len(i), 100.0))
        return np.concatenate(out)

    q = least_squares(resid, G.ravel()[:8], loss="soft_l1", f_scale=2.0, x_scale="jac").x
    H = np.linalg.inv(np.append(q, 1.0).reshape(3, 3))
    uv1 = np.vstack([ip, *il])
    uv1 = np.column_stack([uv1, np.ones(len(uv1))])
    return -H if np.median(uv1 @ H[2]) < 0 else H


def item_errors(points, lines, origin, H):
    """(point_errs, line_errs) in metres under H. A point: ground distance from apply(H, px) to its lat/lon. A line:
    RMS over its camera vertices of the ground distance from apply(H, vertex) to the satellite polyline (ends
    extended). None when a pixel has w <= 0."""
    def ground(px):
        px = np.array(px, float).reshape(-1, 2)
        if np.any(H[2] @ np.vstack([px.T, np.ones(len(px))]) <= 0):
            return None
        return np.stack(apply(H, px[:, 0], px[:, 1]), axis=1)

    perr, lerr = [], []
    for p in points:
        g = ground([p["px"]])
        perr.append(None if g is None else float(np.linalg.norm(g[0] - _ground(origin, p["latlon"])[0])))
    for ln in lines:
        g = ground(ln["px"])
        lerr.append(None if g is None else float(np.sqrt(np.mean(_poly_dist(g, _ground(origin, ln["latlon"])) ** 2))))
    return perr, lerr


def loo_items(points, lines, origin):
    """(point_loo, line_loo): each item's error under a fit_full that leaves that item out (None if that fit fails)."""
    points, lines = list(points), list(lines)

    def one(pts, lns, k, i):
        try:
            H = fit_full(pts, lns, origin)
        except ValueError:
            return None
        return item_errors(points, lines, origin, H)[k][i]

    return ([one(points[:i] + points[i + 1:], lines, 0, i) for i in range(len(points))],
            [one(points, lines[:i] + lines[i + 1:], 1, i) for i in range(len(lines))])


def footprint(H, origin, frame=(352, 288), far_m=150.0, k1=None):
    """Ground outline of the frame as [lat, lon]: the bottom row left to right, then per column the farthest row
    still on the ground within far_m of origin (rows nearer the horizon run off to infinity), right to left.
    k1: the calibration's lens term (H then maps undistorted pixels)."""
    us, vs = np.linspace(0, frame[0], 23), np.arange(frame[1], -1, -frame[1] / 72)
    near, far = [], []
    for u in us:
        rows = []
        for v in vs:  # bottom up; stop at the first row off the ground or beyond far_m
            uu, vv = undistort([u, v], frame, k1)
            w = H[2] @ [uu, vv, 1.0]
            x, y = apply(H, np.array([uu]), np.array([vv]))
            if w <= 0 or math.hypot(x[0], y[0]) > far_m:
                break
            rows.append((x[0], y[0]))
        if rows:
            near.append(rows[0])
            far.append(rows[-1])
    ring = near + far[::-1]
    return [[float(a), float(b)] for a, b in (m_to_latlon(origin, x, y) for x, y in ring)]


def image_to_latlon(calib, H, u, v):
    if calib.get("k1"):
        u, v = undistort(np.stack([np.asarray(u, float), np.asarray(v, float)], axis=-1), calib["frame"], calib["k1"]).T
    return m_to_latlon(calib["origin"], *apply(H, u, v))


def latlon_to_image(calib, H, lat, lon):
    """Inverse projection; points behind the camera (w <= 0) come back as nan."""
    x, y = latlon_to_m(calib["origin"], np.asarray(lat, float), np.asarray(lon, float))
    p = np.linalg.inv(H) @ np.stack([np.asarray(x, float), np.asarray(y, float), np.ones_like(np.asarray(x, float))])
    w = np.where(p[2] > 1e-9, p[2], np.nan)
    if calib.get("k1"):
        return tuple(distort(np.stack([p[0] / w, p[1] / w], axis=-1), calib["frame"], calib["k1"]).T)
    return p[0] / w, p[1] / w

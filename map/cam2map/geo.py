"""Image <-> ground geometry: local metres, Web-Mercator pixels, homography."""
import math

import cv2
import numpy as np

R = 6378137.0  # WGS84 equatorial radius, metres (also the Web-Mercator sphere)


def latlon_to_m(origin, lat, lon):
    """Equirectangular east/north metres around origin (lat, lon)."""
    lat0, lon0 = origin
    x = np.radians(np.asarray(lon) - lon0) * R * math.cos(math.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * R
    return x, y


def m_to_latlon(origin, x, y):
    lat0, lon0 = origin
    lat = lat0 + np.degrees(np.asarray(y) / R)
    lon = lon0 + np.degrees(np.asarray(x) / (R * math.cos(math.radians(lat0))))
    return lat, lon


def latlon_to_px(zoom, lat, lon):
    """Global Web-Mercator pixel (x, y) at zoom (256 px tiles)."""
    n = 256 * 2**zoom
    lat_r = np.radians(np.asarray(lat))
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    y = (1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def px_to_latlon(zoom, x, y):
    n = 256 * 2**zoom
    lon = np.asarray(x) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * np.asarray(y) / n))))
    return lat, lon


def fit(points, origin):
    """Homography image (u, v) -> local metres from [{px: [u, v], latlon: [lat, lon]}, ...]."""
    uv = np.array([p["px"] for p in points], float)
    ll = np.array([p["latlon"] for p in points], float)
    xy = np.stack(latlon_to_m(origin, ll[:, 0], ll[:, 1]), axis=1)
    H, _ = cv2.findHomography(uv, xy, 0)  # plain least squares
    return H


def apply(H, u, v):
    p = H @ np.stack([np.asarray(u, float), np.asarray(v, float), np.ones_like(u, float)])
    return p[0] / p[2], p[1] / p[2]


def image_to_latlon(H, origin, u, v):
    return m_to_latlon(origin, *apply(H, u, v))


def loo_errors(points, origin):
    """Leave-one-out ground error in metres for each calibration point."""
    errs = []
    for i, p in enumerate(points):
        H = fit(points[:i] + points[i + 1:], origin)
        x, y = apply(H, p["px"][0], p["px"][1])
        tx, ty = latlon_to_m(origin, *p["latlon"])
        errs.append(float(math.hypot(x - tx, y - ty)))
    return errs


def latlon_to_sat(meta, lat, lon):
    """lat/lon -> pixel in the stitched satellite image described by meta (fetch_sat.py JSON)."""
    x, y = latlon_to_px(meta["zoom"], lat, lon)
    return x - meta["x0"], y - meta["y0"]


def sat_to_latlon(meta, x, y):
    return px_to_latlon(meta["zoom"], np.asarray(x) + meta["x0"], np.asarray(y) + meta["y0"])

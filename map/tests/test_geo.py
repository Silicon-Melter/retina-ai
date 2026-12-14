import numpy as np

from cam2map import geo

ORIGIN = (13.79183, 100.53777)


def test_latlon_metres_round_trip():
    lat, lon = np.array([13.7900, 13.7918, 13.7935]), np.array([100.5360, 100.5378, 100.5400])
    lat2, lon2 = geo.m_to_latlon(ORIGIN, *geo.latlon_to_m(ORIGIN, lat, lon))
    assert np.abs(lat2 - lat).max() < 1e-7 and np.abs(lon2 - lon).max() < 1e-7


def test_homography_recovers_held_out_point():
    H_true = np.array([[0.05, -0.02, -8.0], [0.01, 0.12, -30.0], [0.0001, 0.004, 1.0]])
    uv = np.array([[20, 270], [292, 285], [232, 122], [52, 118], [147, 68], [237, 10], [160, 200], [300, 172]], float)
    x, y = geo.apply(H_true, uv[:, 0], uv[:, 1])
    lat, lon = geo.m_to_latlon(ORIGIN, x, y)
    pts = [{"px": list(p), "latlon": [a, b]} for p, a, b in zip(uv, lat, lon)]
    H = geo.fit(pts[:-1], ORIGIN)  # hold out the last point
    hx, hy = geo.apply(H, *uv[-1])
    tx, ty = geo.latlon_to_m(ORIGIN, lat[-1], lon[-1])
    assert np.hypot(hx - tx, hy - ty) < 1e-6
    assert max(geo.loo_errors(pts, ORIGIN)) < 1e-6


def test_web_mercator_round_trip():
    meta = {"zoom": 19, "x0": 104591000, "y0": 61916000}
    lat, lon = np.array([13.7900, 13.7918]), np.array([100.5360, 100.5378])
    lat2, lon2 = geo.sat_to_latlon(meta, *geo.latlon_to_sat(meta, lat, lon))
    assert np.abs(lat2 - lat).max() < 1e-9 and np.abs(lon2 - lon).max() < 1e-9
    x, y = geo.latlon_to_px(19, lat, lon)
    lat3, lon3 = geo.px_to_latlon(19, x, y)
    assert np.abs(lat3 - lat).max() < 1e-9 and np.abs(lon3 - lon).max() < 1e-9

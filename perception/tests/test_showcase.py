import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("showcase_1654", Path(__file__).resolve().parents[1] / "scripts" / "showcase_1654.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

META = {"zoom": 19, "x0": 104591673, "y0": 61916060, "width": 828, "height": 828, "center": [13.79192, 100.53784],
        "m_per_px": 0.28997339421620033}
CALIB = {"origin": META["center"]}


def test_sat_xy_origin():
    H = np.diag([1.0, 1.0, 1.0])
    x, y = sc.sat_xy(CALIB, H, META, 0, 0)
    assert abs(x - 414) < 1 and abs(y - 414) < 1
    x2, y2 = sc.sat_xy(CALIB, H, META, 29, 0)  # 29 m east
    assert abs((x2 - x) - 100) < 2 and abs(y2 - y) < 1
    x3, y3 = sc.sat_xy(CALIB, H, META, 0, 29)  # 29 m north: image y grows southward
    assert abs((y - y3) - 100) < 2 and abs(x3 - x) < 1


def test_sat_crop():
    x0, y0, side = sc.sat_crop((828, 828), [[100, 100], [200, 150]])
    assert side == 300 and x0 <= 100 and 200 <= x0 + side and y0 <= 100 and 150 <= y0 + side
    x0, y0, side = sc.sat_crop((828, 828), [[0, 0], [10, 10]])
    assert (x0, y0) == (0, 0)
    assert sc.sat_crop((828, 828), [[0, 0], [820, 820]]) == (0, 0, 828)


def test_compose_shape():
    out = sc.compose(np.zeros((288, 352, 3), np.uint8), np.zeros((828, 828, 3), np.uint8), ["line one", "line two"],
                     [("lane 1  queue", 3, 15), ("lane 2  queue", 20, 15)])
    assert out.shape == (800, 1600, 3) and out.dtype == np.uint8
    assert not out[:576, :1024].any()
    assert out[576:].any()

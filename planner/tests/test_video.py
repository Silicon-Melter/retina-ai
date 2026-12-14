import json

import numpy as np

from sim import render


def test_map_fits_points_inside_the_frame():
    pts = [[13.74, 100.49], [13.76, 100.52], [13.75, 100.50]]
    px = render.Map(pts).px(pts)
    assert (px[:, 0] >= render.SIDE).all() and (px[:, 0] <= render.W - render.SIDE).all()
    assert (px[:, 1] >= render.TOP).all() and (px[:, 1] <= render.H - render.BOTTOM).all()
    assert px[1, 1] < px[0, 1] and px[1, 0] > px[0, 0]  # north is up, east is right


def test_text_runs_split_thai_from_latin():
    assert [t for t, _ in render.runs("via ถนนบำรุงเมือง", 15, False)] == ["via ", "ถนนบำรุงเมือง"]


def test_without_trip_comes_from_the_none_run_of_the_same_incident(tmp_path):
    for name, trip in (("none_mid_0_inc_corridor", 900), ("none_mid_0", 500)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps({"amb_trip_s": trip}))
    assert render.find_without(tmp_path / "planner_mid_0_inc_corridor") == 900
    assert render.find_without(tmp_path / "planner_noclear_mid_0") == 500
    assert render.find_without(tmp_path / "planner_mid_1") is None


def test_label_point_keeps_away_from_other_line():
    line = np.array([[0, 0], [100, 0], [200, 0]] + [[200, i] for i in range(10, 200, 10)])
    other = np.array([[0, 1], [100, 1], [200, 1]])
    assert render.label_point(line, other)[1] > 50

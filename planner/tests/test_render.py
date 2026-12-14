from pathlib import Path
import pytest
import json
import sys

import numpy as np
import yaml

from cams import geo, render
from cams.calib_ui import _meta

# Satellite crops (data/sat/*.json, *.png) are not in the repository (imagery terms); make them with
# map/scripts/fetch_sat.py to run these tests.
_SAT = Path(__file__).resolve().parents[1] / "data" / "sat"
pytestmark = pytest.mark.skipif(not all((_SAT / f"{c}.json").exists() for c in (1506, 1768)),
                                reason="needs data/sat satellite crops (not in the repo)")



def test_render_smoke_and_point_resolution(tmp_path, monkeypatch):
    cam = 1506
    origin = _meta(cam)["center"]
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump({"camera": cam, "points": [
        {"cam_cand": "c1", "sat_cand": "s1", "note": "picked by id"},
        {"px": [100, 200], "en": [12.5, -3.0]},
    ], "pose": {"x": 0, "y": 0, "h": 9, "yaw": 80, "pitch": 22, "roll": 0, "f": 300, "aspect": 1.1}}))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["render", "--cam", str(cam), "--calib", str(f), "--out", str(out), "--cands"])
    render.main()
    for name in ("cam.png", "sat.png", "bev.png", "cands.json"):
        assert (out / name).exists()
    cands = json.loads((out / "cands.json").read_text())
    c = yaml.safe_load(f.read_text())
    assert c["points"][0]["px"] == cands["cam"]["c1"]
    assert np.allclose(geo.latlon_to_m(origin, *c["points"][0]["latlon"]), cands["sat"]["s1"], atol=1e-3)
    assert np.allclose(geo.latlon_to_m(origin, *c["points"][1]["latlon"]), [12.5, -3.0], atol=1e-6)

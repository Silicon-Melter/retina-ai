import csv
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

spec = importlib.util.spec_from_file_location("e4_ui", Path(__file__).resolve().parents[1] / "scripts/e4_ui.py")
ui = importlib.util.module_from_spec(spec)
sys.modules["e4_ui"] = ui
spec.loader.exec_module(ui)

YAML = """# leading comment
# second comment
hand_windows: ["08:00"]
sites:
  S-1: {dir: "1.S-1", lat: 13.757, lon: 100.52, channels: [5, 6]}
lines:
  S-1_5_a:
    site: S-1
    channel: 5
    line: [[0, 500], [600, 500]]
    directions: {-1: {sumo_edge: null, note: "up"}, 1: {sumo_edge: null, note: "down"}}
  S-1_6_a:
    site: S-1
    channel: 6
    line: [[10, 10], [20, 20]]
    directions: {-1: {sumo_edge: null, note: ""}}
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    y = tmp_path / "docs/count_lines.yaml"
    y.write_text(YAML)
    clips = tmp_path / "hand"
    clips.mkdir()
    (clips / "S-1_5_0800.mp4").write_bytes(b"0123456789abcdef")
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    (clips / "handcounts.csv").write_text(
        "line,window,direction,motorcycles,other_vehicles,counter_person,notes\nS-1_6_a,08:00,-1,7,8,bob,keep\n")
    views = tmp_path / "views/S-1_5"
    views.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(views / "00001.jpg")
    peek = tmp_path / "peek"
    peek.mkdir()
    Image.new("RGB", (8, 8)).save(peek / "cam_a.jpg")
    Image.new("RGB", (8, 8)).save(peek / "sheet1.jpg")
    for k, v in dict(LINES_YAML=y, ARCHIVE_YAML=tmp_path / "docs/archive_cameras.yaml", CLIP_DIR=clips,
                     HAND_CSV=clips / "handcounts.csv", EVENTS_DIR=clips / "events", VIEWS_DIR=tmp_path / "views",
                     PEEK_DIR=peek).items():
        monkeypatch.setattr(ui, k, v)
    return TestClient(ui.app), tmp_path


def test_config(env):
    c, _ = env
    j = c.get("/api/config").json()
    assert set(j["lines"]) == {"S-1_5_a", "S-1_6_a"}
    assert [(x["site"], x["channel"]) for x in j["cameras"]] == [("S-1", 5), ("S-1", 6)]
    assert j["cameras"][0]["clips"] == {"0800": "/clip/S-1_5_0800.mp4"}
    assert j["cameras"][1]["clips"] == {}
    assert [p["name"] for p in j["peek"]] == ["cam_a"]
    assert j["archive_cameras"] == {}
    assert c.get("/frame/S-1_5.jpg").status_code == 200
    assert c.get("/peek/cam_a.jpg").status_code == 200


def test_put_lines_roundtrip_and_validation(env):
    c, tmp = env
    lines = c.get("/api/config").json()["lines"]
    lines["S-1_5_a"]["directions"] = {"-1": {"sumo_edge": "123", "note": "x"}}
    lines["S-1_5_b"] = {"site": "S-1", "channel": 6, "line": [[1, 2], [1900, 1000]],
                        "directions": {"1": {"sumo_edge": None, "note": "n"}}}
    assert c.put("/api/lines", json={"lines": lines}).status_code == 200
    text = (tmp / "docs/count_lines.yaml").read_text()
    assert text.startswith("# leading comment\n# second comment\n")
    got = yaml.safe_load(text)
    assert got["lines"]["S-1_5_a"]["directions"] == {-1: {"sumo_edge": "123", "note": "x"}}
    assert got["lines"]["S-1_5_b"]["line"] == [[1, 2], [1900, 1000]]
    assert got["sites"]["S-1"]["channels"] == [5, 6]

    before = (tmp / "docs/count_lines.yaml").read_text()
    for mut in (lambda ln: ln["S-1_5_a"].update(line=[[0, 0], [1921, 5]]),
                lambda ln: ln["S-1_5_a"].update(site="nope"),
                lambda ln: ln["S-1_5_a"].update(directions={"2": {"sumo_edge": None, "note": ""}}),
                lambda ln: ln["S-1_5_a"].update(directions={})):
        bad = c.get("/api/config").json()["lines"]
        mut(bad)
        assert c.put("/api/lines", json={"lines": bad}).status_code == 422
    assert (tmp / "docs/count_lines.yaml").read_text() == before


def test_put_hand(env):
    c, tmp = env
    ev = [{"direction": -1, "cls": "motorcycle", "video_s": 1.5}] * 3 + [{"direction": -1, "cls": "other", "video_s": 9}]
    r = c.put("/api/hand", json={"line": "S-1_5_a", "window": "08:00", "person": "ann", "events": ev, "notes": "n1"})
    assert r.status_code == 200
    with open(tmp / "hand/events/S-1_5_a_0800.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[0]["person"] == "ann"
    with open(tmp / "hand/handcounts.csv") as f:
        rows = {(r["line"], r["direction"]): r for r in csv.DictReader(f)}
    assert (rows["S-1_5_a", "-1"]["motorcycles"], rows["S-1_5_a", "-1"]["other_vehicles"]) == ("3", "1")
    assert (rows["S-1_5_a", "1"]["motorcycles"], rows["S-1_5_a", "1"]["other_vehicles"]) == ("0", "0")
    assert rows["S-1_5_a", "1"]["counter_person"] == "ann"
    assert rows["S-1_6_a", "-1"]["motorcycles"] == "7" and rows["S-1_6_a", "-1"]["notes"] == "keep"
    g = c.get("/api/hand", params={"line": "S-1_5_a", "window": "08:00"}).json()
    assert len(g["events"]) == 4 and g["person"] == "ann" and g["notes"] == "n1"
    # rewriting replaces rather than duplicates
    c.put("/api/hand", json={"line": "S-1_5_a", "window": "08:00", "person": "ann", "events": [], "notes": ""})
    with open(tmp / "hand/handcounts.csv") as f:
        assert len(list(csv.DictReader(f))) == 3
    assert c.put("/api/hand", json={"line": "S-1_5_a", "window": "08:00", "events": [
        {"direction": 5, "cls": "other", "video_s": 1}]}).status_code == 422


def test_clip_range_and_traversal(env):
    c, _ = env
    r = c.get("/clip/S-1_5_0800.mp4", headers={"Range": "bytes=0-3"})
    assert r.status_code == 206 and r.content == b"0123"
    assert c.get("/clip/..%2Fsecret.mp4").status_code == 404
    assert c.get("/clip/a/secret.mp4").status_code == 404
    assert c.get("/clip/missing.mp4").status_code == 404


def test_archive_cameras(env):
    c, tmp = env
    assert c.put("/api/archive_cameras", json={"cam_a": {"lat": 13.7, "lon": 100.5, "in_net": None, "note": "x"}}).status_code == 200
    assert yaml.safe_load((tmp / "docs/archive_cameras.yaml").read_text())["cam_a"]["lat"] == 13.7
    assert c.get("/api/config").json()["archive_cameras"]["cam_a"]["note"] == "x"
    assert c.put("/api/archive_cameras", json={"nope": {"lat": 1, "lon": 2}}).status_code == 422


@pytest.mark.skipif(not ui.NET_PATH.is_file(), reason="SUMO net missing")
def test_edges_real_net():
    c = TestClient(ui.app)
    j = c.get("/api/edges", params={"site": "DS-33", "r": 150}).json()
    ids = [f["properties"]["id"] for f in j["features"]]
    assert len(ids) >= 4 and not any(i.startswith(":") for i in ids) and "9167482" in ids

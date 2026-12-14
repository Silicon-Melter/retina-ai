import re

import pytest
from fastapi.testclient import TestClient

from twin.buildings import DEFAULT_M, height_m, to_geojson
from twin.paths import ROOT, data_root

WEB = ROOT / "twin/web"
CFG = ROOT / "config/1654_wide.yaml"
BOX = (13.7829, 100.5286, 13.8009, 100.5471)  # s, w, n, e
needs_net = pytest.mark.skipif(not (data_root() / "data/net/1654_wide.net.xml").exists(),
                               reason="run `python -m net.build --config config/1654_wide.yaml` first")


def _way(tags, i=1):
    g = [{"lat": 13.79, "lon": 100.53}, {"lat": 13.79, "lon": 100.531}, {"lat": 13.791, "lon": 100.531},
         {"lat": 13.79, "lon": 100.53}]
    return {"type": "way", "id": i, "tags": tags, "geometry": g}


def test_height_rule():
    assert height_m({"building": "yes", "height": "12.5 m", "building:levels": "2"}) == (12.5, "height")
    assert height_m({"building": "yes", "building:levels": "4"}) == (pytest.approx(12.8), "levels")
    assert height_m({"building": "yes", "height": "tall", "building:levels": "x"}) == (DEFAULT_M, "default")
    assert height_m({"building": "yes"}) == (10.0, "default")


def test_buildings_geojson():
    osm = {"elements": [_way({"building": "yes", "height": "7"}), _way({"building": "yes", "building:levels": "3"}, 2),
                        _way({"building": "yes"}, 3), _way({"highway": "residential"}, 4),
                        {"type": "relation", "id": 5, "tags": {"building": "yes"}, "members": [
                            {"type": "way", "role": "outer", "geometry": _way({})["geometry"][:3]},
                            {"type": "way", "role": "outer", "geometry": _way({})["geometry"][2:]}]}]}
    geo, src = to_geojson(osm)
    assert [f["properties"]["height_m"] for f in geo["features"]] == [7, 9.6, 10, 10]
    assert src == {"height": 1, "levels": 1, "default": 2}
    assert geo["features"][0]["geometry"]["coordinates"][0][0] == [100.53, 13.79]  # lon, lat


def test_index_html_is_offline():
    html = (WEB / "index.html").read_text()
    tags = re.findall(r"<(?:script|link)\b[^>]*>", html)
    assert tags and not [t for t in tags if re.search(r"(?:src|href)\s*=\s*[\"']?(?:https?:)?//", t)]
    assert (WEB / "vendor/deck.gl-9.1.14.min.js").exists() and (WEB / "app.js").exists()


@pytest.fixture(scope="module")
def client():
    from twin.mock_server import make_app
    return TestClient(make_app(CFG))


@needs_net
def test_mock_scene_inside_box(client):
    s, w, n, e = BOX
    r = client.get("/scene").json()
    feats = r["roads"]["features"]
    assert len(feats) >= 1 and r["label"] == "SIMULATION (SUMO)"
    pts = [p for f in feats for p in f["geometry"]["coordinates"]]
    inside = [w <= x <= e and s <= y <= n for x, y in pts]
    assert sum(inside) / len(pts) > 0.9  # netconvert keeps whole ways that cross the box edge,
    assert all(w - 0.02 <= x <= e + 0.02 and s - 0.02 <= y <= n + 0.02 for x, y in pts)  # so a little spills out
    assert {"edge", "lane", "width", "bridge"} <= set(feats[0]["properties"])
    assert r["camera"]["lanes"] and r["tls"]


@needs_net
def test_mock_ws_and_static(client):
    assert "deck.gl-9.1.14" in client.get("/").text
    with client.websocket_connect("/ws") as ws:
        m = ws.receive_json()
    east = next(v for v in m["vehicles"] if v[0] == "east")
    assert east[4] == 90.0  # SUMO angle 90 = due east
    assert {"car", "motorcycle", "bus", "truck", "ambulance"} <= {v[1] for v in m["vehicles"]}
    assert m["camera"]["age_s"] is not None and m["tls"]


WHY_KEYS = {"cp", "lat", "lon", "lanes", "queue_veh", "exit_free_veh", "exit_rate_vps", "clear_s", "reach_s", "green_in_s",
            "delay_s", "capped", "reason"}


@needs_net
def test_mock_plan_flag():
    from twin.mock_server import make_app
    c = TestClient(make_app(CFG, plan=True))
    doc = c.get("/plan").json()
    assert {"id", "leg", "eta_s", "baseline_eta_s", "clear", "explored", "routes", "actions", "incident"} <= set(doc)
    routes = doc["routes"]
    assert [r["chosen"] for r in routes] == [True, False, False]
    assert sum(bool(r.get("usual")) for r in routes) == 1 and not routes[0]["usual"]
    for r in routes:
        assert len(r["path"]) > 10 and {"eta_s", "distance_m", "via", "live_eta_s", "why"} <= set(r)
        assert r["why"] and all(WHY_KEYS <= set(w) for w in r["why"])
    assert [w["reason"] for w in routes[0]["why"]] == ["ok"] * 3
    assert [w["reason"] for w in routes[1]["why"]] == ["exit full", "ok"] and routes[1]["why"][0]["delay_s"] == 45
    assert [w["reason"] for w in routes[2]["why"]] == ["too close to flush"]
    with c.websocket_connect("/ws") as ws:
        assert ws.receive_json()["plan_id"] == doc["id"]
    plain = TestClient(make_app(CFG))
    assert plain.get("/plan").status_code == 404
    with plain.websocket_connect("/ws") as ws:
        assert "plan_id" not in ws.receive_json()


def test_viewer_has_one_clock():
    js = (WEB / "app.js").read_text()
    assert js.count("performance.now()") == 2  # now() itself and the wall interval between frames
    assert "q.get('clock') === 'manual'" in js and "requestAnimationFrame(loop)" in js

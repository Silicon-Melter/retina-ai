import gzip

import pytest
import sumolib
import yaml
from xml.etree import ElementTree

from cams import geo
from net.build import DEFAULT_CONFIG, apply_fix, resolve
from planner.netcfg import ROOT

LANES = ROOT.parent / "perception/lanes/1654.yaml"


def test_huachiew_config_resolves_as_before():
    assert DEFAULT_CONFIG == ROOT / "config/huachiew_wide.yaml"
    r = resolve()
    assert r["box"] == (13.741, 100.485, 13.766, 100.526)
    assert r["osm"] == ROOT / "net/huachiew_wide.osm.xml.gz"
    assert r["net"] == ROOT / "data/net/huachiew_wide.net.xml"
    assert r["poi"] == ROOT / "data/net/huachiew_wide.poi.xml"
    assert r["old_net"] == ROOT.parent / "map/sumo/groups/huachiew/huachiew.net.xml"
    assert r["old_poi"] == ROOT.parent / "map/sumo/groups/huachiew/huachiew.poi.xml"
    assert r["fix"] is None


def test_1654_config():
    cfg = yaml.safe_load((ROOT / "config/1654_wide.yaml").read_text())
    r = resolve(ROOT / "config/1654_wide.yaml")
    assert r["box"] == (13.7829, 100.5286, 13.8009, 100.5471)
    assert r["osm"] == ROOT / "net/1654_wide.osm.xml.gz" and r["osm"].exists()
    assert r["net"] == ROOT / "data/net/1654_wide.net.xml"
    assert r["poi"] is None and r["old_poi"] is None
    s, w, n, e = r["box"]
    lat, lon = cfg["camera_latlon"]
    assert cfg["camera"] == 1654 and s < lat < n and w < lon < e
    assert r["fix"]["1427233544"]["lanes"] == "6"
    assert b'id="1427233544"' in gzip.decompress(r["osm"].read_bytes())


def test_apply_fix_replaces_tags(tmp_path):
    src, dst = tmp_path / "a.osm", tmp_path / "b.osm"
    src.write_text('<osm><way id="1"><tag k="lanes" v="2"/><tag k="name" v="x"/></way><way id="2"/></osm>')
    apply_fix(src, {"1": {"lanes": "6", "width": "16.5"}}, dst)
    way = {w.get("id"): {t.get("k"): t.get("v") for t in w} for w in ElementTree.parse(dst).getroot()}
    assert way["1"] == {"name": "x", "lanes": "6", "width": "16.5"} and way["2"] == {}


@pytest.mark.skipif(not ((ROOT / "data/net/1654_wide.net.xml").exists() and LANES.exists()),
                    reason="run `python -m net.build --config config/1654_wide.yaml` first")
def test_1654_lanes_snap_to_distinct_ground_lanes():
    """Each camera lane's stop-line midpoint (calibration frame, offset < 0.4 px ignored) lies on its own ground lane."""
    net = sumolib.net.readNet(str(ROOT / "data/net/1654_wide.net.xml"))
    calib = geo.load(1654)
    H = geo.homography(calib)
    hit = []
    for lane in yaml.safe_load(LANES.read_text())["lanes"]:
        (u1, v), (u2, _) = lane["stop_line"]
        lat, lon = geo.image_to_latlon(calib, H, (u1 + u2) / 2, v)
        x, y = net.convertLonLat2XY(float(lon), float(lat))
        near = [(ln, d) for ln, d in net.getNeighboringLanes(x, y, 6.0)
                if ln.getEdge().getParam("bridge", "no") == "no" and int(ln.getEdge().getParam("layer", "0")) <= 0]
        ln, d = min(near, key=lambda a: a[1])
        assert d < 2
        hit.append(ln.getID())
    assert len(set(hit)) == 4 and len({h.rsplit("_", 1)[0] for h in hit}) == 1


def test_impute_lanes_uses_the_median_of_tagged_ways_of_the_same_type_and_oneway(tmp_path):
    from net.build import impute_lanes
    way = lambda i, tags: f'<way id="{i}">' + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>"
    osm = tmp_path / "a.osm.xml"
    osm.write_text("<osm>" + way(1, {"highway": "secondary", "lanes": "2"}) + way(2, {"highway": "secondary", "lanes": "4"})
                   + way(3, {"highway": "secondary", "lanes": "4"}) + way(4, {"highway": "secondary"})
                   + way(5, {"highway": "secondary", "oneway": "yes"}) + way(6, {"highway": "residential"}) + "</osm>")
    assert impute_lanes(osm) == {"4": {"lanes": "4"}}   # no tagged one-way secondary, residential not imputed

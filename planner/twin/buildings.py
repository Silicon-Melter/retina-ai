"""Buildings around camera 1654 for the 3D twin viewer.

    python -m twin.buildings --config config/1654_wide.yaml [--refetch]

Queries Overpass once (way["building"] and building relations, out geom) for the config's box, commits the raw
response gzipped as net/1654_wide_buildings.osm.json.gz (reused unless --refetch) and writes
<config data dir>/buildings.geojson: polygons in lon/lat with `height_m`.
Height: `height` tag if numeric, else `building:levels` x 3.2 m, else 10 m (Bangkok shophouses, ~3 floors).
Buildings © OpenStreetMap contributors (ODbL, https://www.openstreetmap.org/copyright).
"""
import argparse
import gzip
import json
import re
import time

import requests
import yaml

from twin.paths import ROOT, data_root

LEVEL_M = 3.2
DEFAULT_M = 10.0
NUM = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*(?:m)?\s*$")


def _num(v):
    m = NUM.match(v) if isinstance(v, str) else None
    return float(m.group(1).replace(",", ".")) if m else None


def height_m(tags):
    """(metres, source) with source 'height', 'levels' or 'default'."""
    h = _num(tags.get("height"))
    if h:
        return h, "height"
    lv = _num(tags.get("building:levels"))
    if lv:
        return lv * LEVEL_M, "levels"
    return DEFAULT_M, "default"


def _ring(geom):
    return [[round(p["lon"], 6), round(p["lat"], 6)] for p in geom]


def _join(ways):
    """Chain open ways (lists of lon/lat points) end to end into closed rings; leftovers are dropped."""
    ways = [list(w) for w in ways if len(w) > 1]
    rings = []
    while ways:
        cur = ways.pop(0)
        grew = True
        while cur[0] != cur[-1] and grew:
            grew = False
            for i, w in enumerate(ways):
                if w[0] == cur[-1]:
                    cur += w[1:]
                elif w[-1] == cur[-1]:
                    cur += w[::-1][1:]
                elif w[-1] == cur[0]:
                    cur = w[:-1] + cur
                elif w[0] == cur[0]:
                    cur = w[::-1][:-1] + cur
                else:
                    continue
                ways.pop(i)
                grew = True
                break
        if cur[0] == cur[-1] and len(cur) >= 4:
            rings.append(cur)
    return rings


def to_geojson(osm):
    """(GeoJSON FeatureCollection, {source: count}) from an Overpass `out geom` JSON response."""
    feats, src = [], {"height": 0, "levels": 0, "default": 0}

    def add(rings, tags):
        h, s = height_m(tags)
        src[s] += 1
        feats.append({"type": "Feature", "properties": {"height_m": round(h, 1)},
                      "geometry": {"type": "Polygon", "coordinates": rings}})

    for el in osm["elements"]:
        tags = el.get("tags", {})
        if "building" not in tags:
            continue
        if el["type"] == "way" and el.get("geometry"):
            r = _ring(el["geometry"])
            if len(r) >= 4 and r[0] == r[-1]:
                add([r], tags)
        elif el["type"] == "relation":
            outer = _join(_ring(m["geometry"]) for m in el.get("members", [])
                          if m["type"] == "way" and m.get("role") == "outer" and m.get("geometry"))
            inner = _join(_ring(m["geometry"]) for m in el.get("members", [])
                          if m["type"] == "way" and m.get("role") == "inner" and m.get("geometry"))
            for o in outer:  # holes are not matched to their outer ring: a one-outer relation keeps them, else none
                add([o] + (inner if len(outer) == 1 else []), tags)
    return {"type": "FeatureCollection", "features": feats}, src


def download(box):
    s, w, n, e = box
    q = (f'[out:json][timeout:180];(way["building"]({s},{w},{n},{e});relation["building"]({s},{w},{n},{e}););'
         "out geom;")
    for attempt in range(4):
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=240,
                          headers={"User-Agent": "retina-ai research"})
        if r.ok:
            return r.content
        print(f"overpass: HTTP {r.status_code}" + ("; waiting 60 s" if attempt < 3 else ""))
        if attempt < 3:
            time.sleep(60)
    r.raise_for_status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config/1654_wide.yaml"))
    ap.add_argument("--refetch", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    raw = ROOT / f"net/{cfg['net'].split('/')[-1].split('.')[0]}_buildings.osm.json.gz"
    if a.refetch or not raw.exists():
        raw.write_bytes(gzip.compress(download(tuple(cfg["build"]["box"])), mtime=0))
        print("fetched", raw)
    geo, src = to_geojson(json.loads(gzip.decompress(raw.read_bytes())))
    out = data_root() / cfg.get("data", "data") / "buildings.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(geo, separators=(",", ":")))
    n = len(geo["features"])
    print(f"{n} buildings; height tag {100 * src['height'] / n:.1f}%, levels {100 * src['levels'] / n:.1f}%, "
          f"default {100 * src['default'] / n:.1f}%; {out} {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

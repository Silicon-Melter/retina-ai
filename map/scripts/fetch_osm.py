"""Download OSM roads around a junction (Overpass API) and build a SUMO network with netconvert."""
import argparse
import math
import os
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import sumo

# OSM has Rama VI Road at camera 1654 as one untagged two-way way (netconvert makes 1 lane each way). The camera
# shows 6 lanes in 16.5 m: 4 northbound (approach, way direction) and 2 southbound. Patched in a temp copy only.
FIX_1654 = {"1427233544": {"lanes": "6", "lanes:forward": "4", "lanes:backward": "2", "width": "16.5"}}


def bbox(lat, lon, half_m):
    """(s, w, n, e) of a square of side 2 * half_m around (lat, lon)."""
    dlat = half_m / 111320
    dlon = half_m / (111320 * math.cos(math.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def download(s, w, n, e):
    q = f'[out:xml][timeout:60];(way["highway"]({s},{w},{n},{e}););(._;>;);out meta;'
    for _ in range(5):  # the public Overpass instance often answers 502/504: retry, then fall back to the OSM API
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=120,
                          headers={"User-Agent": "map research"})
        if r.ok:
            return r.content
        print(f"overpass: HTTP {r.status_code}, retry")
        time.sleep(5)
    r = requests.get("https://api.openstreetmap.org/api/0.6/map", params={"bbox": f"{w},{s},{e},{n}"}, timeout=120)
    r.raise_for_status()
    return r.content


def build_net(osm, net, box, fix=None):
    """netconvert osm -> net (lefthand, clipped to box = (s, w, n, e)); fix = {way id: {tag: value}} in a temp copy."""
    s, w, n, e = box
    tree = ET.parse(osm)
    for way in tree.getroot().iter("way"):
        for k, v in (fix or {}).get(way.get("id"), {}).items():
            for t in way.findall(f"tag[@k='{k}']"):
                way.remove(t)
            ET.SubElement(way, "tag", k=k, v=v)
    fixed = tempfile.NamedTemporaryFile(suffix=".osm.xml")
    tree.write(fixed.name)
    netconvert = os.path.join(sumo.SUMO_HOME, "bin", "netconvert")
    subprocess.run([netconvert, "--osm-files", fixed.name, "-o", str(net), "--lefthand",
                    "--osm.all-attributes", "--osm.extra-attributes", "bridge,layer",  # -> edge params, to skip the deck
                    "--keep-edges.in-geo-boundary", f"{w},{s},{e},{n}",  # Overpass returns whole ways; clip them
                    "--geometry.remove", "--roundabouts.guess", "--ramps.guess", "--junctions.join",
                    "--tls.guess-signals", "--tls.discard-simple", "--output.street-names",
                    "--output.original-names", "--keep-edges.by-vclass", "passenger"], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=13.79192)
    ap.add_argument("--lon", type=float, default=100.53784)
    ap.add_argument("--half-m", type=float, default=200, help="half the bbox side in metres")
    ap.add_argument("--out", default="sumo/1654")
    ap.add_argument("--net-only", action="store_true", help="rebuild the net from the existing .osm.xml")
    a = ap.parse_args()

    box = bbox(a.lat, a.lon, a.half_m)
    osm = Path(f"{a.out}.osm.xml")
    if not a.net_only:
        osm.parent.mkdir(parents=True, exist_ok=True)
        osm.write_bytes(download(*box))
        print(f"{osm}: {osm.stat().st_size} bytes")
    build_net(osm, f"{a.out}.net.xml", box, FIX_1654)
    print(f"{a.out}.net.xml")

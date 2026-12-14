"""Wide SUMO net of the Hua Chiew area, built here from OpenStreetMap (route search needs every road, not just the route).

    python -m net.build [--config config/huachiew_wide.yaml] [--refetch]

The config's `build:` block holds the box (s, w, n, e), the committed raw OSM (`osm`), optional `fix` (OSM way id ->
tags, applied in a temp copy) and `fix_file` (the same as a yaml file, e.g. from sim.supply), optional `impute_lanes` (untagged main roads get the
median lanes of their type, see impute_lanes), optional `join` (lists of node ids of the built net merged into one junction each), optional `tls_set` (node ids to signalise), optional `tls_set_net` (junction ids of the built net to signalise afterwards, e.g. joined clusters) and, for Hua Chiew, `old_net` + `old_poi`
(POIs moved over by lat/lon); the net and poi
paths are the config's `net` and `poi`. Overpass is queried once per net; the raw OSM is committed (e.g.
net/huachiew_wide.osm.xml.gz), so the net is reproducible offline.
Output (data/ is gitignored): the config's net, plus its poi file when the config has `old_poi`.
Road network © OpenStreetMap contributors (ODbL, https://www.openstreetmap.org/copyright).
"""
import argparse
import gzip
import os
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree

import requests
import sumo
import sumolib
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/huachiew_wide.yaml"
# not for cars (map's --keep-edges.by-vclass passenger keeps service roads, which cars may use on paper)
REMOVE_TYPES = ",".join(f"highway.{t}" for t in ["service", "living_street", "footway", "path", "pedestrian", "track",
                                                  "steps", "cycleway", "bridleway", "unsurfaced"])


def resolve(config=DEFAULT_CONFIG):
    """The build settings of a config/*.yaml as absolute paths: box (s, w, n, e), osm (committed gz), net, poi (None
    unless old_poi is set), old_net, old_poi (read-only POI source, or None) and fix."""
    cfg = yaml.safe_load(Path(config).read_text())
    b = cfg["build"]
    path = lambda k: Path(os.path.normpath(ROOT / b[k])) if b.get(k) else None  # noqa: E731
    return {"box": tuple(b["box"]), "osm": path("osm"), "net": ROOT / cfg["net"],
            "poi": ROOT / cfg["poi"] if b.get("old_poi") else None,
            "old_net": path("old_net"), "old_poi": path("old_poi"),
            "fix": {**(yaml.safe_load(path("fix_file").read_text()) if b.get("fix_file") else {}), **(b.get("fix") or {})}
            or None,
            "tls_set": b.get("tls_set", []), "impute_lanes": b.get("impute_lanes", False), "joins": b.get("join", []),
            "tls_set_net": b.get("tls_set_net", [])}


def download(box):
    s, w, n, e = box
    q = (f'[out:xml][timeout:120];(way["highway"]({s},{w},{n},{e});node["highway"="traffic_signals"]({s},{w},{n},{e}););'
         '(._;>;);out meta;')
    for attempt in range(4):
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=240,
                          headers={"User-Agent": "retina-ai research"})
        if r.ok:
            return r.content
        print(f"overpass: HTTP {r.status_code}" + ("; waiting 60 s" if attempt < 3 else ""))
        if attempt < 3:
            time.sleep(60)
    r.raise_for_status()


def netconvert(osm, net, box, tls_set=()):
    """map's fetch_osm.py options, plus --remove-edges.by-type; the OSM file is read as is (`fix` is applied
    to a copy by the caller). tls_set: node ids to signalise although netconvert didn't (see the config)."""
    s, w, n, e = box
    exe = os.path.join(sumo.SUMO_HOME, "bin", "netconvert")
    subprocess.run([exe, "--osm-files", str(osm), "-o", str(net), "--lefthand",
                    "--osm.all-attributes", "--osm.extra-attributes", "bridge,layer",
                    "--keep-edges.in-geo-boundary", f"{w},{s},{e},{n}",  # Overpass returns whole ways; clip them
                    "--geometry.remove", "--roundabouts.guess", "--ramps.guess", "--junctions.join",
                    "--tls.guess-signals", "--tls.discard-simple", "--output.street-names",
                    "--output.original-names", "--keep-edges.by-vclass", "passenger",
                    "--remove-edges.by-type", REMOVE_TYPES] + (["--tls.set", ",".join(tls_set)] if tls_set else []),
                   check=True)


def join(net, joins):
    """Merge each list of node ids of the built net into one junction, placed at their mean position (netconvert's own
    placement put the PN-10 cluster at y = -2^30), connections and lights rebuilt there. Joining while importing the
    OSM gave the same bad position and no light."""
    built = sumolib.net.readNet(str(net))
    nod = Path(str(net).replace(".net.xml", ".join.nod.xml"))
    lines = []
    for ids in joins:
        pts = [built.getNode(str(i)).getCoord() for i in ids]
        x, y = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
        lines.append(f'  <join nodes="{" ".join(map(str, ids))}" x="{x:.2f}" y="{y:.2f}"/>')
    nod.write_text("<nodes>\n" + "\n".join(lines) + "\n</nodes>\n")
    subprocess.run([os.path.join(sumo.SUMO_HOME, "bin", "netconvert"), "-s", str(net), "-n", str(nod), "-o", str(net),
                    "--lefthand"], check=True)


def pois(old_net, new_net, src, dst):
    """Copy start, hospital and route from the old poi.xml, moved to the new net by lat/lon."""
    tree = ElementTree.parse(src)
    keep = []
    for el in tree.getroot():
        if el.get("id") not in ("start", "hospital", "route"):
            continue
        conv = lambda x, y: new_net.convertLonLat2XY(*old_net.convertXY2LonLat(x, y))
        if el.tag == "poly":
            pts = [conv(*map(float, p.split(","))) for p in el.get("shape").split()]
            el.set("shape", " ".join(f"{x:.2f},{y:.2f}" for x, y in pts))
        else:
            x, y = conv(float(el.get("x")), float(el.get("y")))
            el.set("x", f"{x:.2f}")
            el.set("y", f"{y:.2f}")
        keep.append(el)
    root = ElementTree.Element("additional")
    root.extend(keep)
    ElementTree.indent(root, space="    ")
    dst.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<!-- Road network and route © OpenStreetMap contributors (ODbL). '
                   'Moved from map huachiew.poi.xml by net.build. -->\n' + ElementTree.tostring(root, encoding="unicode"))


IMPUTE_TYPES = ("primary", "secondary", "tertiary", "unclassified", "primary_link", "secondary_link", "tertiary_link")


def impute_lanes(plain):
    """{way id: {"lanes": n}} for the main-road ways of an OSM file without a `lanes` tag: the median `lanes` of the
    tagged ways of the same highway type and one-way-ness in the same file (rounded; types with no tagged way are left
    alone). Untagged, netconvert gives them its default of about 1 lane per direction, though most roads in the old
    town are wider (E4b: the counted flows jam on untagged 1-lane approaches)."""
    import statistics
    ways = {}
    for way in ElementTree.parse(plain).getroot().iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        if tags.get("highway") in IMPUTE_TYPES:
            ways[way.get("id")] = (tags["highway"], tags.get("oneway") in ("yes", "1", "true", "-1"), tags.get("lanes"))
    tagged = {}
    for h, one, lanes in ways.values():
        if lanes and lanes.isdigit():
            tagged.setdefault((h, one), []).append(int(lanes))
    return {w: {"lanes": str(round(statistics.median(tagged[(h, one)])))}
            for w, (h, one, lanes) in ways.items() if not lanes and (h, one) in tagged}


def apply_fix(plain, fix, dst):
    """Copy plain to dst with the tags of fix = {way id: {key: value}} set (map's FIX_1654 idea)."""
    tree = ElementTree.parse(plain)
    for way in tree.getroot().iter("way"):
        for k, v in fix.get(way.get("id"), {}).items():
            for t in way.findall(f"tag[@k='{k}']"):
                way.remove(t)
            ElementTree.SubElement(way, "tag", k=k, v=v)
    tree.write(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    ap.add_argument("--refetch", action="store_true", help="download the OSM again (normally the committed file is used)")
    args = ap.parse_args()
    r = resolve(args.config)
    if args.refetch or not r["osm"].exists():
        r["osm"].write_bytes(gzip.compress(download(r["box"]), mtime=0))
        print(f"{r['osm']}: {r['osm'].stat().st_size} bytes")
    out = r["net"].parent
    out.mkdir(parents=True, exist_ok=True)
    plain = out / r["net"].name.replace(".net.xml", ".osm.xml")  # netconvert reads the plain file; kept beside the net
    plain.write_bytes(gzip.decompress(r["osm"].read_bytes()))
    src = plain
    if r["impute_lanes"]:  # explicit fixes win over the imputed lanes
        r["fix"] = {**impute_lanes(plain), **(r["fix"] or {})}
        print(f"imputed lanes on {len(r['fix'])} ways (with the fixes)")
    if r["fix"]:
        src = out / r["net"].name.replace(".net.xml", ".fixed.osm.xml")
        apply_fix(plain, r["fix"], src)
    netconvert(src, r["net"], r["box"], r["tls_set"])
    if r["joins"]:
        join(r["net"], r["joins"])
    if r["tls_set_net"]:  # junction ids of the built net (e.g. a cluster netconvert joined, which tls_set can't name)
        subprocess.run([os.path.join(sumo.SUMO_HOME, "bin", "netconvert"), "-s", str(r["net"]), "--tls.set",
                        ",".join(r["tls_set_net"]), "-o", str(r["net"])], check=True)
    if r["old_poi"]:
        old = sumolib.net.readNet(str(r["old_net"]))
        pois(old, sumolib.net.readNet(str(r["net"])), r["old_poi"], r["poi"])
    print(r["net"])


if __name__ == "__main__":
    main()

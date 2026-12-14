"""E4b plan A: widen the counted approaches of a net to the lanes the BMA archive says they need, before the demand is
calibrated on it (E4b in docs/RESULTS.md at the repo root).

    python -m sim.supply --net data/net/huachiew_wide_real.net.xml --supply ../perception/data/e4/supply.csv \
        --out config/huachiew_wide_supply.fix.yaml
    python -m net.build --config config/huachiew_wide_calib.yaml

perception `scripts/e4_supply.py` gives each counted approach's saturation flow during green, by class. The
lanes it needs = motorcycles/s / MOTO_PER_LANE_S + others/s / CAR_PER_LANE_S (SUMO's own discharge per lane, below),
the median over the windows, rounded up. Each mapped edge (low-confidence mappings left out) and the edges of the same
street within CHAIN_M before and after it on straight connections get at least that many lanes; none is narrowed.
The lanes go in as OSM lane tags and the net is rebuilt from OSM (net.build), so connections and signals are built
for the new lanes: patching the built net kept the old connections (only lane 0 of a widened stub reached its light).
"""
import argparse
import math
from pathlib import Path

import pandas as pd
import sumolib
import yaml

# Discharge of one SUMO lane from a standing queue, first 60 s of green, 1-lane test road (2026-11-27, SUMO 1.24,
# --lateral-resolution 0.8, the calibrated vTypes of sim.calibrate): cars 0.52/s, motorcycles 1.15/s (they filter).
CAR_PER_LANE_S, MOTO_PER_LANE_S = 0.52, 1.15
CHAIN_M = 0.0  # 150 m widened a corridor way (1057814157) and cut the ambulance route's connection to -25745467#8


def lanes_needed(supply):
    """{edge: lanes} from supply.csv rows (not low confidence)."""
    s = supply[(supply.confidence != "low") & supply.edge.notna()].copy()
    s["lanes"] = s.sat_moto_per_s.fillna(0) / MOTO_PER_LANE_S + s.sat_other_per_s.fillna(0) / CAR_PER_LANE_S
    return {e: math.ceil(v) for e, v in s.groupby("edge").lanes.median().items()}


def chain(edge, forward, metres=CHAIN_M):
    """Edges of the same street reached by straight connections from edge, forward or backward, within metres."""
    out, dist = [], 0.0
    while dist < metres:
        if forward:
            nxt = [c.getTo() for cs in edge.getOutgoing().values() for c in cs if c.getDirection() == "s"]
        else:
            nxt = [c.getFrom() for cs in edge.getIncoming().values() for c in cs if c.getDirection() == "s"]
        nxt = [e for e in dict.fromkeys(nxt) if e.getName() == edge.getName() and e not in out]
        if len(nxt) != 1:
            break
        edge = nxt[0]
        out.append(edge)
        dist += edge.getLength()
    return out


def patch(net, needed):
    """{edge id: new lane count} for the mapped edges and their chains, only where it adds lanes."""
    out = {}
    for eid, n in needed.items():
        e = net.getEdge(eid)
        for x in [e] + chain(e, True) + chain(e, False):
            if x.getLaneNumber() < n:
                out[x.getID()] = max(n, out.get(x.getID(), 0))
    return out


def osm_fix(osm_ways, lanes):
    """{OSM way id: tags} setting the lane counts of {edge id: lanes}: an edge `<way>#k` runs forward along its way and
    `-<way>#k` backward. A one-way way (OSM `oneway`) gets `lanes`; a two-way one `lanes:forward` / `lanes:backward`
    (the other side keeps its tag, default 1) and their sum. osm_ways: {way id: its OSM tags}. The tag widens the whole
    way, which can run past the CHAIN_M stretch."""
    fix = {}
    for eid, n in lanes.items():
        way = eid.lstrip("-").split("#")[0]
        tags, osm = fix.setdefault(way, {}), osm_ways[way]
        if osm.get("oneway") in ("yes", "1", "true", "-1"):
            tags["lanes"] = str(max(n, int(tags.get("lanes", 0))))
            continue
        side, other = ("backward", "forward") if eid.startswith("-") else ("forward", "backward")
        tags[f"lanes:{side}"] = str(max(n, int(tags.get(f"lanes:{side}", 0))))
        tags.setdefault(f"lanes:{other}", osm.get(f"lanes:{other}", "1"))
        tags["lanes"] = str(int(tags["lanes:forward"]) + int(tags["lanes:backward"]))
    return fix


def osm_tags(path):
    """{way id: tags} of a (gzipped) OSM file."""
    import gzip
    import re
    text = gzip.open(path, "rt").read() if str(path).endswith(".gz") else Path(path).read_text()
    return {m.group(1): dict(re.findall(r'<tag k="([^"]+)" v="([^"]*)"', m.group(2)))
            for m in re.finditer(r'<way id="(\d+)"[^>]*>(.*?)</way>', text, re.S)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--supply", type=Path, required=True)
    ap.add_argument("--osm", type=Path, default=Path(__file__).resolve().parents[1] / "net/huachiew_wide.osm.xml.gz")
    ap.add_argument("--out", type=Path, required=True, help="the OSM tag fix (yaml) for net.build's build.fix_file")
    a = ap.parse_args()
    net = sumolib.net.readNet(str(a.net))
    needed = lanes_needed(pd.read_csv(a.supply))
    fix = osm_fix(osm_tags(a.osm), patch(net, needed))
    a.out.write_text("# OSM lane tags from sim.supply (measured saturation flow, E4b plan A); read by net.build\n"
                     + yaml.safe_dump(fix, sort_keys=True))
    for eid, n in needed.items():
        print(f"{eid} ({net.getEdge(eid).getName()}): needs {n} lanes, had {net.getEdge(eid).getLaneNumber()}")
    print(f"{len(fix)} OSM ways -> {a.out}; then python -m net.build --config <config with build.fix_file>")


if __name__ == "__main__":
    main()

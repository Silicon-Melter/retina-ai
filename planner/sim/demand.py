"""Corridor demand: a through flow along the ambulance route plus cross-street flows at each control point.

    python -m sim.demand --levels low,mid,high

Random trips over the whole net gridlock at junctions far from the route before route queues form
(docs/design.md, "M2 probe"), so traffic is only generated where the ambulance drives. Arrivals are random
(SUMO's exponential headways), so the run seed (`sumo --seed`) varies them; one file per level.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr

import sumolib

from planner.corridor import build, route_from_shape, route_shape
from planner.netcfg import load

ROOT = Path(__file__).resolve().parents[1]
# veh/h: along the route, and per through lane of each cross-street approach. The route has 1 through lane at
# Phan Fa (CP 1, ~43% green), so it carries ~770 veh/h; "high" stays just below that.
LEVELS = {"low": (400, 150), "mid": (600, 250), "high": (700, 300)}
END = 3600
# Background traffic on the wide net (config `background: true`): random trips between primary/secondary/tertiary
# edges (and their links), routed by duarouter, one trip every BACKGROUND seconds. The trip list is fixed per level.
ROAD_TYPES = {f"highway.{k}{s}" for k in ("primary", "secondary", "tertiary") for s in ("", "_link")}
BACKGROUND = {"low": 8.0, "mid": 5.0, "high": 5.0}  # a config's `background_period: {low, mid, high}` overrides it
MIN_TRIP_M = 600
# Vehicle mix of every flow and trip: shares measured from hand labels at camera 1654 (car 70%, motorcycle 26%, truck 3%,
# bus 1%). Each vehicle draws its type from the `mix` distribution; the default lateral model is kept (no sublanes).
MIX = {"car": 0.70, "motorcycle": 0.26, "truck": 0.03, "bus": 0.01}
VTYPE_CLASS = {"car": "passenger"}  # vClass where it differs from the type id


def vtypes():
    """The vType elements and the `mix` distribution over them (xml text, two-space indented)."""
    out = "".join(f'  <vType id="{t}" vClass="{VTYPE_CLASS.get(t, t)}"/>\n' for t in MIX)
    return out + (f'  <vTypeDistribution id="mix" vTypes="{" ".join(MIX)}" '
                  f'probabilities="{" ".join(str(p) for p in MIX.values())}"/>\n')


def straight(edge, forward, metres):
    """Edges reached from edge by straight-ahead connections (forward or backward) until metres are covered."""
    out, dist = [], 0.0
    while dist < metres:
        if forward:
            nxt = [c.getTo() for cs in edge.getOutgoing().values() for c in cs if c.getDirection() == "s"]
        else:
            nxt = [c.getFrom() for cs in edge.getIncoming().values() for c in cs if c.getDirection() == "s"]
        nxt = [e for e in dict.fromkeys(nxt) if e not in out and e.allows("passenger")]
        if len(nxt) != 1:
            break
        edge = nxt[0]
        out.append(edge)
        dist += edge.getLength()
    return out


def cross_routes(net, edges, cps):
    """One straight-through route per cross-street approach of each CP: (name, edge ids, lanes)."""
    on_route = {e.getID() for e in edges}
    routes = []
    for i, cp in enumerate(cps):
        conns = [c for light in cp.lights for c in net.getTLS(light.tls).getConnections()]
        inner = {c[0].getEdge().getToNode().getID() for c in conns}  # the CP's own junctions
        approaches = {c[0].getEdge() for c in conns}
        for a in sorted(approaches, key=lambda e: e.getID()):
            if a.getID() in on_route or a.getFromNode().getID() in inner or not a.allows("passenger"):
                continue
            ahead = straight(a, True, 300)
            if not ahead:
                continue
            back = straight(a, False, 200)[::-1]
            lanes = min([len({c.getFromLane().getIndex() for c in a.getConnections(ahead[0])})]
                        + [e.getLaneNumber() for e in back])  # no more lanes than the narrowest edge before
            routes.append((f"cp{i}_{a.getID()}", [e.getID() for e in back + [a] + ahead], lanes))
    return routes


def has_uturn(v):
    """Whether a routed vehicle element drives an edge and then its reverse (`-e` after `e`, or `e` after `-e`)."""
    ids = v.find("route").get("edges").split()
    return any(a != b and a.lstrip("-") == b.lstrip("-") for a, b in zip(ids, ids[1:]))


def background(net_path, net, period, work, uturns=True):
    """Vehicles (xml text) of random trips, one every `period` s, each routed and sorted by departure. uturns=False
    drops the trips that U-turn: on the 1654 net those cars wedge at the first junction (16 teleports, 4.4%, in
    1800 s of mid demand; 0.3% after the drop), but Hua Chiew's demand stays as it was."""
    weights = work / "bg"
    for suffix in ("src", "dst"):  # edge weight = length x lanes on the allowed road types, else 0
        with open(f"{weights}.{suffix}.xml", "w") as f:
            f.write('<edgedata><interval begin="0" end="1">\n')
            for e in net.getEdges():
                if e.getType() in ROAD_TYPES and e.allows("passenger"):
                    f.write(f"<edge id={quoteattr(e.getID())} value=\"{e.getLength() * e.getLaneNumber():.1f}\"/>\n")
            f.write("</interval></edgedata>\n")
    types = work / "types.add.xml"  # duarouter draws each trip's type from `mix` and drops trips that type can't drive
    types.write_text("<additional>\n" + vtypes() + "</additional>\n")
    tools = Path(os.environ.get("SUMO_HOME") or __import__("sumo").SUMO_HOME) / "tools"
    subprocess.run([sys.executable, str(tools / "randomTrips.py"), "-n", str(net_path), "-b", "0", "-e", str(END),
                    "-p", str(period), "--seed", "1", "--weights-prefix", str(weights), "--edge-permission", "passenger",
                    "--min-distance", str(MIN_TRIP_M), "--prefix", "bg", "--validate",
                    "--additional-files", str(types),
                    "--trip-attributes", 'type="mix" departLane="best" departSpeed="avg"',
                    "-o", str(work / "trips.xml"), "-r", str(work / "bg.rou.xml")],
                   check=True, capture_output=True, env={**os.environ, "SUMO_HOME": str(tools.parent)})
    root = ElementTree.parse(work / "bg.rou.xml").getroot()
    return "".join("  " + ElementTree.tostring(v, encoding="unicode").strip() + "\n" for v in root.iter("vehicle")
                   if uturns or not has_uturn(v))


def write(path, route_ids, cross, main_vph, lane_vph, extra=""):
    with open(path, "w") as f:
        f.write("<routes>\n" + vtypes())
        f.write(f'  <route id="main" edges="{" ".join(route_ids)}"/>\n')
        for name, ids, _ in cross:
            f.write(f'  <route id={quoteattr(name)} edges="{" ".join(ids)}"/>\n')
        flows = [("main", main_vph)] + [(name, lane_vph * lanes) for name, _, lanes in cross]
        for name, vph in flows:
            f.write(f'  <flow id={quoteattr("f_" + name)} type="mix" route={quoteattr(name)} begin="0" end="{END}" '
                    f'period="exp({vph / 3600:.4f})" departLane="best" departSpeed="avg"/>\n')
        f.write(extra + "</routes>\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew.yaml")
    ap.add_argument("--levels", default="low,mid,high")
    ap.add_argument("--out", type=Path, help="default: <config data dir>/demand")
    args = ap.parse_args()

    cfg, net_path, poi_path, data = load(args.config)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    corridor = "poi" in cfg  # a config without a poi (the 1654 net) has no ambulance route: background trips only
    edges = route_from_shape(net, route_shape(poi_path)) if corridor else []
    cps, _ = build(net, edges) if corridor else ([], None)
    cross = cross_routes(net, edges, cps) if corridor else []
    out = args.out or data / "demand"
    out.mkdir(parents=True, exist_ok=True)
    for level in args.levels.split(","):
        path = out / f"{level}.rou.xml"
        extra = ""
        period = cfg.get("background_period", {}).get(level, BACKGROUND[level])
        if cfg.get("background"):
            with tempfile.TemporaryDirectory() as work:
                extra = background(net_path, net, period, Path(work), uturns=corridor)
        if corridor:
            write(path, [e.getID() for e in edges], cross, *LEVELS[level], extra)
        else:
            path.write_text("<routes>\n" + vtypes() + extra + "</routes>\n")
        print(f"{path}: "
              + (f"main {LEVELS[level][0]} veh/h, {len(cross)} cross flows at {LEVELS[level][1]} veh/h per through lane" if corridor else "no corridor")
              + (f", background {extra.count('<vehicle')} trips (one every {period} s)" if extra else ""))


if __name__ == "__main__":
    main()

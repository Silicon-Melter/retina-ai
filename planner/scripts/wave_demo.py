"""Static-cost wave on the wide net: hospital -> start, top-3 routes and their overlap with the corridor.

    python -m scripts.wave_demo [--config config/huachiew_wide.yaml]

Writes <data>/wave_static.json = {edges: [{id, T}]} for the visual.
"""
import argparse
import json
import time
from pathlib import Path

import sumolib
from xml.etree import ElementTree

from planner.corridor import route_from_shape, route_shape
from planner.costs import Costs
from planner.netcfg import ROOT, load
from planner.routes import candidates, eta, locate, overlap, shortest_distance, wave


def poi_xy(poi_path, pid):
    for p in ElementTree.parse(poi_path).getroot().iter("poi"):
        if p.get("id") == pid:
            return float(p.get("x")), float(p.get("y"))
    raise ValueError(f"no poi {pid}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew_wide.yaml")
    args = ap.parse_args()
    _, net_path, poi, data = load(args.config)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    corridor = route_from_shape(net, route_shape(poi))

    def edge_at(pid, prefer):
        near = locate(net, *poi_xy(poi, pid), r=100)  # the hospital POI is 40-70 m off the roads
        return prefer if prefer in near else near[0]   # the corridor's own end edge if it is near the POI

    start, goal = edge_at("start", corridor[0]), edge_at("hospital", corridor[-1])
    costs = Costs.static(net)
    wave(net, costs, goal, [start])  # warm the per-net caches
    t0 = time.perf_counter()
    w = wave(net, costs, goal, [start])
    ms = (time.perf_counter() - t0) * 1000
    print(f"start {start.getID()}  goal {goal.getID()}  corridor {len(corridor)} edges")
    print(f"settled {len(w.order)} of {len(net.getEdges())} edges, {ms:.1f} ms, T(start) = {w.T[start.getID()]:.0f} s")
    sd = shortest_distance(net, start, goal)
    for name, r in [(str(i + 1), r) for i, r in enumerate(candidates(net, costs, start, goal))]:
        print(f"{name}: eta {r.eta_s:.0f} s  length {r.length_m:.0f} m  edges {len(r.edges)}  "
              f"overlap with corridor {100 * overlap(r.edges, corridor):.0f}%")
    for name, edges in [("corridor", corridor), ("shortest distance", sd)]:
        print(f"{name}: eta {eta(costs, edges):.0f} s  length {sum(e.getLength() for e in edges):.0f} m  "
              f"edges {len(edges)}  overlap with corridor {100 * overlap(edges, corridor):.0f}%")
    out = data / "wave_static.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"edges": [{"id": i, "T": round(t, 1)} for i, t in w.T.items()]}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

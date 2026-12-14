"""JSON documents for the app: the explored travel-time wave and the candidate routes (lat/lon, 5 decimals).

Pure Python on sumolib edges (no TraCI). `explored_doc` has the shape of the hub's explored-wave document:
{plan_id, version, from: "destination", t_max_s, edges: [{line: [[lat, lon], ...], t_s}]}.
"""
import json
from collections import Counter

MAX_BYTES = 295_000          # the app asks for under 300 kB
TOLERANCES_M = (2, 4, 8, 16)  # line simplification tried in turn until the explored doc fits
ROUTE_TOL_M = 1.5
RADIUS = 1.2                  # the wave is shown out to this multiple of the chosen route's ETA


def _rdp(pts, tol):
    """Douglas-Peucker on (x, y) points; tol in the same unit."""
    if len(pts) < 3:
        return list(pts)
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        (ax, ay), (bx, by) = pts[a], pts[b]
        dx, dy = bx - ax, by - ay
        n2 = dx * dx + dy * dy
        far, far_d = None, tol
        for i in range(a + 1, b):
            px, py = pts[i]
            if n2 == 0:
                d = ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
            else:
                u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n2))
                d = ((px - ax - u * dx) ** 2 + (py - ay - u * dy) ** 2) ** 0.5
            if d > far_d:
                far, far_d = i, d
        if far is not None:
            keep[far] = True
            stack += [(a, far), (far, b)]
    return [p for p, k in zip(pts, keep) if k]


def _latlon(net, pts, tol):
    """Simplified SUMO x,y points as [[lat, lon], ...] with 5 decimals, consecutive duplicates removed."""
    out = []
    for x, y in _rdp(pts, tol):
        lon, lat = net.convertXY2LonLat(x, y)
        p = [round(lat, 5), round(lon, 5)]
        if not out or out[-1] != p:
            out.append(p)
    return out


def _size(doc):
    return len(json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode())


def explored_doc(net, wave, chosen_eta_s, plan_id=None, version=0, max_edges=3000):
    """The wave's edges with t_s <= 1.2 x chosen_eta_s, sorted by t_s, at most max_edges (the nearest to the goal) and
    under MAX_BYTES (lines simplified by 2, 4, 8, 16 m in turn, then the farthest edges dropped). t_max_s is the
    radius shown: 1.2 x the ETA, or the last kept t_s if the cap cut the wave short."""
    t_max = RADIUS * chosen_eta_s
    inside = sorted(((t, i) for i, t in wave.T.items() if t <= t_max), key=lambda x: x[0])
    todo = inside[:max_edges]
    shown = t_max if len(todo) == len(inside) else todo[-1][0]
    for tol in TOLERANCES_M:
        edges = []
        for t, i in todo:
            line = _latlon(net, net.getEdge(i).getShape(), tol)
            if len(line) >= 2:
                edges.append({"line": line, "t_s": round(t, 1)})
        doc = {"plan_id": plan_id, "version": version, "from": "destination",
               "t_max_s": round(shown, 1), "edges": edges}
        if _size(doc) <= MAX_BYTES:
            return doc
    while _size(doc) > MAX_BYTES:
        edges = edges[:int(len(edges) * 0.9)]
        doc.update(edges=edges, t_max_s=edges[-1]["t_s"])
    return doc


def _polyline(net, edges, tol=ROUTE_TOL_M):
    pts = []
    for e in edges:
        pts += e.getShape()
    return _latlon(net, pts, tol)


def _main_street(edges, skip=()):
    """Name with the most length among the edges not in skip (all edges if none are left)."""
    for pool in ([e for e in edges if e.getID() not in skip], list(edges)):
        by_name = Counter()
        for e in pool:
            if e.getName():
                by_name[e.getName()] += e.getLength()
        if by_name:
            return by_name.most_common(1)[0][0]
    return ""


def routes_doc(net, candidates, chosen_index, incident=None):
    """{chosen, alternatives (at most 2 others, by eta), incidents}. candidates: planner.routes.Route list (eta_s as it
    should be shown). via: the street with the most length on the route outside the chosen route (the main street for
    the chosen one, or if the whole alternative is shared). incident: the metrics.json "incident" dict or None."""
    chosen = candidates[chosen_index]
    shared = {e.getID() for e in chosen.edges}

    def one(r, skip):
        return {"polyline": _polyline(net, r.edges), "eta_s": round(r.eta_s), "distance_m": round(r.length_m),
                "via": _main_street(r.edges, skip)}

    others = sorted((r for i, r in enumerate(candidates) if i != chosen_index), key=lambda r: r.eta_s)[:2]
    incidents = []
    if incident:
        name = net.getEdge(incident["edges"][0]).getName()
        incidents.append({"lat": round(incident["lat"], 5), "lon": round(incident["lon"], 5),
                          "note": f"Road blocked{' on ' + name if name else ''}, {incident['length_m']} m"})
    return {"chosen": one(chosen, ()), "alternatives": [one(r, shared) for r in others], "incidents": incidents}

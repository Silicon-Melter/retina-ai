"""Corridor model: traffic-light control points (CPs) and links along a route."""
from dataclasses import dataclass
from xml.etree import ElementTree

import sumolib


@dataclass
class Light:
    """One traffic light passed on the route."""
    tls: str
    from_edge: str
    to_edge: str
    approach: list[int]  # linkIndex of all connections from from_edge under this tls
    route: list[int]     # linkIndex of connections from from_edge to to_edge (subset of approach)


@dataclass
class CP:
    """Control point: lights less than merge_m apart; pos_m is the first light's stop line along the route."""
    lights: list[Light]
    pos_m: float


@dataclass
class Link:
    """Road between control points (edge ids), with its vehicle storage."""
    edges: list[str]
    length_m: float
    storage_veh: float


def route_shape(poi_path) -> list[tuple[float, float]]:
    """Points of the <poly id="route"> in a poi.xml."""
    for poly in ElementTree.parse(poi_path).getroot().iter("poly"):
        if poly.get("id") == "route":
            return [tuple(map(float, p.split(","))) for p in poly.get("shape").split()]
    raise ValueError(f"no <poly id='route'> in {poi_path}")


def route_from_shape(net, pts, delta=20.0) -> list:
    """Map a polyline to net edges and drop loops, so no edge repeats and no junction is visited twice."""
    out = []
    for e in sumolib.route.mapTrace(pts, net, delta, fillGaps=500):
        if e in out:
            del out[out.index(e) + 1:]
        else:
            out.append(e)
    # a wiggle in the polyline can map to a detour into a side street and back (e.g. a U-turn on a stub); cut it
    # when the edge before the detour connects directly to the edge after it
    i = 0
    while i < len(out):
        for j in range(len(out) - 1, i + 1, -1):
            if out[j].getFromNode() == out[i].getToNode() and out[i].getConnections(out[j]):
                del out[i + 1:j]
                break
        i += 1
    # a shape that starts inside a joined junction maps to an edge that does not lead on (PN-10 on the E4b net): drop
    # leading edges until the route connects
    while len(out) > 1 and not out[0].getConnections(out[1]):
        out.pop(0)
    return out


def build(net, edges, merge_m=60.0) -> tuple[list[CP], list[Link]]:
    """Find the CPs along a route and the links between them."""
    # lights in route order, each with its stop-line distance and the route index of its from_edge
    found = []  # (dist, index, Light)
    dist = 0.0
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        dist += a.getLength()
        by_tls = {}
        for conns in a.getOutgoing().values():
            for c in conns:
                if c.getTLSID():
                    by_tls.setdefault(c.getTLSID(), []).append(c)
        for tls, conns in by_tls.items():
            approach = sorted(c.getTLLinkIndex() for c in conns)
            route = sorted(c.getTLLinkIndex() for c in conns if c.getTo() == b)
            if route:
                found.append((dist, i, Light(tls, a.getID(), b.getID(), approach, route)))

    cps, idx = [], []  # idx: [first light's edge index, last light's edge index] per CP
    prev = None
    for d, i, light in found:
        if prev is not None and d - prev < merge_m:
            cps[-1].lights.append(light)
            idx[-1][1] = i
        else:
            cps.append(CP([light], d))
            idx.append([i, i])
        prev = d

    ids = [e.getID() for e in edges]
    starts = [0] + [last + 1 for _, last in idx]
    ends = [first + 1 for first, _ in idx] + [len(edges)]
    links = []
    for s, e in zip(starts, ends):
        seg = edges[s:e]
        links.append(Link([x.getID() for x in seg], sum(x.getLength() for x in seg),
                          sum(x.getLength() * x.getLaneNumber() for x in seg) / 7.5))
    return cps, links


def amb_lane(edge, next_edge) -> int:
    """Highest-index lane of edge that connects to next_edge (top lane if next_edge is None)."""
    if next_edge is None:
        return edge.getLaneNumber() - 1
    lanes = [c.getFromLane().getIndex() for c in edge.getConnections(next_edge)]
    if not lanes:
        raise ValueError(f"no lane of {edge.getID()} connects to {next_edge.getID()}")
    return max(lanes)

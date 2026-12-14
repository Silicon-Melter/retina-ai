"""Incident: a stretch of road crawls at 1 m/s for a while (traci.lane.setMaxSpeed), to test route choice."""
import traci
from sumolib.geomhelper import positionAtShapeOffset

START_S, DURATION_S, SPEED = 700, 900, 1.0
MIN_M, MAX_M = 300, 500


def stretch(edges, lo, hi, centre_m, min_m=MIN_M, max_m=MAX_M):
    """Contiguous indices within edges[lo:hi], grown from the edge at centre_m (m along edges) one neighbour at a time
    (the side that has grown less first) until the length reaches min_m; a neighbour that would pass max_m is skipped."""
    cum = [0.0]
    for e in edges:
        cum.append(cum[-1] + e.getLength())
    a0 = next((i for i in range(lo, hi) if cum[i + 1] > centre_m), hi - 1)
    a, b = a0, a0 + 1  # the stretch is edges[a:b]
    while cum[b] - cum[a] < min_m:
        opts = []  # (length grown on that side so far, new a, new b)
        if a > lo:
            opts.append((cum[a0] - cum[a], a - 1, b))
        if b < hi:
            opts.append((cum[b] - cum[a0 + 1], a, b + 1))
        opts = [o for o in sorted(opts) if cum[o[2]] - cum[o[1]] <= max_m]
        if not opts:
            break
        _, a, b = opts[0]
    return list(range(a, b))


def route_middle(edges, name_of=lambda e: e.getName()):
    """(lo, hi, centre_m) of the street at the middle of a route: the run of edges with the same name around it."""
    total = sum(e.getLength() for e in edges)
    cum, m = 0.0, len(edges) - 1
    for i, e in enumerate(edges):
        cum += e.getLength()
        if cum >= total / 2:
            m = i
            break
    lo = hi = m
    while lo > 0 and name_of(edges[lo - 1]) == name_of(edges[m]):
        lo -= 1
    while hi < len(edges) - 1 and name_of(edges[hi + 1]) == name_of(edges[m]):
        hi += 1
    return lo, hi + 1, total / 2


def midpoint(net, edges):
    """Lat/lon of the point halfway along the edges' first lanes."""
    half, pos = sum(e.getLength() for e in edges) / 2, None
    for e in edges:
        if half <= e.getLength():
            pos = positionAtShapeOffset(e.getShape(), half)
            break
        half -= e.getLength()
    lon, lat = net.convertXY2LonLat(*pos)
    return {"lat": round(lat, 6), "lon": round(lon, 6)}


def resolve(net, spec, corridor, route1, links):
    """Edges of the incident: 'none' -> [], 'route1' -> a stretch of the street at the middle of route1,
    'corridor' -> a stretch of the corridor's second link (CP 0 to CP 1), else comma-separated edge ids."""
    if spec == "none":
        return []
    if spec == "route1":
        lo, hi, c = route_middle(route1)
        return [route1[i] for i in stretch(route1, lo, hi, c)]
    if spec == "corridor":
        ids = [e.getID() for e in corridor]
        lo, hi = ids.index(links[1].edges[0]), ids.index(links[1].edges[-1]) + 1
        cum = sum(e.getLength() for e in corridor[:lo]) + links[1].length_m / 2
        return [corridor[i] for i in stretch(corridor, lo, hi, cum)]
    return [net.getEdge(i) for i in spec.split(",")]


class Incident:
    """Slows the edges to SPEED m/s from START_S for DURATION_S, then restores their lanes' speeds."""

    def __init__(self, net, edges):
        self.edges = edges
        self.lanes = {ln.getID(): None for e in edges for ln in e.getLanes()}
        self.info = {"edges": [e.getID() for e in edges], "length_m": round(sum(e.getLength() for e in edges)),
                     "start_s": START_S, "end_s": START_S + DURATION_S, "speed_ms": SPEED, **midpoint(net, edges)} \
            if edges else None

    def step(self, t):
        if t == START_S:
            for ln in self.lanes:
                self.lanes[ln] = traci.lane.getMaxSpeed(ln)
                traci.lane.setMaxSpeed(ln, SPEED)
        elif t == START_S + DURATION_S:
            for ln, v in self.lanes.items():
                traci.lane.setMaxSpeed(ln, v)

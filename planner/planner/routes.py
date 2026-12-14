"""Route search: a travel-time wave out of the goal over every road, and the top-k distinct routes from it.

Edge-based Dijkstra on sumolib edges (passenger-allowed connections, no U-turns). Pure Python, no TraCI.
"""
import heapq
from dataclasses import dataclass

from planner.costs import Costs, cached

DUP_OVERLAP = 0.95   # an extra route this close to a kept one is a duplicate


def locate(net, x, y, r=40):
    """Passenger-allowed edges within r metres of (x, y), nearest first."""
    near = sorted(net.getNeighboringEdges(x, y, r), key=lambda ed: ed[1])
    return [e for e, _ in near if e.allows("passenger")]


def _preds(net):
    """{edge id: [(predecessor edge, key into Costs.turn)]} over passenger connections, U-turns dropped."""
    def make():
        out = {}
        for e in net.getEdges():
            if not e.allows("passenger"):
                continue
            for to, conns in e.getOutgoing().items():
                ok = [c for c in conns if c.getDirection() != "t"
                      and c.getFromLane().allows("passenger") and c.getToLane().allows("passenger")]
                if ok and to.allows("passenger"):
                    out.setdefault(to.getID(), []).append((e, (e.getID(), to.getID())))
        return out
    return cached(net, "preds", make)


@dataclass
class Wave:
    net: object
    goal: str
    T: dict      # edge id -> seconds from the start of the edge to the middle of the goal edge
    next: dict   # edge id -> next edge id towards the goal (tree)
    order: list  # edge ids in settle order


def wave(net, costs, goal_edge, stop_edges=None, t_max=None):
    """Reverse Dijkstra from goal_edge. T(goal) = tt/2 (arrive mid-edge); T(p) = tt(p) + turn(p->e) + T(e).

    Stops when every stop edge is settled and T has passed 1.1 x the largest of their T, or at t_max.
    """
    goal = goal_edge.getID()
    preds = _preds(net)
    T, nxt, order = {}, {}, []
    best = {goal: costs.tt[goal] / 2}
    heap = [(best[goal], goal)]
    left = {e.getID() for e in (stop_edges or [])}
    limit = None
    while heap:
        t, i = heapq.heappop(heap)
        if i in T:
            continue
        if (t_max is not None and t > t_max) or (limit is not None and t > limit):
            break
        T[i] = t
        order.append(i)
        if stop_edges and limit is None:
            left.discard(i)
            if not left:
                limit = 1.1 * max(T[e.getID()] for e in stop_edges)
        for p, key in preds.get(i, ()):
            pid = p.getID()
            if pid in T:
                continue
            c = t + costs.tt[pid] + costs.turn.get(key, 0.0)
            if c < best.get(pid, float("inf")):
                best[pid] = c
                nxt[pid] = i
                heapq.heappush(heap, (c, pid))
    return Wave(net, goal, T, {k: v for k, v in nxt.items() if k in T}, order)


def path(w, start_edge):
    """Edges from start_edge to the goal along the wave's tree, or None if the wave did not reach it."""
    i = start_edge.getID()
    if i not in w.T:
        return None
    out = [i]
    while i != w.goal:
        i = w.next[i]
        out.append(i)
    return [w.net.getEdge(i) for i in out]


@dataclass
class Route:
    edges: list
    eta_s: float
    length_m: float


def eta(costs, edges):
    """Travel time of an edge list under costs, to the middle of its last edge (the wave's convention)."""
    t = costs.tt[edges[-1].getID()] / 2
    for a, b in zip(edges, edges[1:]):
        t += costs.tt[a.getID()] + costs.turn.get((a.getID(), b.getID()), 0.0)
    return t


def overlap(a, b):
    """Length shared by two edge lists, as a fraction of the shorter one."""
    ids = {e.getID() for e in b}
    shared = sum(e.getLength() for e in a if e.getID() in ids)
    return shared / min(sum(e.getLength() for e in a), sum(e.getLength() for e in b))


def _route(costs, edges):
    return Route(edges, eta(costs, edges), sum(e.getLength() for e in edges))


def best_path(net, costs, start_edge, goal_edge):
    return path(wave(net, costs, goal_edge, [start_edge]), start_edge)


def shortest_distance(net, start_edge, goal_edge):
    """Edge list of the shortest route by length (same search, tt = length)."""
    dist = Costs({e.getID(): e.getLength() for e in net.getEdges()})
    return best_path(net, dist, start_edge, goal_edge)


def candidates(net, costs, start_edge, goal_edge, k=3, penalty=1.5, max_overlap=0.7, max_ratio=1.5, extra=()):
    """Up to k distinct routes by the penalty method, plus any distinct `extra` edge lists; sorted by true eta.

    Each round finds the best path under the current costs, then multiplies the tt of its edges by `penalty`. A path is
    kept if its overlap with every kept path is <= max_overlap and its true eta is <= max_ratio x the best.
    """
    kept, pen = [], costs
    for _ in range(3 * k):
        edges = best_path(net, pen, start_edge, goal_edge)
        if edges is None:
            break
        r = _route(costs, edges)
        if (all(overlap(edges, q.edges) <= max_overlap for q in kept)
                and (not kept or r.eta_s <= max_ratio * kept[0].eta_s)):
            kept.append(r)
            if len(kept) == k:
                break
        pen = pen.penalised(edges, penalty)
    for edges in extra:
        if all(overlap(edges, q.edges) < DUP_OVERLAP for q in kept):
            kept.append(_route(costs, edges))
    return sorted(kept, key=lambda r: r.eta_s)


def via_names(edges):
    """Street names along an edge list, consecutive repeats collapsed and unnamed edges skipped."""
    out = []
    for e in edges:
        if e.getName() and (not out or out[-1] != e.getName()):
            out.append(e.getName())
    return out

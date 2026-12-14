"""Score candidate routes by the scheduler's predicted arrival and pick one with hysteresis."""
import math
from dataclasses import replace

from planner.corridor import build
from planner.routes import candidates
from planner.schedule import CHAIN_KW, chained, clear_time, schedule
from planner.state import RouteView, from_traci


def arrival(view, ins, now, chain=False):
    """Predicted arrival (SUMO s) at the end of the route: the schedule's last CP plus the free time left after it.
    With no CP it is now + the sum of the route's tt. Pure. chain: count the holds a queue needs (schedule off_s)."""
    if not ins:
        return now + sum(view.tt)
    plans = schedule(ins, now, **(CHAIN_KW if chain else {}))
    return plans[-1].arrive_s + view.time_between(view.stop_m[len(ins) - 1], view.cum[-1])


def inputs(net, route, view_tt=None, amb_pos=0.0, cps_builder=build, exit_model=False, chain=False):
    """(view, cps, ins) of a route: its RouteView, control points and the scheduler's inputs read from TraCI."""
    cps, _ = cps_builder(net, route.edges)
    view = RouteView(route.edges, cps, tt=view_tt)
    return view, cps, from_traci(view, amb_pos, range(len(cps)), exit_model=exit_model, chain=chain)


def score(net, route, now, view_tt=None, amb_pos=0.0, cps_builder=build, exit_model=False, chain=False):
    """The route with eta_s replaced by the predicted arrival time (absolute SUMO s) when the clearing planner runs
    on it: from_traci reads the queues on its lights (TraCI), then schedule. view_tt: costs.tt dict or None (free)."""
    view, _, ins = inputs(net, route, view_tt, amb_pos, cps_builder, exit_model, chain)
    return replace(route, eta_s=arrival(view, ins, now, chain))


def explain(net, view, cps, ins, now, chain=False):
    """One row per CP saying what the plan does there and why it waits (if it does). Pure; same ins as the plan."""
    rows = []
    for i, (c, p) in enumerate(zip(ins, schedule(ins, now, **(CHAIN_KW if chain else {})))):
        lon, lat = net.convertXY2LonLat(*net.getEdge(cps[i].lights[0].from_edge).getToNode().getCoord())
        if p.delay_s < 5:
            why = "ok"
        elif p.holds > 1 and chained(ins, i):
            why = "next signal's queue blocks the exit"
        elif c.queue_veh > c.exit_free and c.exit_rate < c.sat_vps:
            why = "exit full"
        elif p.capped:
            why = "over the 90 s hold limit"
        else:
            why = "too close to flush"
        rows.append({"cp": i, "lat": round(lat, 6), "lon": round(lon, 6), "lanes": len(view.lanes[view.first[i]]),
                     "queue_veh": round(c.queue_veh, 1),
                     "exit_free_veh": None if math.isinf(c.exit_free) else round(c.exit_free, 1),
                     "exit_rate_vps": None if math.isinf(c.exit_rate) else round(c.exit_rate, 2),
                     "clear_s": round(clear_time(c), 1), "reach_s": round(p.arrive_s - p.delay_s - now, 1),
                     "green_in_s": round(p.green_s - now, 1), "delay_s": round(p.delay_s, 1), "capped": p.capped,
                     "reason": why})
        if chain:  # the chain model's inputs: room and start lag of the link before this CP, holds its queue needs
            rows[-1].update(room_veh=None if c.room_veh is None else round(c.room_veh, 1), lag_s=round(c.lag_s, 1),
                            holds=p.holds)
    return rows


def choose(routes, current=None, min_gain_s=10.0):
    """Fastest route by eta_s, but keep `current` (matched by its edge ids) unless another is more than min_gain_s
    faster. A current route not among routes is dropped."""
    best = min(routes, key=lambda r: r.eta_s)
    if current is not None:
        ids = [e.getID() for e in current.edges]
        for r in routes:
            if [e.getID() for e in r.edges] == ids:
                return best if best.eta_s < r.eta_s - min_gain_s else r
    return best


def pick_route(net, costs, start, goal, corridor, now, k=3, exit_model=False, chain=False):
    """The k penalty routes plus the corridor, each scored by the clearing planner's predicted arrival on live costs.
    Returns (candidates, predicted seconds from now for each, index of the lowest). Needs TraCI (score)."""
    cands = candidates(net, costs, start, goal, k, extra=[corridor])
    pred = [score(net, r, now, costs.tt, exit_model=exit_model, chain=chain).eta_s - now for r in cands]
    return cands, pred, min(range(len(cands)), key=pred.__getitem__)

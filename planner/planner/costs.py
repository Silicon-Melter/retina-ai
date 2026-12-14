"""Travel-time costs for route search: per edge (s) and per turn (s), static or from SUMO's live state.

The edge time is the RouteView rule (planner.state): length / min(speed, 60 km/h) x 1.25, doubled on 1-lane edges.
"""
import math
from dataclasses import dataclass, field

from planner.state import CAP_MS, TT_FACTOR

# expected wait at a signalised connection (s): the ambulance arrives at a random point of a ~90 s cycle and, without
# the planner's early green, waits about half the red (~20-30 s) with probability ~0.5 of arriving on red
TLS_TURN_S = 10.0
SAT_VPS_LANE = 0.5   # discharge per lane at a green stop line, as in planner.state
TAU_S = 30.0         # memory of the exponential moving average


def free_tt(edge):
    """Free-flow ambulance travel time over the edge (s)."""
    t = edge.getLength() / min(edge.getSpeed(), CAP_MS) * TT_FACTOR
    return t * 2 if edge.getLaneNumber() == 1 else t


def cached(net, key, make):
    cache = net.__dict__.setdefault("_planner_cache", {})
    if key not in cache:
        cache[key] = make()
    return cache[key]


def tls_turns(net):
    """{(from edge id, to edge id): [from-lane ids]} of every signalised connection."""
    def make():
        out = {}
        for e in net.getEdges():
            for conns in e.getOutgoing().values():
                for c in conns:
                    if c.getTLSID():
                        lanes = out.setdefault((e.getID(), c.getTo().getID()), [])
                        if c.getFromLane().getID() not in lanes:
                            lanes.append(c.getFromLane().getID())
        return out
    return cached(net, "tls_turns", make)


@dataclass
class Costs:
    tt: dict                                  # edge id -> seconds to drive the edge
    turn: dict = field(default_factory=dict)  # (from id, to id) -> seconds of delay at the junction; absent = 0
    t: float | None = None                    # SUMO time of the last update (live costs)

    @classmethod
    def static(cls, net):
        return cls({e.getID(): free_tt(e) for e in net.getEdges()}, {k: TLS_TURN_S for k in tls_turns(net)})

    @classmethod
    def from_traci(cls, net, prev=None, alpha=None):
        """Live costs from the current SUMO step.

        Edge: max(free_tt, length / max(mean speed, 1 m/s)); an empty edge is free_tt. Turn at a light: TLS_TURN_S +
        halting vehicles in the lanes leading to that turn / (0.5 veh/s per such lane).
        Smoothed against prev as an exponential moving average, alpha = 1 - exp(-dt / 30 s) for the dt since prev
        (pass alpha to override); with no prev the observation is taken as is. No search; O(edges + light lanes).
        """
        import traci
        import traci.constants as tc
        now = traci.simulation.getTime()
        a = 1.0 if prev is None else (alpha if alpha is not None
                                      else 1 - math.exp(-max(now - (prev.t or 0.0), 0.0) / TAU_S))
        # one subscription per edge and per light lane (a direct call per edge took ~200 ms on the wide net);
        # results exist from the step after subscribing, and an empty result means a new TraCI connection, so
        # (re)subscribe and read directly this once
        speed, halt = traci.edge.getAllSubscriptionResults(), traci.lane.getAllSubscriptionResults()
        if not speed:
            for e in net.getEdges():
                traci.edge.subscribe(e.getID(), [tc.LAST_STEP_MEAN_SPEED])
            for lanes in tls_turns(net).values():
                for ln in lanes:
                    traci.lane.subscribe(ln, [tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
        tt = {}
        for e in net.getEdges():
            i = e.getID()
            free = free_tt(e)
            v = speed[i][tc.LAST_STEP_MEAN_SPEED] if i in speed else traci.edge.getLastStepMeanSpeed(i)
            obs = free if v < 0 else max(free, e.getLength() / max(v, 1.0))  # v < 0: no vehicles
            tt[i] = obs if prev is None else prev.tt[i] + a * (obs - prev.tt[i])
        turn = {}
        for k, lanes in tls_turns(net).items():
            h = sum(halt[ln][tc.LAST_STEP_VEHICLE_HALTING_NUMBER] if ln in halt
                    else traci.lane.getLastStepHaltingNumber(ln) for ln in lanes)
            obs = TLS_TURN_S + h / (SAT_VPS_LANE * len(lanes))
            old = TLS_TURN_S if prev is None else prev.turn.get(k, TLS_TURN_S)
            turn[k] = obs if prev is None else old + a * (obs - old)
        return cls(tt, turn, now)

    def penalised(self, edges, factor):
        """Copy with the tt of the given edges multiplied by factor (turns unchanged)."""
        tt = dict(self.tt)
        for e in edges:
            tt[e.getID()] *= factor
        return Costs(tt, self.turn, self.t)

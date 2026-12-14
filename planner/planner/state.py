"""The planner's view of the corridor: per-CP queue, free storage, discharge rate and travel time.

v1 reads SUMO's true state through TraCI; camera lane_state replaces it at camera junctions later (M6).
"""
import math
import statistics

import traci

from planner.schedule import CPIn

SAT_VPS_LANE = 0.5   # discharge per lane at a green stop line (1800 veh/h)
TT_FACTOR = 1.25     # empty-road ambulance trip 251 s vs 196 s at speed limits (capped 60 km/h)
CAP_MS = 60 / 3.6
CAR_M = 7.5
SHORT_M = 30.0
EXIT_M = 150.0          # how far beyond a CP's last light the free space is counted
EXIT_RATE_FLOOR = 0.05  # veh/s: a standing exit still leaks a car every 20 s
STAND_MS = 2.0          # chain model: a vehicle slower than this is part of a standing queue
START_S = 1.0           # chain model: each queued vehicle starts this long after the one ahead (SUMO's tau)


class RouteView:
    """Static route geometry for reading the corridor state."""

    def __init__(self, edges, cps, tt=None):
        """tt: optional travel time (s) per route edge, as a list aligned with edges or a dict by edge id; the default
        is the free-flow estimate."""
        self.ids = [e.getID() for e in edges]
        self.cum = [0.0]
        for e in edges:
            self.cum.append(self.cum[-1] + e.getLength())
        # lanes of each route edge that lead on along the route (computed from the end backwards). Through edges
        # shorter than SHORT_M there is no room to change lanes, so a lane must connect to a lane that leads on:
        # at Phan Fa 4 lanes of 24681047#4 enter the junction, but only 1 reaches the 2-lane part beyond it
        idx = [set(range(edges[-1].getLaneNumber()))]
        for k in range(len(edges) - 2, -1, -1):
            nxt = edges[k + 1]
            ok = idx[0] if nxt.getLength() < SHORT_M else set(range(nxt.getLaneNumber()))
            conns = edges[k].getConnections(nxt)
            # a chain of short edges can leave no lane that leads on (e.g. 156420655#6 -> 156420649, 13 m): then
            # any lane that reaches the next edge, so the CP still has a discharge rate and a queue count
            idx.insert(0, {c.getFromLane().getIndex() for c in conns if c.getToLane().getIndex() in ok}
                       or {c.getFromLane().getIndex() for c in conns})
        self.lanes = [[f"{e.getID()}_{i}" for i in sorted(ix)] for e, ix in zip(edges, idx)]
        self.all_lanes = [[ln.getID() for ln in e.getLanes() if ln.allows("passenger")] for e in edges]
        if tt is None:
            self.tt = [e.getLength() / min(e.getSpeed(), CAP_MS) * TT_FACTOR for e in edges]
        else:
            self.tt = [tt[i] for i in self.ids] if isinstance(tt, dict) else list(tt)
        # per CP: route-edge index of its first and last light's from_edge
        self.first = [self.ids.index(cp.lights[0].from_edge) for cp in cps]
        self.last = [self.ids.index(cp.lights[-1].from_edge) for cp in cps]
        self.stop_m = [self.cum[i + 1] for i in self.first]
        self.passed_m = [self.cum[i + 1] for i in self.last]
        self.sat = [SAT_VPS_LANE * len(self.lanes[i]) for i in self.first]

    def time_between(self, a_m, b_m):
        """Free travel time (s) along the route from position a_m to b_m."""
        t = 0.0
        for k, tt in enumerate(self.tt):
            lo, hi = max(a_m, self.cum[k]), min(b_m, self.cum[k + 1])
            if hi > lo:
                t += tt * (hi - lo) / (self.cum[k + 1] - self.cum[k])
        return t


def exit_state(view, i):
    """(exit_free, exit_rate) beyond CP i, read from TraCI: the vehicles of free space on the route's next EXIT_M
    metres and the veh/s at which it drains (the next CP's discharge if the window reaches its stop line, else the
    lanes' mean speed over CAR_M with a floor; inf if nobody is there to measure). (inf, inf) if the route ends."""
    free, left, lanes_min, speeds, reached = 0.0, EXIT_M, None, [], False
    walked = False
    for k in range(view.last[i] + 1, len(view.ids)):
        if left <= 0:
            break
        walked = True
        length = view.cum[k + 1] - view.cum[k]
        lim = min(length, left)
        for lane in view.lanes[k]:
            free += lim / CAR_M
            for v in traci.lane.getLastStepVehicleIDs(lane):
                if v != "amb" and traci.vehicle.getLanePosition(v) < lim:
                    free -= 1
                    speeds.append(traci.vehicle.getSpeed(v))
        lanes_min = len(view.lanes[k]) if lanes_min is None else min(lanes_min, len(view.lanes[k]))
        left -= length
        if i + 1 < len(view.first) and k == view.first[i + 1]:
            reached = True
            break
    if not walked:
        return math.inf, math.inf
    if reached:
        rate = view.sat[i + 1]
    elif speeds:
        rate = max(EXIT_RATE_FLOOR, lanes_min * statistics.fmean(speeds) / CAR_M)
    else:
        rate = math.inf
    return max(free, 0.0), rate


def chain_state(view, i):
    """(room_veh, lag_s) of the link before CP i (from the previous CP, or the route's start), read from TraCI. Per
    edge and lane the queue's tail is the standing vehicle furthest from the stop line. room: the vehicles the link
    takes until its fullest lane blocks the entry (a queue in one lane holds up everyone behind the first vehicle that
    needs it: lanes x the fullest lane's free length, per edge). lag: the fullest lane's queue x START_S."""
    lo = view.last[i - 1] + 1 if i > 0 else 0
    room = lag = 0.0
    for k in range(lo, view.first[i] + 1):
        length = view.cum[k + 1] - view.cum[k]
        tail = length  # the shortest free length over the edge's lanes
        for lane in view.all_lanes[k]:
            for v in traci.lane.getLastStepVehicleIDs(lane):  # sorted from the lane's start
                if v != "amb" and traci.vehicle.getSpeed(v) < STAND_MS:
                    tail = min(tail, max(0.0, traci.vehicle.getLanePosition(v) - traci.vehicle.getLength(v)))
                    break
        room += len(view.all_lanes[k]) * tail / CAR_M
        lag += (length - tail) / CAR_M * START_S
    return room, lag


def from_traci(view, amb_pos, todo, green_since=None, exit_model=False, chain=False):
    """CPIn for each CP index in todo (in route order), seen from an ambulance at amb_pos metres along the route.

    green_since: {cp index: time its approach went green} for CPs already serving. exit_model: also read the free
    space and drain rate beyond each CP (exit_state). chain: also read the room and start lag of the link before each
    CP but the first (chain_state).
    """
    out, prev_m = [], amb_pos
    for i in todo:
        lo = view.last[i - 1] + 1 if i > 0 else 0  # route edges from the previous CP to this CP's last light
        queue = free = 0.0
        for k in range(lo, view.last[i] + 1):
            for lane in view.lanes[k]:
                vehs = traci.lane.getLastStepVehicleIDs(lane)
                if k <= view.first[i]:  # the link before this CP (not inside it) holds the released cars
                    free += traci.lane.getLength(lane) / CAR_M - len(vehs)
                for v in vehs:
                    # every car ahead counts, moving or not: a slow-moving queue still has to clear (counting only
                    # cars under 2 m/s gave 378 s at mid vs 354 s)
                    if v != "amb" and view.cum[k] + traci.vehicle.getLanePosition(v) > amb_pos:
                        queue += 1
        exit_kw = dict(zip(("exit_free", "exit_rate"), exit_state(view, i))) if exit_model else {}
        if chain and i > 0:
            exit_kw.update(zip(("room_veh", "lag_s"), chain_state(view, i)))
        out.append(CPIn(view.time_between(prev_m, view.stop_m[i]), queue, max(free, 0.0), view.sat[i],
                        (green_since or {}).get(i), **exit_kw))
        prev_m = max(prev_m, view.stop_m[i])
    return out

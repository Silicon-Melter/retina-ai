"""What cameras would show the planner: a subset of lights observed, noisy queue counts and speeds, and a delay.

The default (everything covered, no noise, no delay) is SUMO's truth, and sim.run then skips this module.
"""
import dataclasses
import math

from planner.costs import SAT_VPS_LANE, TAU_S, TLS_TURN_S, Costs, free_tt, tls_turns
from planner.state import SAT_VPS_LANE as CP_SAT_VPS_LANE


def covered_tls(net, frac, rng):
    """Ids of the lights that have a camera: None (all) for frac >= 1, else round(frac * N) of them, sampled with rng."""
    if frac >= 1:
        return None
    ids = sorted(t.getID() for t in net.getTrafficLights())
    return set(rng.sample(ids, round(frac * len(ids))))


class Sensing:
    def __init__(self, net, covered, queue_sd=0.0, speed_sd=0.0, latency_s=0.0, rng=None):
        self.net, self.covered, self.queue_sd, self.speed_sd, self.latency_s, self.rng = (
            net, covered, queue_sd, speed_sd, latency_s, rng)
        self.history = []  # (t, corrupted Costs), oldest first
        self.smoothed = None

    def is_truth(self):
        return self.covered is None and self.queue_sd == self.speed_sd == self.latency_s == 0

    def edge_covered(self, edge):
        if self.covered is None:
            return True
        node = edge.getToNode()
        return node.getType() == "traffic_light" and node.getID() in self.covered

    def _corrupt(self, raw):
        tt = {}
        for i, v in raw.tt.items():
            edge = self.net.getEdge(i)
            free = free_tt(edge)
            if not self.edge_covered(edge):
                tt[i] = free
            elif self.speed_sd == 0:
                tt[i] = v
            else:
                tt[i] = free + (v - free) * math.exp(self.rng.gauss(0, self.speed_sd))
        lanes = tls_turns(self.net)
        turn = {}
        for k, v in raw.turn.items():
            if not self.edge_covered(self.net.getEdge(k[0])):
                turn[k] = TLS_TURN_S
            elif self.queue_sd == 0:
                turn[k] = v
            else:
                n = len(lanes[k])
                h = (v - TLS_TURN_S) * SAT_VPS_LANE * n
                h = max(0.0, h + self.rng.gauss(0, self.queue_sd * math.sqrt(n)))
                turn[k] = TLS_TURN_S + h / (SAT_VPS_LANE * n)
        return Costs(tt, turn, raw.t)

    def costs(self, t):
        """The planner's live costs at SUMO time t: corrupted, delayed by latency_s, then smoothed as Costs.from_traci does."""
        self.history.append((t, self._corrupt(Costs.from_traci(self.net))))
        old = [h for h in self.history if h[0] <= t - self.latency_s]
        when, c = old[-1] if old else self.history[0]
        prev = self.smoothed
        if prev is None:
            self.smoothed = Costs(dict(c.tt), dict(c.turn), when)
        else:
            a = 1 - math.exp(-max(when - prev.t, 0.0) / TAU_S)
            tt = {i: prev.tt[i] + a * (v - prev.tt[i]) for i, v in c.tt.items()}
            turn = {k: prev.turn.get(k, TLS_TURN_S) + a * (v - prev.turn.get(k, TLS_TURN_S))
                    for k, v in c.turn.items()}
            self.smoothed = Costs(tt, turn, when)
        return self.smoothed

    def observe_cp(self, i, cpin, cp):
        """The clearing controller's input for checkpoint i: its queue as a camera would count it (0 if unobserved,
        and then no exit information either). Lanes = the route view's approach lanes, read back from cpin.sat_vps
        (= SAT_VPS_LANE x lanes). The exit fields (exit model) get noise only when they are finite, the link's room
        (chain model) only when it is given."""
        if self.covered is not None and not any(light.tls in self.covered for light in cp.lights):
            return dataclasses.replace(cpin, queue_veh=0.0, exit_free=math.inf, exit_rate=math.inf, room_veh=None,
                                       lag_s=0.0)
        noisy_rate = self.speed_sd > 0 and math.isfinite(cpin.exit_rate)
        if self.queue_sd == 0 and not noisy_rate:
            return cpin
        q, free, rate = cpin.queue_veh, cpin.exit_free, cpin.exit_rate
        if self.queue_sd > 0:
            lanes = max(1, round(cpin.sat_vps / CP_SAT_VPS_LANE))
            q = max(0.0, q + self.rng.gauss(0, self.queue_sd * math.sqrt(lanes)))
            if math.isfinite(free):
                free = max(0.0, free + self.rng.gauss(0, self.queue_sd * math.sqrt(lanes)))
        if noisy_rate:
            rate = rate * math.exp(self.rng.gauss(0, self.speed_sd))
        out = dataclasses.replace(cpin, queue_veh=q, exit_free=free, exit_rate=rate)
        if self.queue_sd > 0 and cpin.room_veh is not None:  # chain model: the link's room is a count too
            out.room_veh = max(0.0, cpin.room_veh + self.rng.gauss(0, self.queue_sd * math.sqrt(lanes)))
        return out

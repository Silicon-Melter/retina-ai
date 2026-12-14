"""Per-step monitors for one run: the ambulance's trip, spillback, blocked junction boxes, recovery.

Spillback-seconds count, per link after a CP, the seconds its queue reaches back to the CP's exit. Link storage
(all lanes) isn't used for this, because traffic often uses only the lanes that continue along the route.
"""
import traci


class Monitor:
    """Call step(t) after every simulation step; result() at the end."""

    def __init__(self, net, cps, links, amb_depart, warm_from=600):
        self.links = links
        # internal lanes of the CPs' junctions: a halted car there blocks the box
        nodes = {c[0].getEdge().getToNode().getID() for cp in cps for light in cp.lights
                 for c in net.getTLS(light.tls).getConnections()}
        self.box_lanes = [lane for lane in traci.lane.getIDList()
                          if lane.startswith(":") and lane[1:].rsplit("_", 2)[0] in nodes]
        self.amb_depart, self.warm_from = amb_depart, warm_from
        self.amb_arrive = None
        self.amb_stops, self.amb_halted = 0, False
        self.spill_s = [0] * len(links)
        self.box_s = 0
        self.base = []  # route halting per step, warm-up to ambulance depart
        self.link_sum = [0] * len(links)  # the same per link (the road before each CP, then the last link)
        self.recovered = None
        self.teleports = 0

    @staticmethod
    def spills(edge):
        """A halted car within one car length of the edge's start: the queue reaches back into the junction exit."""
        return any(traci.vehicle.getSpeed(v) < 0.1 and traci.vehicle.getLanePosition(v) < 7.5
                   for v in traci.edge.getLastStepVehicleIDs(edge))

    def link_halting(self):
        return [sum(traci.edge.getLastStepHaltingNumber(e) for e in link.edges) for link in self.links]

    def step(self, t):
        self.teleports += traci.simulation.getStartingTeleportNumber()
        halts = self.link_halting()
        halting = sum(halts)
        if self.warm_from <= t < self.amb_depart:
            self.base.append(halting)
            self.link_sum = [a + b for a, b in zip(self.link_sum, halts)]
        if t < self.amb_depart:
            return
        for i, link in enumerate(self.links[1:], 1):  # link 0 starts at the entry, not at a CP
            if self.spills(link.edges[0]):
                self.spill_s[i] += 1
        self.box_s += sum(traci.lane.getLastStepHaltingNumber(lane) for lane in self.box_lanes)
        if "amb" in traci.vehicle.getIDList():
            halted = traci.vehicle.getSpeed("amb") < 0.1
            self.amb_stops += halted and not self.amb_halted
            self.amb_halted = halted
        elif self.amb_arrive is None and "amb" in traci.simulation.getArrivedIDList():
            self.amb_arrive = t
        if self.amb_arrive is not None and self.recovered is None and self.base \
                and halting <= 1.1 * sum(self.base) / len(self.base):
            self.recovered = t

    def queues(self):
        """Mean halting cars per link between warm-up and ambulance depart (the queue before each CP)."""
        return [round(x / max(len(self.base), 1), 1) for x in self.link_sum]

    def result(self):
        trip = None if self.amb_arrive is None else self.amb_arrive - self.amb_depart
        rec = None if self.recovered is None else self.recovered - self.amb_arrive
        return {"amb_trip_s": trip, "amb_stops": self.amb_stops, "spillback_s": self.spill_s,
                "spillback_total_s": sum(self.spill_s), "junction_box_veh_s": self.box_s, "recovery_s": rec,
                "teleports": self.teleports}

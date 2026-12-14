"""A long-running headless SUMO world for the daemon: background traffic, live costs and a simulated ambulance.

LiveSim is stepped once per wall second. It keeps live Costs, plans an ambulance leg by predicted arrival with
clearing (candidates scored by the scheduler, easiest-to-clear first), builds the clearing actions, drives the
simulated ambulance with NoPreempt or PlannerFixed, and exports a queue level per road. The demand empties at
3600 s, so the simulation restarts at restart_s when no ambulance is driving.
"""
import sumolib
import traci

from planner.choose import arrival, explain, inputs
from planner.corridor import build
from planner.costs import Costs, cached
from planner.routes import best_path, candidates, overlap
from planner.schedule import CHAIN_KW, NEAR_M, schedule
from planner.state import RouteView, from_traci
from sim.controllers import NoPreempt, PlannerFixed
from sim.incident import SPEED
from sim.run import amb_position, route_model, trace_row

COSTS_EVERY = 5  # s between live-cost refreshes
LEVELS = ((20, "blocked"), (10, "jam"), (4, "slow"), (0, "free"))  # the hub's queue rule: queue >= bound -> level


def level(queue):
    """The hub's queue level: < 4 free, 4-9 slow, 10-19 jam, >= 20 blocked."""
    return next(name for bound, name in LEVELS if queue >= bound)


class LiveSim:
    def __init__(self, net, net_path, demand_path, seed=0, warmup_s=600, restart_s=3300, incident_edges=(),
                 sumo_args=(), usual=False, exit_model=False, chain=False):
        self.net, self.net_path, self.demand_path = net, str(net_path), str(demand_path)
        self.seed, self.warmup_s, self.restart_s = seed, warmup_s, restart_s
        self.incident_edges = list(incident_edges)
        self.sumo_args, self.usual, self.exit_model, self.chain = list(sumo_args), usual, exit_model, chain
        self.static, self.last_plan = None, None  # free-flow costs (for the usual route), the latest plan() result
        self.costs = None
        self.n_routes = 0  # kept across restarts so route ids stay unique
        self.ctrl, self.cum, self.driving, self.seen = None, None, False, False
        self.retiring, self.programs = [], {}

    def start(self):
        traci.start([sumolib.checkBinary("sumo"), "-n", self.net_path, "-r", self.demand_path,
                     "--seed", str(self.seed), "--time-to-teleport", "120", "--no-step-log", "true",
                     "--no-warnings", "true", *self.sumo_args])
        traci.vehicletype.copy("DEFAULT_VEHTYPE", "amb")
        traci.vehicletype.setVehicleClass("amb", "emergency")
        traci.vehicletype.setColor("amb", (255, 0, 0, 255))
        for e in self.incident_edges:
            for ln in e.getLanes():
                traci.lane.setMaxSpeed(ln.getID(), SPEED)
        self.ctrl, self.cum, self.driving, self.seen = None, None, False, False
        self.retiring = []  # drivers of a finished or replaced clearing, still handing their lights back
        self.programs = {tls: traci.trafficlight.getProgram(tls) for tls in traci.trafficlight.getIDList()}
        self.costs = None  # the old run's moving average is from another clock
        while self.now < self.warmup_s:
            traci.simulationStep()
            if int(self.now) % COSTS_EVERY == 0:
                self.costs = Costs.from_traci(self.net, self.costs)
        self.costs = Costs.from_traci(self.net, self.costs)

    @property
    def now(self):
        return traci.simulation.getTime()

    def step(self):
        traci.simulationStep()
        t = self.now
        if int(t) % COSTS_EVERY == 0:
            self.costs = Costs.from_traci(self.net, self.costs)
        if self.driving:
            pos = amb_position(self.cum)
            if pos is not None:
                self.seen = True
            elif self.seen:
                self._retire()
                self.driving = False
            else:
                pos = 0.0  # due but not inserted yet: it waits at the route's start
            if self.driving:
                self.ctrl.step(t, pos)
        for d in self.retiring:
            d.step(t)
        self.retiring = [d for d in self.retiring if d.steps]
        if not self.driving and not self.retiring and t >= self.restart_s:
            traci.close()
            self.start()
        return self.now

    def plan(self, start_edge, goal_edge, clear):
        extra = []
        if self.usual:  # one more candidate: the given edge list, or (True) the route that is fastest at free flow
            if self.usual is True:
                self.static = self.static or Costs.static(self.net)
                usual = best_path(self.net, self.static, start_edge, goal_edge)
            else:
                usual = list(self.usual)
            extra = [usual] if usual else []
        cands = candidates(self.net, self.costs, start_edge, goal_edge, k=3, extra=extra)
        if not cands:
            return None
        now = self.now
        pred, why = [], []
        for r in cands:
            view, cps, ins = inputs(self.net, r, self.costs.tt, exit_model=self.exit_model, chain=self.chain)
            pred.append(arrival(view, ins, now, self.chain) - now)
            why.append(explain(self.net, view, cps, ins, now, self.chain))
        best = min(range(len(cands)), key=pred.__getitem__)
        # the usual route's index: candidates() drops an extra that overlaps a kept route by 95 % or more, and that
        # kept route then stands for it
        over = [overlap(extra[0], r.edges) for r in cands] if extra else []
        self.last_plan = {"cands": cands, "pred": pred, "best": best,
                          "eta_s": pred[best] if clear else cands[best].eta_s,
                          "baseline_eta_s": min(r.eta_s for r in cands),
                          "actions": self.actions(cands[best].edges) if clear else [],
                          "why": why,
                          "usual": over.index(max(over)) if over and max(over) >= 0.95 else None}
        return self.last_plan

    def actions(self, edges):
        cps, _ = build(self.net, edges)
        if not cps:
            return []
        view = RouteView(edges, cps, tt=self.costs.tt)
        kw = {"exit_model": True} if self.exit_model else {}
        if self.chain:
            kw["chain"] = True
        ins = from_traci(view, 0.0, range(len(cps)), **kw)
        now = self.now
        plans = schedule(ins, now, **(CHAIN_KW if self.chain else {}))
        return [{"type": "early_green", "junction": f"CP{i + 1}", "at_s": round(p.green_s - now)}
                for i, p in enumerate(plans)]

    def _retire(self):
        """Hand back every light the clearing still holds; its drivers keep stepping (in step) until they're done."""
        if self.ctrl is not None and self.ctrl.__class__ is not NoPreempt:
            t = self.now
            for i, state in enumerate(self.ctrl.state):
                if state == "serving":
                    self.ctrl.restore(i, t)
            self.retiring += [d for d in self.ctrl.drivers.values() if d.steps]
        self.ctrl = None

    def drive(self, edges, clear):
        self._retire()
        if "amb" in traci.vehicle.getIDList():
            traci.vehicle.remove("amb")
        self.n_routes += 1
        route_id = f"amb_route_{self.n_routes}"
        traci.route.add(route_id, [e.getID() for e in edges])
        traci.vehicle.add("amb", route_id, typeID="amb", depart="now", departLane="best", departSpeed="max")
        cps, links, cum, stop_m = route_model(self.net, edges)
        self.ctrl = PlannerFixed(cps, stop_m, RouteView(edges, cps), exit_model=self.exit_model, chain=self.chain,
                                 near_m=NEAR_M if self.chain else None) if clear and cps else NoPreempt()
        for d in getattr(self.ctrl, "drivers", {}).values():
            d.program = self.programs[d.tls]  # a light still held by the last clearing reports its override
        self.cum, self.driving, self.seen = cum, True, False

    def amb_fix(self):
        return trace_row(self.net, self.now) if "amb" in traci.vehicle.getIDList() else None

    def traffic_segments(self):
        lines = cached(self.net, "live_lines", lambda: {
            e.getID(): [[round(lat, 6), round(lon, 6)]
                        for lon, lat in (self.net.convertXY2LonLat(x, y) for x, y in e.getShape())]
            for e in self.net.getEdges() if e.allows("passenger")})
        out = []
        for e in self.net.getEdges():
            if e.getID() in lines:
                q = sum(traci.lane.getLastStepHaltingNumber(ln.getID()) for ln in e.getLanes())
                out.append({"id": e.getID(), "line": lines[e.getID()], "level": level(q), "queue": q})
        return out

    def close(self):
        if traci.isLoaded():
            traci.close()

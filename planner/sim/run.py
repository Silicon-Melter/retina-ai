"""One SUMO run of the Hua Chiew corridor with an ambulance.

    python -m sim.run --mode none|naive|planner_fixed|shortest|planner_noclear|planner --level mid --seed 3
        (planner_fixed_x and planner_x: the same with the exit model, planner.schedule.clear_time;
         planner_fixed_c and planner_c: the same with the chain model (planner.state.chain_state) and the near rule)
        [--no-amb] [--naive-x 150] [--incident none|route1|corridor|<edge id>,...] [--gui]

Demand comes from `python -m sim.demand`. After a 600 s warm-up the ambulance departs at 900 s along the camera route
(the corridor); the run ends 300 s after it arrives (or at 2400 s; always at 2400 s with --fixed-end). Metrics go to data/runs/<id>/metrics.json.
Modes on the other routes (wide net): `shortest` drives the shortest-distance route; `planner_noclear` and `planner`
choose at departure (lowest predicted arrival among 3 alternatives and the corridor, on live costs), `planner` then
clears the chosen route. The route is not changed during the trip. `--incident` slows a stretch to 1 m/s from 700 s.
The choosing modes also write, beside metrics.json, explored.json and routes.json (the app's wave and route docs,
planner/explored.py), trace.json (the ambulance each second), why.json (per candidate and CP, why the plan waits)
and signals.json (CP positions and green times) for `python -m sim.render`. E3 (`sim.e3`) moves the start
(`--start EDGE`: its usual route is then the fastest at free flow) and the departure (`--depart S`).
"""
import argparse
import json
import random
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import sumolib
import traci

from planner.choose import explain, inputs, pick_route
from planner.corridor import build, route_from_shape, route_shape
from planner.costs import Costs
from planner.explored import RADIUS, explored_doc, routes_doc
from planner.netcfg import load
from planner.routes import best_path, overlap, shortest_distance, via_names, wave
from planner.schedule import NEAR_M
from planner.state import RouteView
from sim.controllers import Naive, NoPreempt, PlannerFixed
from sim.incident import Incident, resolve
from sim.metrics import Monitor
from sim import real_signals
from sim.sensing import Sensing, covered_tls

ROOT = Path(__file__).resolve().parents[1]
AMB_DEPART, AFTER, CAP = 900, 300, 2400
CHOOSING = ("planner_noclear", "planner", "planner_x", "planner_c")  # modes that pick their route at departure;
                                                                    # _x = exit model, _c = chain model
COSTS_EVERY = 5  # s between live-cost updates (the moving average needs to be warm at departure)


def amb_position(cum):
    """Distance of the ambulance along the route (m), or None if it isn't in the net; inside a junction = stop line."""
    if "amb" not in traci.vehicle.getIDList():
        return None
    i = traci.vehicle.getRouteIndex("amb")
    if traci.vehicle.getLaneID("amb").startswith(":"):
        return cum[i + 1]
    return cum[i] + traci.vehicle.getLanePosition("amb")


def run_id(mode, level, seed, incident="none", no_amb=False, fixed_end=False, sensing=None, skip_cp=(),
           max_hold=None, start=None, depart=AMB_DEPART, goal=None):
    """Folder name under <data>/runs; the suffixes are added only for an incident, --no-amb, --fixed-end, a
    sensing = (coverage, queue_sd, speed_sd, latency) other than the truth (1, 0, 0, 0), --skip-cp, --max-hold
    and --start / --depart (E3), --goal (E7)."""
    rid = f"{mode}_{level}_{seed}" + ("_noamb" if no_amb else "")
    if incident != "none":
        rid += "_inc_" + (incident if incident in ("route1", "corridor") else "edges")
    if sensing is not None and tuple(sensing) != (1.0, 0.0, 0.0, 0.0):
        rid += "_sens{:g}-{:g}-{:g}-{:g}".format(*sensing)
    if skip_cp:
        rid += "_skip" + "-".join(map(str, skip_cp))
    if max_hold:
        rid += "_hold" + "-".join(f"{i}x{s:g}" for i, s in sorted(max_hold.items()))
    if start is not None or depart != AMB_DEPART:
        rid += f"_from{start}_t{depart:g}"
    if goal is not None:
        rid += f"_to{goal}"
    return rid + ("_fixed" if fixed_end else "")


def trace_row(net, t):
    """The ambulance now: lat/lon, speed, heading (degrees clockwise from north) and road, for the video."""
    lon, lat = net.convertXY2LonLat(*traci.vehicle.getPosition("amb"))
    return {"t": round(t), "lat": round(lat, 6), "lon": round(lon, 6),
            "speed_kmh": round(traci.vehicle.getSpeed("amb") * 3.6, 1),
            "heading": round(traci.vehicle.getAngle("amb")), "edge": traci.vehicle.getRoadID("amb")}


def signals_doc(net, cps, ctrl):
    """Per control point of the route: lat/lon of its first light's junction and when the planner served it (serve_t),
    when the approach was green (green_t) and when it handed back (restore_t); None if it never did."""
    out = []
    for i, cp in enumerate(cps):
        lon, lat = net.convertXY2LonLat(*net.getEdge(cp.lights[0].from_edge).getToNode().getCoord())
        ev = {e[2]: e[0] for e in getattr(ctrl, "log", []) if e[1] == i}
        out.append({"cp": i, "lat": round(lat, 6), "lon": round(lon, 6), "serve_t": ev.get("serve"),
                    "green_t": getattr(ctrl, "green_since", {}).get(i), "restore_t": ev.get("restore")})
    return out


def record_row(t, pos, ctrl, cps, box, vclass):
    """One second for --record: vehicles in box as [id, x, y, angle, halting], the ambulance's distance along the
    route, each CP's route signal (G/y/r) and, for the planner, its plan per CP [queue, green start, arrival]."""
    veh = []
    for v in traci.vehicle.getIDList():
        x, y = traci.vehicle.getPosition(v)
        if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            if v not in vclass:
                vclass[v] = traci.vehicle.getVehicleClass(v)
            veh.append([v, round(x, 1), round(y, 1), round(traci.vehicle.getAngle(v)),
                        int(traci.vehicle.getSpeed(v) < 2)])
    sig = []
    for cp in cps:
        s = traci.trafficlight.getRedYellowGreenState(cp.lights[0].tls)
        a = {s[i] for i in cp.lights[0].route}
        sig.append("G" if a & {"G", "g"} else "y" if "y" in a else "r")
    plan = {i: [round(ctrl.inputs[i].queue_veh, 1), round(p.green_s, 1), round(p.arrive_s, 1)]
            for i, p in getattr(ctrl, "plan", {}).items()}
    return {"t": t, "amb": None if pos is None else round(pos, 1), "veh": veh, "sig": sig, "plan": plan}


def route_model(net, edges):
    """CPs, links, cumulative edge lengths and the CPs' stop lines (m along the route) of an edge list."""
    cps, links = build(net, edges)
    ids = [e.getID() for e in edges]
    cum = [0.0]
    for e in edges:
        cum.append(cum[-1] + e.getLength())
    return cps, links, cum, [[cum[ids.index(light.from_edge) + 1] for light in cp.lights] for cp in cps]


def route_info(edges, corridor):
    return {"edges": [e.getID() for e in edges], "length_m": round(sum(e.getLength() for e in edges)),
            "via": via_names(edges), "overlap_corridor": round(overlap(edges, corridor), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew.yaml")
    ap.add_argument("--mode", default="none",
                    choices=["none", "naive", "planner_fixed", "planner_fixed_x", "planner_fixed_c", "shortest",
                             *CHOOSING])
    ap.add_argument("--level", default="mid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amb", action="store_true")
    ap.add_argument("--naive-x", type=float, default=150)
    ap.add_argument("--incident", default="none", help="none, route1, corridor or comma-separated edge ids")
    ap.add_argument("--fixed-end", action="store_true",
                    help=f"run to {CAP} s even after the ambulance arrives, so other traffic's delay compares across modes")
    ap.add_argument("--coverage", type=float, default=1.0, help="fraction of the lights the planner sees (cameras)")
    ap.add_argument("--queue-sd", type=float, default=0.0, help="sd of the queue count noise, vehicles per sqrt(lane)")
    ap.add_argument("--speed-sd", type=float, default=0.0, help="sd of the log-normal noise on the edge delay")
    ap.add_argument("--latency", type=float, default=0.0, help="age of the planner's observations (s)")
    ap.add_argument("--skip-cp", default="", help="comma-separated CP indices the planner never serves (ablation)")
    ap.add_argument("--max-hold", default="", help="CP:S[,CP:S]: that CP may hold its green for at most S s in "
                                                   "total over the pass (other-traffic trade-off)")
    ap.add_argument("--start", help="ambulance start edge (E3); its usual route is the fastest at free flow "
                                    "(default: the camera corridor)")
    ap.add_argument("--depart", type=float, default=AMB_DEPART, help="ambulance departure (s)")
    ap.add_argument("--goal", help="destination edge (E7, needs --start); default: the config's hospital")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--record", action="store_true", help="also write record.json for sim.compare_video: from 120 s "
                    "before departure to 30 s after arrival, every vehicle near the route, the CPs' route signals "
                    "and the planner's plan (read only, the run is unchanged)")
    args = ap.parse_args()
    if args.goal and not args.start:
        ap.error("--goal needs --start")
    if args.no_amb and args.mode in ("shortest", *CHOOSING):
        ap.error(f"--mode {args.mode} needs the ambulance")

    cfg, net_path, poi_path, data = load(args.config)
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    corridor = edges = route_from_shape(net, route_shape(poi_path))
    if args.start:
        goal = net.getEdge(args.goal) if args.goal else corridor[-1]
        corridor = edges = best_path(net, Costs.static(net), net.getEdge(args.start), goal)
    depart = args.depart
    cps, links, cum, stop_m = route_model(net, edges)
    route1 = best_path(net, Costs.static(net), corridor[0], corridor[-1]) if args.incident == "route1" else None
    incident = Incident(net, resolve(net, args.incident, corridor, route1, links))
    if incident.info:
        print("incident:", " ".join(f"{e.getID()} ({e.getName()}, {e.getLength():.0f} m)" for e in incident.edges))
    if args.mode == "shortest":
        edges = shortest_distance(net, corridor[0], corridor[-1])
        cps, links, cum, stop_m = route_model(net, edges)

    rng = random.Random(args.seed * 7919 + 1)
    sens = Sensing(net, covered_tls(net, args.coverage, rng), args.queue_sd, args.speed_sd, args.latency, rng)
    sensing = (args.coverage, args.queue_sd, args.speed_sd, args.latency)
    skip_cp = tuple(int(x) for x in args.skip_cp.split(",") if x)
    max_hold = {int(i): float(s) for i, s in (x.split(":") for x in args.max_hold.split(",") if x)}
    rid = run_id(args.mode, args.level, args.seed, args.incident, args.no_amb, args.fixed_end, sensing, skip_cp,
                 max_hold, args.start, depart, args.goal)
    out = data / "runs" / rid
    out.mkdir(parents=True, exist_ok=True)
    extra = []
    if cfg.get("signals"):  # measured programs (E4) for some lights, drawn per seed
        real_signals.write(net, cfg["signals"], args.seed, out / "real_signals.add.xml", CAP)
        extra = ["-a", str(out / "real_signals.add.xml")]
    traci.start([sumolib.checkBinary("sumo-gui" if args.gui else "sumo"), "-n", str(net_path), *extra,
                 "-r", str(data / f"demand/{args.level}.rou.xml"), "--seed", str(args.seed),
                 "--time-to-teleport", "120", "--no-step-log", "true", "--no-warnings", "true",
                 "--tripinfo-output", str(out / "tripinfo.xml"), "--tripinfo-output.write-unfinished", "true",
                 *cfg.get("sumo_args", [])])  # e.g. sublanes for the calibrated demand (sim.calibrate)
    traci.vehicletype.copy("DEFAULT_VEHTYPE", "amb")
    traci.vehicletype.setVehicleClass("amb", "emergency")
    traci.vehicletype.setColor("amb", (255, 0, 0, 255))
    choosing = args.mode in CHOOSING
    exit_model = args.mode.endswith("_x")  # the planner also reads the free space beyond each light
    chain = args.mode.endswith("_c")  # ... or each link's room and start lag (chain model)

    def start_amb(edges):
        if edges is corridor and not args.start:
            route = "main"
        else:
            route = "amb_route"
            traci.route.add(route, [e.getID() for e in edges])
        traci.vehicle.add("amb", route, typeID="amb", depart=depart, departLane="best", departSpeed="max")

    def arm(cps, links, stop_m, edges):
        if args.mode in ("none", "shortest", "planner_noclear") or (choosing and not cps):
            ctrl = NoPreempt()
        elif args.mode == "naive":
            ctrl = Naive(cps, stop_m, args.naive_x)
        else:
            ctrl = PlannerFixed(cps, stop_m, RouteView(edges, cps), observe=None if sens.is_truth() else sens.observe_cp,
                                skip=skip_cp, max_hold=max_hold, exit_model=exit_model, chain=chain,
                                near_m=NEAR_M if chain else None)
        return ctrl, Monitor(net, cps, links, depart)

    if not args.no_amb and not choosing:
        start_amb(edges)
    ctrl, mon = (None, None) if choosing else arm(cps, links, stop_m, edges)
    live, chosen, early_teleports = None, None, 0
    docs, trace, why = {}, [], []  # choosing modes: explored.json / routes.json, the ambulance's path, why.json rows
    rec, vclass = [], {}  # --record rows; vehicle id -> class
    xs, ys = zip(*(p for e in edges for p in e.getShape()))  # the usual route (choosing modes: not the chosen one)
    box = (min(xs) - 250, min(ys) - 250, max(xs) + 250, max(ys) + 250)
    end = CAP
    while traci.simulation.getTime() < end:
        traci.simulationStep()
        t = traci.simulation.getTime()
        incident.step(t)
        if choosing and t < depart and (t % COSTS_EVERY == 0 or t == depart - 1):
            live = Costs.from_traci(net, live) if sens.is_truth() else sens.costs(t)
        if choosing and t == depart - 1:  # last step before departure: choose the route
            cands, pred, best = pick_route(net, live, corridor[0], corridor[-1], corridor, t, exit_model=exit_model,
                                           chain=chain)
            edges = cands[best].edges
            w = wave(net, live, corridor[-1], t_max=RADIUS * cands[best].eta_s)  # same live costs as the choice
            docs["explored.json"] = explored_doc(net, w, cands[best].eta_s, plan_id=rid)
            docs["routes.json"] = routes_doc(net, [replace(r, eta_s=p) for r, p in zip(cands, pred)], best,
                                             incident.info)
            for r in cands:  # why each candidate waits where it does (same state, same model as the choice)
                v, c, ins = inputs(net, r, live.tt, exit_model=exit_model, chain=chain)
                why.append(explain(net, v, c, ins, t, chain))
            cps, links, cum, stop_m = route_model(net, edges)
            start_amb(edges)
            ctrl, mon = arm(cps, links, stop_m, edges)
            mon.teleports = early_teleports
            chosen = {"route": {**route_info(edges, corridor), "predicted_eta_s": round(pred[best], 1)},
                      "candidates": [{**route_info(r.edges, corridor), "live_eta_s": round(r.eta_s, 1),
                                      "predicted_eta_s": round(p, 1), "chosen": i == best}
                                     for i, (r, p) in enumerate(zip(cands, pred))]}
            print("chosen:", " > ".join(chosen["route"]["via"]), chosen["route"]["predicted_eta_s"], "s")
        if mon is None:
            early_teleports += traci.simulation.getStartingTeleportNumber()
            continue
        mon.step(t)
        pos = amb_position(cum)
        if choosing and pos is not None:
            trace.append(trace_row(net, t))
        if pos is None and not args.no_amb and t >= depart and mon.amb_arrive is None:
            pos = 0.0  # due but not inserted yet: it waits at the route's start
        ctrl.step(t, pos)
        if args.record and depart - 120 <= t <= (mon.amb_arrive or CAP) + 30:
            rec.append(record_row(t, pos, ctrl, cps, box, vclass))
        if mon.amb_arrive is not None and not args.fixed_end:
            end = min(end, mon.amb_arrive + AFTER)
    traci.close()

    trips = ElementTree.parse(out / "tripinfo.xml").getroot().findall("tripinfo")
    res = mon.result()
    res.update(run=rid, vehicles=len(trips), time_loss_s=round(sum(float(x.get("timeLoss")) for x in trips)),
               teleport_pct=round(100 * res["teleports"] / max(len(trips), 1), 2))
    if args.mode == "shortest":
        chosen = {"route": route_info(edges, corridor)}
    res.update(chosen or {})
    if incident.info:
        res["incident"] = incident.info
    if not sens.is_truth():
        res["sensing"] = {"coverage": args.coverage, "queue_sd": args.queue_sd, "speed_sd": args.speed_sd,
                          "latency_s": args.latency,
                          "covered_tls": "all" if sens.covered is None else len(sens.covered)}
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "queues.json").write_text(json.dumps(mon.queues()))
    (out / "control_log.json").write_text(json.dumps(getattr(ctrl, "log", [])))
    if choosing:
        for name, doc in docs.items():
            (out / name).write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        (out / "why.json").write_text(json.dumps(why, ensure_ascii=False), encoding="utf-8")
        (out / "trace.json").write_text(json.dumps(trace, separators=(",", ":")))
        (out / "signals.json").write_text(json.dumps(signals_doc(net, cps, ctrl)))
    if args.record:
        (out / "record.json").write_text(json.dumps(
            {"route": [e.getID() for e in edges], "cp_m": [s[0] for s in stop_m], "depart": depart,
             "log": getattr(ctrl, "log", []), "vclass": vclass, "steps": rec}, separators=(",", ":")))
    print(json.dumps(res))


if __name__ == "__main__":
    main()

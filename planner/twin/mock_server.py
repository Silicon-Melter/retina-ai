"""Stand-in for twin/server.py, for testing the viewer: serves twin/web, /scene from the 1654 wide net,
/buildings.geojson and a /ws with 1 Hz synthetic vehicles.

    python -m twin.mock_server [--port 8094] [--config config/1654_wide.yaml] [--vehicles N] [--plan]

--plan adds GET /plan (and plan_id 1 in every frame): a MADE-UP plan between two far-apart edges of the net, with three
routes that follow real roads (the shortest path, marked `usual`, and two detours through other edges), the keys of
planner/twin_feed.plan_doc and the per-junction `why` rows, so the viewer's plan layers can be tested. TEST DATA FOR THE
VIEWER ONLY: no planner ran; every number in it is invented.
"""
import argparse
import asyncio
import datetime
import math
import random
from pathlib import Path

import sumolib
import uvicorn
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from twin.paths import ROOT, data_root

WEB = ROOT / "twin/web"
TYPES = ["car", "car", "car", "motorcycle", "motorcycle", "bus", "truck"]  # plus exactly one ambulance


def _bridge(edge):
    try:
        return edge.getParam("bridge", "no") not in ("no", "") or int(edge.getParam("layer", "0")) > 0
    except Exception:
        return False


def _lonlat(net, shape):
    return [[round(x, 6), round(y, 6)] for x, y in (net.convertXY2LonLat(*p) for p in shape)]


def build_scene(net, cfg):
    cam_lat, cam_lon = cfg["camera_latlon"]
    cx, cy = net.convertLonLat2XY(cam_lon, cam_lat)
    feats, near = [], []
    for e in net.getEdges():
        br = _bridge(e)
        for ln in e.getLanes():
            feats.append({"type": "Feature", "properties": {"edge": e.getID(), "lane": ln.getID(),
                                                            "width": ln.getWidth(), "bridge": br},
                          "geometry": {"type": "LineString", "coordinates": _lonlat(net, ln.getShape())}})
            if not br:
                d = min(math.hypot(x - cx, y - cy) for x, y in ln.getShape())
                near.append((d, ln.getID()))
    tls = [{"id": t.getID(), "links": _lonlat(net, [c[0].getShape()[-1] for c in t.getConnections()])}
           for t in net.getTrafficLights()]
    junctions = [_lonlat(net, n.getShape()) for n in net.getNodes() if n.getType() != "internal" and len(n.getShape()) >= 3]
    return {"label": "SIMULATION (SUMO)", "center": [cam_lon, cam_lat], "junctions": junctions,
            "roads": {"type": "FeatureCollection", "features": feats}, "tls": tls,
            "camera": {"cam": str(cfg["camera"]), "lon": cam_lon, "lat": cam_lat,
                       "lanes": [i for _, i in sorted(near)[:6]]}}


class Fleet:
    """Vehicles driving back and forth along a few long ground lanes, plus one heading due east at the camera."""

    def __init__(self, net, cfg, scene, n=40, seed=1, still=0.0):
        rnd = random.Random(seed)
        lanes = [ln for e in net.getEdges() if not _bridge(e) for ln in e.getLanes() if ln.getLength() > 60]
        near = set(scene["camera"]["lanes"])
        lanes = [ln for ln in lanes if ln.getID() in near] * 3 + rnd.sample(lanes, min(8 if n <= 40 else n, len(lanes)))
        self.net, self.cam = net, scene["camera"]
        self.veh = [{"id": f"v{i}", "type": TYPES[i % len(TYPES)], "lane": (ln := rnd.choice(lanes)),
                     "s": rnd.uniform(0, ln.getLength()), "v": rnd.uniform(4, 12)} for i in range(n)]
        self.veh[0]["type"] = "ambulance"
        for v in self.veh[1:]:                      # a share of the fleet stands still (speed 0), to check tail lights
            if rnd.random() < still:
                v["v"] = 0.0
        self.t = 0

    @staticmethod
    def along(shape, s):
        for (x0, y0), (x1, y1) in zip(shape, shape[1:]):
            d = math.hypot(x1 - x0, y1 - y0)
            if s <= d or (x1, y1) == shape[-1]:
                f = min(s / d, 1) if d else 0
                return x0 + f * (x1 - x0), y0 + f * (y1 - y0), math.degrees(math.atan2(x1 - x0, y1 - y0)) % 360
            s -= d

    def step(self):
        self.t += 1
        out = []
        for v in self.veh:
            v["s"] = (v["s"] + v["v"]) % v["lane"].getLength()
            x, y, a = self.along(v["lane"].getShape(), v["s"])
            lon, lat = self.net.convertXY2LonLat(x, y)
            out.append([v["id"], v["type"], round(lon, 6), round(lat, 6), round(a, 1), round(v["v"], 1)])
        # angle check: SUMO angle 90 = due east, so this car must drift along +lon
        lon = self.cam["lon"] + 0.00009 * (self.t % 40) - 0.0018
        out.append(["east", "car", round(lon, 6), round(self.cam["lat"] - 0.0002, 6), 90.0, 10.0])
        # SUMO angle 45 = north-east: its long axis must run NE
        k = self.t % 40 * 10
        out.append(["ne", "bus", round(self.cam["lon"] + k / 108000 + 0.0003, 6),
                    round(self.cam["lat"] - 0.0012 + k / 110574, 6), 45.0, 10.0])
        return out


def _lane(e):
    """The lane to draw a route along: the first one cars may use."""
    return next((ln for ln in e.getLanes() if ln.allows("passenger")), None) or e.getLanes()[0]


def _road_edges(net):
    return [e for e in net.getEdges() if not _bridge(e) and any(ln.allows("passenger") for ln in e.getLanes())]


def _path(net, a, b, via=None):
    """Edge list a -> (via ->) b by travel time, or (None, None)."""
    legs, cost, here = [], 0.0, a
    for nxt in ([via] if via else []) + [b]:
        p, c = net.getShortestPath(here, nxt, vClass="passenger")
        if not p:
            return None, None
        legs += p if not legs else p[1:]
        cost += c
        here = nxt
    return legs, cost


def _line(net, edges):
    pts = [pt for e in edges for pt in _lane(e).getShape()]
    return _lonlat(net, pts)


def _eta(edges):
    return sum(e.getLength() / max(e.getSpeed(), 1.0) for e in edges)


def _length(edges):
    return sum(e.getLength() for e in edges)


def _overlap(a, b):
    sa, sb = {e.getID() for e in a}, {e.getID() for e in b}
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def _junctions(net, edges, k, taken):
    """k junctions along the edge list in driving order, evenly spread: traffic lights first, then any 3+-way node;
    ones another route already uses (the set `taken`) are skipped when enough others are left."""
    nodes, seen = [], set()
    for e in edges[:-1]:
        n = e.getToNode()
        if n.getID() not in seen:
            seen.add(n.getID())
            nodes.append(n)
    nodes = [n for n in nodes if n.getType() == "traffic_light"] or [n for n in nodes if len(n.getIncoming()) + len(n.getOutgoing()) >= 3]
    free = [n for n in nodes if n.getID() not in taken]
    nodes = free if len(free) >= k else nodes
    if len(nodes) > k:
        nodes = [nodes[round(i * (len(nodes) - 1) / (k - 1))] for i in range(k)] if k > 1 else nodes[:1]
    taken.update(n.getID() for n in nodes)
    return [[round(v, 6) for v in net.convertXY2LonLat(*n.getCoord())][::-1] for n in nodes]  # [lat, lon]


def _row(cp, latlon, **kw):
    r = {"cp": cp, "lat": latlon[0], "lon": latlon[1], "lanes": 1, "queue_veh": 3.0, "exit_free_veh": 12.0, "exit_rate_vps": 0.5,
         "clear_s": 6.0, "reach_s": 40.0 + 30 * cp, "green_in_s": 0.0, "delay_s": 0.0, "capped": False, "reason": "ok"}
    r.update(kw)
    return r


def mock_plan(net, seed=3):
    """The made-up plan (see the module docstring). Route 0 (detour, chosen): 3 ok rows. Route 1 (shortest, usual): an
    "exit full" row with 45 s delay, then an ok one. Route 2 (detour): one "too close to flush" row."""
    rnd = random.Random(seed)
    edges = _road_edges(net)
    best = None
    for _ in range(60):  # the far-apart pair: the longest of a few random shortest paths
        a, b = rnd.sample(edges, 2)
        p, c = _path(net, a, b)
        if p and (best is None or _length(p) > _length(best[0])):
            best = (p, c, a, b)
    main, cost, a, b = best
    cands = []
    for v in rnd.sample(edges, min(250, len(edges))):
        p, c = _path(net, a, b, via=v)
        if p and _overlap(p, main) < 0.8:
            cands.append((c, p))
    cands.sort(key=lambda x: x[0])
    detours = []
    for c, p in cands:
        if all(_overlap(p, d[1]) < 0.7 for d in detours):
            detours.append((c, p))
        if len(detours) == 2:
            break
    assert len(detours) == 2, "no two detours in this net"
    (c0, p0), (c2, p2) = detours
    names = lambda p: [n for n in dict.fromkeys(e.getName() for e in p) if n][:2]

    def route(p, c, chosen, eta, **kw):
        return {"path": _line(net, p), "eta_s": eta, "distance_m": round(_length(p)), "via": names(p), "chosen": chosen, **kw}

    taken = set()
    j1 = _junctions(net, main, 2, taken)
    r0 = route(p0, c0, True, round(_eta(p0) + 20), usual=False, live_eta_s=round(_eta(p0) + 75), why=[
        _row(i, ll, queue_veh=6.0 + 4 * i, clear_s=9.0 + 3 * i, reach_s=30.0 + 40 * i) for i, ll in enumerate(_junctions(net, p0, 3, taken))])
    r1 = route(main, cost, False, round(_eta(main) + 95), usual=True, live_eta_s=round(_eta(main) + 95), why=[
        _row(0, j1[0], lanes=1, queue_veh=31.0, exit_free_veh=4.0, exit_rate_vps=0.12, clear_s=92.0, reach_s=22.0, delay_s=45.0, capped=True, reason="exit full"),
        *([_row(1, j1[1], queue_veh=5.0, reach_s=95.0)] if len(j1) > 1 else [])])
    j2 = _junctions(net, p2, 1, taken)
    r2 = route(p2, c2, False, round(_eta(p2) + 40), usual=False, live_eta_s=round(_eta(p2) + 70), why=[
        _row(0, j2[0], lanes=2, queue_veh=14.0, exit_free_veh=None, exit_rate_vps=None, clear_s=35.0, reach_s=8.0, delay_s=28.0, reason="too close to flush")])
    routes = [r0, r1, r2]
    # explored wave: the routes' edges plus their neighbours, timed by the distance still to go to the end of each route
    waves = {}
    for p in (p0, main, p2):
        togo = 0.0
        for e in reversed(p):
            togo += e.getLength() / max(e.getSpeed(), 1.0)
            waves[e.getID()] = min(waves.get(e.getID(), 1e9), togo)
            for o in e.getToNode().getOutgoing():
                waves.setdefault(o.getID(), togo + 20.0)
    ex = [{"line": [ll[::-1] for ll in _line(net, [net.getEdge(i)])], "t_s": round(t, 1)} for i, t in waves.items()]
    mid = main[len(main) // 2]
    return {"id": 1, "leg": "to_hospital", "eta_s": r0["eta_s"], "baseline_eta_s": r1["live_eta_s"], "clear": True,
            "explored": {"edges": ex, "t_max_s": max(e["t_s"] for e in ex)}, "routes": routes,
            "actions": [{"type": "early_green", "tls": "mock-1"}, {"type": "early_green", "tls": "mock-2"}],
            "incident": [_line(net, [mid])]}


def make_app(cfg_path, net_path=None, vehicles=None, plan=False):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    net = sumolib.net.readNet(str(net_path or data_root() / cfg["net"]), withPrograms=True)
    scene = build_scene(net, cfg)
    fleet = Fleet(net, cfg, scene) if vehicles is None else Fleet(net, cfg, scene, n=vehicles, still=1 / 3)
    bpath = data_root() / cfg["data"] / "buildings.geojson"
    plan_doc = mock_plan(net) if plan else None
    app = FastAPI()

    @app.get("/scene")
    def get_scene():
        return scene

    @app.get("/buildings.geojson")
    def get_buildings():
        return FileResponse(bpath, media_type="application/geo+json")

    if plan_doc:
        @app.get("/plan")
        def get_plan():
            return plan_doc

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        links = {t["id"]: len(t["links"]) for t in scene["tls"]}
        try:
            while True:
                vehicles = fleet.step()
                ph = (fleet.t // 8) % 3  # g, y, r
                lanes = [{"lane": ln, "count": 3 + (fleet.t + i) % 5, "queue": (fleet.t + i) % 4, "moto": i % 3}
                         for i, ln in enumerate(scene["camera"]["lanes"])]
                frame = {
                    "t": fleet.t, "wall": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                    "vehicles": vehicles,
                    "tls": [[i, ("G" if ph == 0 else "y" if ph == 1 else "r") * n] for i, n in links.items()],
                    "camera": {"view_ok": True, "lanes": lanes, "age_s": 1.0}}
                if plan_doc:
                    frame["plan_id"] = plan_doc["id"]
                await sock.send_json(frame)
                await asyncio.sleep(1)
        except (WebSocketDisconnect, RuntimeError):
            return

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--config", default=str(ROOT / "config/1654_wide.yaml"))
    ap.add_argument("--vehicles", type=int, help="N synthetic vehicles over many lanes, one ambulance, a third standing still")
    ap.add_argument("--plan", action="store_true", help="serve a made-up /plan (viewer test data) and plan_id in the frames")
    a = ap.parse_args()
    uvicorn.run(make_app(a.config, vehicles=a.vehicles, plan=a.plan), host="127.0.0.1", port=a.port, log_level="warning")

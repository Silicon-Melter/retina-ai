"""Twin server: SUMO on the 1654 net with background traffic, kept aligned with anonymous camera observations, streamed
to a browser viewer.

    python -m twin.server --config config/1654_wide.yaml --level mid --seed 0 [--port 8093] [--host 127.0.0.1]

Binds 127.0.0.1 unless --host is given (a field camera: the PC's tailnet address, so the edge device can post and a
laptop can watch; never a public address). One SUMO second per wall second (planner.live.LiveSim: 600 s warm-up, restart at 3300 s).
  POST /observations  camera observation (anonymous: classes and positions only); only the latest per camera is kept,
                      in memory.
  GET  /scene         roads, traffic lights and the camera, as lon/lat.
  WS   /ws            one frame per sim second: vehicles, light states, camera status.
  GET  /buildings.geojson  <data dir>/buildings.geojson if present; twin/web (if present) is served at /.

Alignment (once per applied observation, before the sim step), for the last ZONE_M of the camera lanes: each observed
object with a lane takes the nearest SUMO vehicle in the zone (greedy, <= MATCH_M, same lane first) and
traci.vehicle.moveToXY puts the vehicle on it (traci.vehicle.setType gives it the observed class if it differs); an
unmatched object adds a vehicle ("obs<n>", SUMO's own id) of its class with a random onward route; a SUMO vehicle in the zone unmatched by MISS_N observations in a row is removed.

A site camera (a config without `camera_lanes`, written by twin.site) has no lane file: the zone is the ground footprint
of its calibration (calib/<camera>.yaml), each object takes the nearest ground-level lane in it (<= MATCH_M) and is
put on that lane's centre line. Before the camera is calibrated the scene runs without alignment.
`observed_only: true` in the config: no background traffic, and a vehicle that leaves the footprint is removed, so the
twin holds only what the camera sees. `rail: <file>` (twin.site) adds the railway tracks to the scene. --obs-log DIR
appends every observation as received to DIR/<date>.jsonl (anonymous: classes and positions). --hz N (observed-only
twins): N alignments and frames a second instead of one (SUMO steps of 1/N s), for an edge that sends faster than once
a second; a vehicle is then dropped after a second without a match.
"""
import argparse
import asyncio
import json
import logging
import random
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import sumolib
import traci
import traci.constants as tc
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from sumolib.geomhelper import (distancePointToPolygon, isWithin, polygonOffsetAndDistanceToPoint,
                                positionAtShapeOffset)

from cams import geo
from planner.live import LiveSim
from planner.netcfg import load

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"  # the default: the viewer and observations come from this PC only (--host for a field camera)
ZONE_M = 100.0      # the camera sees about the last 100 m of its lanes (perception lanes/1654.yaml polygons)
MATCH_M = 8.0       # an observed object takes a SUMO vehicle at most this far away
MISS_N = 3          # observations in a row a zone vehicle may go unmatched before it is removed
ROUTE_EDGES = 8     # length of the random onward route of an added vehicle
KINDS = ("car", "motorcycle", "bus", "truck")
log = logging.getLogger("twin")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Obj(Strict):
    cls: Literal["car", "motorcycle", "bus", "truck"]
    lat: float
    lon: float
    lane: str | None


class LaneCount(Strict):
    lane: str
    count: int
    queue: int
    moto: int


class Observation(Strict):
    cam: str
    ts: str
    view_ok: bool
    objects: list[Obj]
    lanes: list[LaneCount]


def kind(vtype):
    """A vType id reduced to car|motorcycle|bus|truck, or ambulance (planner.live's "amb")."""
    return "ambulance" if vtype == "amb" else next((k for k in KINDS if vtype.startswith(k)), "car")


def types_only(demand):
    """The demand file's vehicle types without its vehicles, written next to it (an observed-only twin)."""
    out = demand.with_name("types.rou.xml")
    out.write_text("<routes>\n" + "".join(ln for ln in demand.read_text().splitlines(True) if "<vType" in ln)
                   + "</routes>\n")
    return out


def build_frame(net, snap, camera=None):
    """One output frame: vehicles from a junction context subscription `snap` ({id: {tc.VAR_*: value}}), traffic-light
    states from the live TraCI connection, and `camera` (the status dict) when not None. Reusable by other servers."""
    rows = []
    for vid, s in snap.items():
        lon, lat = net.convertXY2LonLat(*s[tc.VAR_POSITION])
        rows.append([vid, kind(s[tc.VAR_TYPE]), round(lon, 6), round(lat, 6),
                     round(s[tc.VAR_ANGLE], 1), round(s[tc.VAR_SPEED], 2)])
    frame = {"t": traci.simulation.getTime(), "wall": datetime.now().astimezone().isoformat(timespec="seconds"),
             "vehicles": rows,
             "tls": [[t, traci.trafficlight.getRedYellowGreenState(t)] for t in traci.trafficlight.getIDList()]}
    if camera is not None:
        frame["camera"] = camera
    return frame


def build_scene(net, camera=None):
    """Roads, traffic lights, junction outlines (rings of lon/lat) and (when `camera` = {cam, lon, lat, lanes} is given) the camera, as lon/lat. Without a
    camera the map centre is the net's bounding-box centre. Reusable by other servers."""
    ll = lambda pts: [[round(v, 6) for v in net.convertXY2LonLat(x, y)] for x, y in pts]  # noqa: E731
    feats = []
    for e in net.getEdges():
        bridge = e.getParam("bridge", "no") != "no" or int(e.getParam("layer", "0")) > 0
        for ln in e.getLanes():
            feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": ll(ln.getShape())},
                          "properties": {"edge": e.getID(), "lane": ln.getID(), "width": ln.getWidth(),
                                         "bridge": bridge}})
    tls = []
    for t in net.getTrafficLights():
        links = t.getLinks()  # link index -> [(in lane, out lane, index)]
        pts, last = [], None
        for i in range(max(links) + 1):
            if i in links:
                last = ll([links[i][0][0].getShape()[-1]])[0]
            pts.append(last)
        tls.append({"id": t.getID(), "links": pts})
    if camera is not None:
        center = [camera["lon"], camera["lat"]]
    else:
        (x0, y0), (x1, y1) = net.getBoundary()[:2], net.getBoundary()[2:]
        center = [round(v, 6) for v in net.convertXY2LonLat((x0 + x1) / 2, (y0 + y1) / 2)]
    junctions = [ll(n.getShape()) for n in net.getNodes() if n.getType() != "internal" and len(n.getShape()) >= 3]
    out = {"label": "SIMULATION (SUMO)", "center": center,
           "roads": {"type": "FeatureCollection", "features": feats}, "tls": tls, "junctions": junctions}
    if camera is not None:
        out["camera"] = camera
    return out


class TwinSim(LiveSim):
    """LiveSim that subscribes to every vehicle's state after each (re)start, then steps once so results exist."""
    junction = None

    def start(self):
        super().start()
        traci.junction.subscribeContext(self.junction, tc.CMD_GET_VEHICLE_VARIABLE, 1e6,
                                        [tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_SPEED, tc.VAR_TYPE,
                                         tc.VAR_LANE_ID, tc.VAR_LANEPOSITION])
        traci.simulationStep()


class Twin:
    """The SUMO world, the latest observation per camera and the alignment. All TraCI calls happen in tick()."""

    def __init__(self, cfg_path, level="mid", seed=0, warmup_s=600, obs_log=None, hz=1.0):
        cfg, net_path, _, data = load(cfg_path)
        self.cfg, self.data = cfg, data
        self.net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
        self.cam = str(cfg["camera"])
        self.cam_lanes = dict(cfg.get("camera_lanes") or {})  # camera lane id -> SUMO lane id
        self.area, self.area_ll = None, None  # a site camera's footprint as net x, y and as lon/lat
        if not self.cam_lanes:
            self.site_zone(cfg["camera"])
        self.zone_lanes = {s: k for k, s in self.cam_lanes.items()}
        self.observed_only = bool(cfg.get("observed_only"))  # only what the camera sees: no background traffic
        demand = data / "demand" / f"{level}.rou.xml"
        if hz != 1 and not self.observed_only:  # background traffic and the planner's costs run on 1 s steps
            raise ValueError("--hz needs observed_only: true in the config")
        self.hz, self.miss_n = hz, max(MISS_N, round(hz))  # unmatched for 3 observations, or a second when faster
        self.sim = TwinSim(self.net, net_path, types_only(demand) if self.observed_only else demand, seed=seed,
                           warmup_s=0 if self.observed_only else warmup_s,
                           sumo_args=["--step-length", f"{1 / hz:g}"] if hz != 1 else ())
        self.obs_log = obs_log
        if obs_log:
            obs_log.mkdir(parents=True, exist_ok=True)
        self.sim.junction = next(j.getID() for j in self.net.getNodes() if j.getType() != "internal")
        self.rng = random.Random(seed)
        self.obs, self.seq, self.applied = {}, 0, 0  # latest Observation and arrival time per cam; counters
        self.lock = threading.Lock()
        self.miss, self.n_added, self.snap, self.frame = {}, 0, {}, None
        self.step_ms = deque(maxlen=60)  # wall ms of the last 60 ticks
        self.n_ticks = 0

    # --- SUMO ---
    def start(self):
        self.sim.start()
        self._read()
        self.frame = self._frame()

    def close(self):
        self.sim.close()

    def _read(self):
        self.snap = traci.junction.getContextSubscriptionResults(self.sim.junction) or {}

    def tick(self):
        """Align to a new observation, advance one sim second, return the frame (a dict)."""
        t0 = time.perf_counter()
        with self.lock:
            cur = self.obs.get(self.cam)
            new = cur is not None and cur[2] > self.applied and cur[0].view_ok
            if cur is not None and cur[2] > self.applied:
                self.applied = cur[2]
        if self.observed_only and self.area:
            self.clear_outside()
        if new:
            self.align(cur[0])
        if self.observed_only:
            traci.simulationStep()  # no demand to restart for and no travel-time costs to keep (LiveSim.step)
        else:
            self.sim.step()
        self._read()
        self.frame = self._frame()
        self.step_ms.append((time.perf_counter() - t0) * 1000)
        self.n_ticks += 1
        return self.frame

    # --- alignment ---
    def site_zone(self, cam):
        """A site camera: the calibration's footprint becomes the zone, and its ground-level lanes stand in for the
        camera lanes (keyed by their own SUMO id). Nothing is set while calib/<cam>.yaml has no fit yet."""
        try:
            calib = geo.load(cam)
            ring = geo.footprint(geo.homography(calib), calib["origin"], calib["frame"], calib.get("far_m", geo.FAR_M),
                                 calib.get("k1"))
        except Exception as e:  # no file yet, or too few points for a fit
            log.warning("camera %s is not calibrated yet (%s): no alignment", cam, e)
            return
        self.area_ll = [[round(lon, 6), round(lat, 6)] for lat, lon in ring]
        self.area = [self.net.convertLonLat2XY(lon, lat) for lon, lat in self.area_ll]
        for e in self.net.getEdges():
            if e.getParam("bridge", "no") != "no" or int(e.getParam("layer", "0")) > 0 or not e.allows("passenger"):
                continue
            for ln in e.getLanes():
                n = max(2, int(ln.getLength() // 5))
                if any(isWithin(positionAtShapeOffset(ln.getShape(), ln.getLength() * i / n), self.area)
                       for i in range(n + 1)):
                    self.cam_lanes[ln.getID()] = ln.getID()

    def clear_outside(self):
        """Observed-only twin: a vehicle that has left the camera's footprint (by more than MATCH_M) is removed."""
        for vid, s in self.snap.items():
            pos = s[tc.VAR_POSITION]
            if not isWithin(pos, self.area) and distancePointToPolygon(pos, self.area) > MATCH_M:
                traci.vehicle.remove(vid)

    def nearest(self, x, y):
        """(SUMO lane id, x, y on its centre line) of the zone lane nearest a point, or None beyond MATCH_M."""
        best = min(((*polygonOffsetAndDistanceToPoint((x, y), self.net.getLane(s).getShape()), s)
                    for s in self.zone_lanes), key=lambda t: t[1], default=None)
        if best is None or best[1] > MATCH_M:
            return None
        return best[2], *positionAtShapeOffset(self.net.getLane(best[2]).getShape(), best[0])

    def zone(self):
        """{vehicle id: (camera lane id, x, y)} for the vehicles in the last ZONE_M of the camera lanes (a site
        camera: inside the footprint or within MATCH_M of its edge, where a snapped object can land, on any lane, so a
        vehicle inside a junction is matched too; its camera lane is then None)."""
        out = {}
        for vid, s in self.snap.items():
            lane, pos = s[tc.VAR_LANE_ID], s[tc.VAR_POSITION]
            if self.area:
                seen = isWithin(pos, self.area) or distancePointToPolygon(pos, self.area) <= MATCH_M
            else:
                seen = lane in self.zone_lanes and s[tc.VAR_LANEPOSITION] >= self.net.getLane(lane).getLength() - ZONE_M
            if seen:
                out[vid] = (self.zone_lanes.get(lane), *pos)
        return out

    def align(self, obs):
        if not self.cam_lanes:  # a site camera without a calibration yet
            return
        for v in traci.simulation.getPendingVehicles():  # an added vehicle SUMO could not insert (no room): dropped,
            if v.startswith("obs"):                      # or they pile up and enter later as ghosts
                traci.vehicle.remove(v)
        veh = self.zone()
        objs = []  # (object, x, y, camera lane id)
        for o in obs.objects:
            x, y = self.net.convertLonLat2XY(o.lon, o.lat)
            if self.area:
                hit = self.nearest(x, y)
                if hit:
                    objs.append((o, hit[1], hit[2], hit[0]))
            elif o.lane in self.cam_lanes:
                objs.append((o, x, y, o.lane))
        pairs = sorted(((cl != veh[v][0], (x - veh[v][1]) ** 2 + (y - veh[v][2]) ** 2, i, v)
                        for i, (o, x, y, cl) in enumerate(objs) for v in veh), key=lambda p: p[:2])
        used_o, used_v = set(), set()
        for other_lane, d2, i, v in pairs:
            if d2 <= MATCH_M ** 2 and i not in used_o and v not in used_v:
                used_o.add(i), used_v.add(v)
                o, x, y, cl = objs[i]
                lane = self.net.getLane(self.cam_lanes[cl])
                # keepRoute=2: the vehicle goes to exactly this edge and lane and the given x, y, whatever its route
                traci.vehicle.moveToXY(v, lane.getEdge().getID(), lane.getIndex(), x, y, keepRoute=2)
                if self.snap[v][tc.VAR_TYPE] != o.cls:  # the camera's class wins over the random one SUMO drew
                    traci.vehicle.setType(v, o.cls)
        for i, (o, x, y, cl) in enumerate(objs):
            if i not in used_o:
                self.add(o.cls, self.net.getLane(self.cam_lanes[cl]), x, y)
        for v in veh:
            self.miss[v] = 0 if v in used_v else self.miss.get(v, 0) + 1
            if self.miss[v] >= self.miss_n:
                traci.vehicle.remove(v)
                del self.miss[v]
        self.miss = {v: n for v, n in self.miss.items() if v in veh}

    def add(self, cls, lane, x, y):
        """A vehicle of class cls on lane at the point nearest (x, y), with a random onward route; nothing if the point
        is more than MATCH_M off the lane (a wrong lane label or calibration)."""
        off, dist = polygonOffsetAndDistanceToPoint((x, y), lane.getShape())
        if dist > MATCH_M:
            return
        self.n_added += 1
        edges = [lane.getEdge()]
        while len(edges) < ROUTE_EDGES:
            nxt = [e for e in edges[-1].getOutgoing() if e.allows(cls if cls != "car" else "passenger")
                   and e.getID().lstrip("-") != edges[-1].getID().lstrip("-")]
            if not nxt:
                break
            edges.append(self.rng.choice(sorted(nxt, key=lambda e: e.getID())))
        route = f"obsr{self.n_added}"
        traci.route.add(route, [e.getID() for e in edges])
        off = min(max(off, 0.0), lane.getLength() - 1.0)
        traci.vehicle.add(f"obs{self.n_added}", route, typeID=cls, depart="now", departLane=str(lane.getIndex()),
                          departPos=f"{off:.2f}", departSpeed="max")  # max: the fastest safe speed, so a car in a queue is inserted too

    # --- observations ---
    def post(self, obs):
        with self.lock:
            self.seq += 1
            self.obs[obs.cam] = (obs, time.monotonic(), self.seq)
            if self.obs_log:
                now = datetime.now().astimezone()
                with open(self.obs_log / f"{now:%Y%m%d}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"recv": now.isoformat(timespec="milliseconds"), **obs.model_dump()},
                                       separators=(",", ":")) + "\n")

    def camera(self):
        with self.lock:
            cur = self.obs.get(self.cam)
        if cur is None:
            return {"view_ok": False, "lanes": [], "age_s": None}
        obs, t, _ = cur
        out = {"view_ok": obs.view_ok, "lanes": [ln.model_dump() for ln in obs.lanes] if obs.view_ok else [],
               "age_s": round(time.monotonic() - t, 1)}
        if "camera_lanes" not in self.cfg and obs.view_ok:  # a site camera has no lane counts: vehicles in view, by class
            out["objects"] = {k: sum(o.cls == k for o in obs.objects) for k in KINDS}
        return out

    # --- output ---
    def _frame(self):
        return build_frame(self.net, self.snap, self.camera())

    def scene(self):
        lat, lon = self.cfg["camera_latlon"]
        camera = {"cam": self.cam, "lon": lon, "lat": lat, "lanes": list(self.cam_lanes.values())}
        if self.area_ll:
            camera["footprint"] = self.area_ll
        if self.cfg.get("panel_url"):  # where the viewer's camera panel finds the camera's live view
            camera["panel_url"] = self.cfg["panel_url"]
        out = build_scene(self.net, camera)
        if self.observed_only:
            out["observed_only"] = True
            out["label"] = "LIVE CAMERA POSITIONS"
        if self.cfg.get("rail"):
            out["rails"] = json.loads((ROOT / self.cfg["rail"]).read_text(encoding="utf-8"))
        return out


def create_app(twin, run=True):
    """The FastAPI app. run=False leaves the sim to the caller (tests call twin.tick() themselves)."""
    clients = set()

    async def loop():
        nxt = time.monotonic()
        while True:
            frame = await asyncio.to_thread(twin.tick)
            msg = json.dumps(frame, separators=(",", ":"))
            for ws in list(clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    clients.discard(ws)
            if twin.n_ticks % round(60 * twin.hz) == 0:
                log.info("t=%d s, %d vehicles, %.1f KB/msg, mean step %.1f ms", frame["t"], len(frame["vehicles"]),
                         len(msg) / 1024, sum(twin.step_ms) / len(twin.step_ms))
            nxt = max(nxt + 1.0 / twin.hz, time.monotonic() - 1.0)  # a slow stretch is not caught up in a burst
            await asyncio.sleep(max(0.0, nxt - time.monotonic()))

    @asynccontextmanager
    async def lifespan(app):
        task = None
        if run:
            await asyncio.to_thread(twin.start)
            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            twin.close()

    app = FastAPI(lifespan=lifespan)

    @app.post("/observations")
    def observations(obs: Observation):
        twin.post(obs)
        return {"ok": True}

    scene = []

    @app.get("/scene")
    def get_scene():
        if not scene:
            scene.append(twin.scene())
        return scene[0]

    @app.get("/buildings.geojson")
    def buildings():
        path = twin.data / "buildings.geojson"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="application/geo+json")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        clients.add(sock)
        try:
            if twin.frame is not None:
                await sock.send_text(json.dumps(twin.frame, separators=(",", ":")))
            while True:
                await sock.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(sock)

    if (ROOT / "twin/web").is_dir():
        app.mount("/", StaticFiles(directory=ROOT / "twin/web", html=True), name="web")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/1654_wide.yaml")
    ap.add_argument("--level", default="mid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--host", default=HOST, help="a field camera: this PC's tailnet address (never a public one)")
    ap.add_argument("--obs-log", type=Path, help="directory for the received observations, one <date>.jsonl per day")
    ap.add_argument("--hz", type=float, default=1.0, help="alignments and frames a second (observed-only twins)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    uvicorn.run(create_app(Twin(args.config, args.level, args.seed, obs_log=args.obs_log, hz=args.hz)), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()

"""The 3D viewer's feed from the live daemon's own SUMO (`hub_daemon --live --twin-port PORT`).

    GET /scene              roads, lights (twin.server.build_scene) labelled as simulation with assumed sensing
    GET /buildings.geojson  <data dir>/buildings.geojson
    GET /plan               the latest plan this daemon answered (404 before the first)
    WS  /ws                 one frame per loop (twin.server.build_frame + plan_id); the ambulance is typed "ambulance"
    /                       twin/web

Binds 127.0.0.1 only, runs in a daemon thread. TraCI is only touched by the daemon's main loop: it calls
publish() after each sim step, which stores the frame under a lock; the server thread only reads that value.
"""
import asyncio
import json
import threading
import time
from collections import deque
from pathlib import Path

import traci
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from twin.server import HOST, ROOT, TwinSim, build_frame, build_scene

LABEL = "SIMULATION (SUMO) · traffic sensing assumed"
WEB = ROOT / "twin/web"


def _lonlat(line):
    """[[lat, lon], ...] (the hub's order) -> [[lon, lat], ...] (deck.gl's)."""
    return [[lon, lat] for lat, lon in line]


def plan_doc(net, row, plan, explored, incident_edges=()):
    """The viewer's document for one answered request (pure): {id, leg, clear, eta_s, baseline_eta_s, explored (as PUT to the
    hub, lines in [lat, lon]), routes (chosen first; paths in [lon, lat]), actions, incident (lon/lat polylines)}.
    plan: the planned dict PUT to the hub; explored: explored_doc or None."""
    r = plan["route"]
    routes = [{"path": _lonlat(x["polyline"]), "eta_s": x["eta_s"], "distance_m": x["distance_m"],
               "via": x.get("via", ""), "chosen": i == 0} for i, x in enumerate([r, *r.get("alternatives", [])])]
    incident = [[[round(v, 6) for v in net.convertXY2LonLat(x, y)] for x, y in e.getShape()] for e in incident_edges]
    return {"id": row["id"], "leg": row.get("stage"), "eta_s": r["eta_s"], "baseline_eta_s": r["baseline_eta_s"],
            "clear": bool(row.get("clear")), "explored": explored, "routes": routes, "actions": plan["actions"], "incident": incident}


def junction(net):
    """Any real junction: the context subscription range (1e6 m) covers every vehicle whichever it is."""
    return next(j.getID() for j in net.getNodes() if j.getType() != "internal")


class TwinFeed:
    def __init__(self, net, sim, buildings_path):
        """sim: a planner.live.LiveSim subclass that subscribes vehicles after every (re)start (twin.server.TwinSim,
        with .junction set)."""
        self.net, self.sim, self.buildings = net, sim, Path(buildings_path)
        self.lock = threading.Lock()
        self.frame, self.seq, self.plan = None, 0, None
        self.step_ms = deque(maxlen=60)  # wall ms of the last 60 publish() calls
        self._scene = None

    def set_plan(self, doc):
        with self.lock:
            self.plan = doc

    def publish(self):
        """Main loop thread, after the sim step(s): read the subscription, build the frame, hand it over."""
        t0 = time.perf_counter()
        frame = build_frame(self.net, traci.junction.getContextSubscriptionResults(self.sim.junction) or {})
        with self.lock:
            frame["plan_id"] = self.plan["id"] if self.plan else None
            self.frame, self.seq = frame, self.seq + 1
        self.step_ms.append((time.perf_counter() - t0) * 1000)

    def latest(self):
        with self.lock:
            return self.frame, self.seq

    def scene(self):
        if self._scene is None:  # net geometry only, no TraCI
            self._scene = {**build_scene(self.net), "label": LABEL}
        return self._scene


def create_app(feed):
    app = FastAPI()

    @app.get("/scene")
    def scene():
        return feed.scene()

    @app.get("/buildings.geojson")
    def buildings():
        if not feed.buildings.exists():
            raise HTTPException(404)
        return FileResponse(feed.buildings, media_type="application/geo+json")

    @app.get("/plan")
    def plan():
        with feed.lock:
            doc = feed.plan
        if doc is None:
            raise HTTPException(404)
        return JSONResponse(doc)

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        sent = 0
        try:
            while True:
                frame, seq = feed.latest()
                if frame is not None and seq != sent:
                    sent = seq
                    await sock.send_text(json.dumps(frame, separators=(",", ":")))
                await asyncio.sleep(0.2)
        except (WebSocketDisconnect, RuntimeError):
            pass

    if WEB.is_dir():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def serve(feed, port):
    """Start the app on 127.0.0.1:port in a daemon thread; returns the uvicorn Server (set .should_exit to stop)."""
    server = uvicorn.Server(uvicorn.Config(create_app(feed), host=HOST, port=port, log_level="warning"))
    threading.Thread(target=server.run, name="twin-feed", daemon=True).start()
    return server


__all__ = ["LABEL", "TwinFeed", "TwinSim", "create_app", "junction", "plan_doc", "serve"]

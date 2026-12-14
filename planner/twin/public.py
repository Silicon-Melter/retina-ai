"""Read-only public face of a running twin: the viewer, the scene and the frame feed, relayed. Nothing can be posted.

    python -m twin.public --twin http://127.0.0.1:8093 [--port 8094]
    tailscale funnel --bg --https=10000 http://127.0.0.1:8094        (public: https://<this PC>.ts.net:10000/)
    tailscale funnel --https=10000 off                               (closes it again)

Binds 127.0.0.1 only; Tailscale Funnel is the public door. Serves twin/web, GET /scene and /buildings.geojson (fetched
from the twin, cached 60 s) and WS /ws (every frame of the twin's own /ws, relayed to at most MAX_CLIENTS viewers; what a
viewer sends is ignored). There is no /observations here, so the public cannot feed the twin. What it shows is what the
twin shows: anonymous classes and positions and the camera's place, no camera pixels. --panel-url sets what the viewer's
"Show camera panel" button opens (scene.camera.panel_url), e.g. a live video page that is public already; without it
the button points at 127.0.0.1, which only works on the edge machine itself.
"""
import argparse
import asyncio
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
MAX_CLIENTS = 50
CACHE_S = 60


def create_app(twin_url, panel_url=None):
    clients, last, cache = set(), [None], {}

    async def relay():
        while True:
            try:
                async with websockets.connect(twin_url.replace("http", "ws", 1) + "/ws", max_size=None) as ws:
                    async for msg in ws:
                        last[0] = msg
                        for c in list(clients):
                            try:
                                await asyncio.wait_for(c.send_text(msg), 2)
                            except Exception:  # gone or too slow: dropped, the viewer reconnects by itself
                                clients.discard(c)
            except Exception:  # the twin is restarting
                await asyncio.sleep(2)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(relay())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    async def fetch(path, ctype):
        t, body = cache.get(path, (-CACHE_S, None))
        if time.monotonic() - t >= CACHE_S:
            try:
                async with httpx.AsyncClient(timeout=10) as c:
                    r = await c.get(f"{twin_url}/{path}")
            except httpx.HTTPError:
                raise HTTPException(502, "the twin is not answering")
            if r.status_code != 200:
                raise HTTPException(r.status_code)
            body = r.content
            if path == "scene" and panel_url:
                doc = json.loads(body)
                if doc.get("camera"):
                    doc["camera"]["panel_url"] = panel_url
                body = json.dumps(doc, separators=(",", ":")).encode()
            cache[path] = (time.monotonic(), body)
        return Response(body, media_type=ctype)

    @app.get("/scene")
    async def scene():
        return await fetch("scene", "application/json")

    @app.get("/buildings.geojson")
    async def buildings():
        return await fetch("buildings.geojson", "application/geo+json")

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        if len(clients) >= MAX_CLIENTS:
            return await sock.close(1013)
        await sock.accept()
        clients.add(sock)
        try:
            if last[0] is not None:
                await sock.send_text(last[0])
            while True:
                await sock.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(sock)

    app.mount("/", StaticFiles(directory=ROOT / "twin/web", html=True), name="web")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--twin", required=True, help="the running twin, e.g. http://127.0.0.1:8093")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--panel-url", help="page the viewer's camera panel opens (must be public already)")
    a = ap.parse_args()
    uvicorn.run(create_app(a.twin.rstrip("/"), a.panel_url), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

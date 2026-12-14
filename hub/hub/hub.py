"""RETINA hub: receives detection records from the detectors and serves them to viewers.

One process, two listening sockets:
  public  RETINA_PUBLIC_HOST:RETINA_PUBLIC_PORT (127.0.0.1:8000) - dashboard, /api/latest|events|logs, /ws.
          Exposed to the internet by Tailscale Funnel, so it is read-only.
  ingest  RETINA_INGEST_HOST:RETINA_INGEST_PORT (tailnet IP:8001) - POST /api/ingest and the private routes of
          store.py (/api/cases, /api/units, /api/plans) and trafficmap.py (/api/trafficmap), all with the Bearer token.
          Never funneled; all of them are refused (404) on any other port.
"""
import asyncio
import hmac
import json
import os
import re
import socket
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import store
import trafficmap

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
DATA = Path(os.environ.get("RETINA_DATA_DIR", ROOT / "data"))
LOGS = DATA / "logs"
EVENTS_FILE = DATA / "events.jsonl"
TOKEN = os.environ.get("RETINA_INGEST_TOKEN", "")
PUBLIC_HOST = os.environ.get("RETINA_PUBLIC_HOST", "127.0.0.1")
PUBLIC_PORT = int(os.environ.get("RETINA_PUBLIC_PORT", "8000"))
INGEST_HOST = os.environ.get("RETINA_INGEST_HOST", "0.0.0.0")
INGEST_PORT = int(os.environ.get("RETINA_INGEST_PORT", "8001"))
RETENTION_DAYS = int(os.environ.get("RETENTION_DAYS", "90"))
CASE_RETENTION_DAYS = int(os.environ.get("CASE_RETENTION_DAYS", "30"))  # closed cases and GPS fixes (store.py)
MAX_EVENTS = 200  # ambulance events kept in memory for /api/events
SEND_TIMEOUT = 2.0  # seconds; a viewer that can't take a message this fast is dropped, so it never stalls ingest

SOURCE_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
LOG_FILE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\.jsonl")

latest = {}  # source -> (record, time received); snapshot and ambulance_detected records
lanes = {}  # source -> (record, time received); lane_state records, kept apart so they don't replace `latest`
events = deque(maxlen=MAX_EVENTS)
viewers = set()


def load_events():
    if EVENTS_FILE.exists():
        with open(EVENTS_FILE, encoding="utf-8") as f:
            for line in deque(f, maxlen=MAX_EVENTS):
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass


def prune_logs():
    """Deletes daily log files older than RETENTION_DAYS (by the date in the file name)."""
    cutoff = (date.today() - timedelta(days=RETENTION_DAYS)).isoformat()
    for path in LOGS.glob("*/*.jsonl"):
        if path.stem < cutoff:
            path.unlink()


async def prune_loop():
    while True:
        prune_logs()
        store.prune(CASE_RETENTION_DAYS)
        await asyncio.sleep(6 * 3600)


@asynccontextmanager
async def lifespan(app):
    LOGS.mkdir(parents=True, exist_ok=True)
    store.open_db(DATA / "cases.db")
    trafficmap.load()
    load_events()
    task = asyncio.create_task(prune_loop())
    yield
    task.cancel()
    store.close_db()


app = FastAPI(title="RETINA hub", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


async def broadcast(message):
    text = json.dumps(message, ensure_ascii=False)

    async def send(ws):
        try:
            await asyncio.wait_for(ws.send_text(text), SEND_TIMEOUT)
        except Exception:
            viewers.discard(ws)

    await asyncio.gather(*(send(ws) for ws in list(viewers)))


def require_ingest(request: Request):
    """Guard of every private route: 404 unless the request came in on the ingest port (so the public side never
    reveals the route), then 401 unless the Bearer token matches."""
    if request.scope["server"][1] != INGEST_PORT:
        raise HTTPException(404)
    auth = request.headers.get("authorization", "")
    if not hmac.compare_digest(auth.encode(), f"Bearer {TOKEN}".encode()):
        raise HTTPException(401, "bad token")


app.include_router(store.router, dependencies=[Depends(require_ingest)])
app.include_router(trafficmap.router, dependencies=[Depends(require_ingest)])
app.add_middleware(store.PrivateRoutes, guard=require_ingest)


@app.post("/api/ingest")
async def ingest(request: Request):
    require_ingest(request)
    body = await request.json()
    records = body if isinstance(body, list) else [body]
    by_file = {}
    for r in records:
        source = r.get("source") if isinstance(r, dict) else None
        if not isinstance(source, str) or not SOURCE_RE.fullmatch(source):
            raise HTTPException(400, "each record needs a 'source' of letters, digits, _ or -")
        day = str(r.get("timestamp", ""))[:10]
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            day = date.today().isoformat()
        if r.get("event") != "detections":  # one per frame, for the traffic map only: /api/logs is public
            by_file.setdefault((source, day), []).append(r)
    for (source, day), recs in by_file.items():
        (LOGS / source).mkdir(exist_ok=True)
        with open(LOGS / source / f"{day}.jsonl", "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    now = time.time()
    shown = []  # a detections record comes once per frame: it feeds the traffic map, never the dashboard
    for r in records:
        if r.get("event") == "detections":
            trafficmap.add(r, now)
        else:
            shown.append(r)
    new_events = [r for r in records if r.get("event") == "ambulance_detected"]
    if new_events:
        with open(EVENTS_FILE, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new_events)
        events.extend(new_events)
    for r in shown:
        (lanes if r.get("event") == "lane_state" else latest)[r["source"]] = (r, now)
    # Viewers get every ambulance event but only the newest record of each (source, event) (a reconnect backlog would be stale).
    newest = {(r["source"], r.get("event")): r for r in shown}
    for r in shown:
        if r.get("event") == "ambulance_detected" or newest[(r["source"], r.get("event"))] is r:
            await broadcast({"type": "record", "record": r})
    return {"ok": True, "received": len(records)}


@app.get("/api/latest")
async def get_latest():
    now = time.time()
    return {source: {"record": r, "age_s": round(now - t, 1)} for source, (r, t) in latest.items()}


@app.get("/api/lanes")
async def get_lanes():
    now = time.time()
    return {source: {"record": r, "age_s": round(now - t, 1)} for source, (r, t) in lanes.items()}


@app.get("/api/events")
async def get_events(limit: int = 50):
    return list(events)[-max(1, min(limit, MAX_EVENTS)):][::-1]


@app.get("/api/logs")
async def list_logs():
    out = {}
    for d in sorted(p for p in LOGS.iterdir() if p.is_dir()):
        out[d.name] = [{"file": f.name, "bytes": f.stat().st_size} for f in sorted(d.glob("*.jsonl"), reverse=True)]
    return out


@app.get("/api/logs/{source}/{file}")
async def download_log(source: str, file: str):
    if not SOURCE_RE.fullmatch(source) or not LOG_FILE_RE.fullmatch(file):
        raise HTTPException(404)
    path = LOGS / source / file
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="application/x-ndjson", filename=f"retina_{source}_{file}")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    viewers.add(ws)
    try:
        while True:
            await ws.receive_text()  # viewers send nothing; this just waits for the disconnect
    except WebSocketDisconnect:
        pass
    finally:
        viewers.discard(ws)


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


def listen(host, port):
    sock = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    if os.name != "nt":  # on Windows SO_REUSEADDR lets two processes bind the same port
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    return sock


def main():
    if not TOKEN:
        raise SystemExit("RETINA_INGEST_TOKEN is not set (see .env.example)")
    if PUBLIC_PORT == INGEST_PORT:
        raise SystemExit("RETINA_PUBLIC_PORT and RETINA_INGEST_PORT must differ")
    sockets = [listen(PUBLIC_HOST, PUBLIC_PORT), listen(INGEST_HOST, INGEST_PORT)]
    print(f"public  http://{PUBLIC_HOST}:{PUBLIC_PORT}  (dashboard, read-only API)", flush=True)
    print(f"ingest  http://{INGEST_HOST}:{INGEST_PORT}/api/ingest  (token)", flush=True)
    config = uvicorn.Config(app, log_level="info", ws_ping_interval=20, proxy_headers=True)
    uvicorn.Server(config).run(sockets=sockets)


if __name__ == "__main__":
    main()

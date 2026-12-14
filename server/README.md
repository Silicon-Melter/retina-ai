# server (the RETINA hub)

The RETINA hub is the proof-of-concept "cloud" of the system. It is a small FastAPI server (plus a MediaMTX video relay) that receives detection records from the edge and from the perception service, keeps the ambulance alerts and lane queues, and serves them to viewers on a dashboard with live video. A second, private part of the same API stores cases, units, ambulance positions and route plans, which the planner answers; an EMS app uses these routes through the API. A traffic-map endpoint turns camera detections into a congestion level per road segment.

```
camera -> edge device (MediaMTX relay, see ../roadside) --RTSP--> hub MediaMTX --WebRTC/HLS--> dashboard
                                                                 |
                                                                 +-> perception service (../perception, GPU) -- lane_state --+
edge detections (ambulance_detected, snapshot) --POST /api/ingest (Bearer token)---------------------------------------------+
                                                                                                                              v
                                                          hub (FastAPI): dashboard, read-only API, /ws        <-- planner (../planner) polls and answers route plans
```

Design properties:
- **Two sockets, one process.** The public socket (`127.0.0.1:8000` by default) serves the dashboard and a read-only API, and is the one you expose to the internet (for example with Tailscale Funnel). The ingest socket (`RETINA_INGEST_PORT`, default 8001) takes every write and every private route, and needs `Authorization: Bearer $RETINA_INGEST_TOKEN`. The private routes answer 404 on the public socket, so it never reveals them. Never expose the ingest port.
- **No blank screens.** MediaMTX pulls the edge stream itself and plays a placeholder while the edge is offline; the perception service posts nothing during the placeholder.
- **No viewer login.** Anyone with the public URL can watch the camera. Share it carefully: Thailand's PDPA covers identifiable people and plates.

Install and run: see [SETUP.md](SETUP.md).

## Run

```bash
cp .env.example .env              # then set RETINA_INGEST_TOKEN and EDGE_RTSP; keep .env secret
docker compose up -d --build      # mediamtx + hub
docker compose --profile perception up -d --build   # also the GPU perception service (needs ../perception/lanes/<cam>.yaml)
./scripts/check.sh                # checks every hop; every line should say [ok]
```

`docker-compose.yml` uses host networking, so ports, Funnel and the ingest bind are the same as without Docker. Logs: `docker compose logs -f hub|mediamtx|perception`.

To try the hub on its own, without video:

```bash
RETINA_INGEST_TOKEN=test RETINA_INGEST_HOST=127.0.0.1 python hub/hub.py
```

The dashboard is then at http://127.0.0.1:8000 and the ingest at http://127.0.0.1:8001. Installing needs the root environment (`conda env create -f environment.yml && conda activate retina`, from the repo root) or `pip install -r hub/requirements.txt`; the commands run from inside `server/`.

Settings are in `.env` (see `.env.example`): `RETINA_INGEST_TOKEN`, `RETINA_INGEST_HOST`/`PORT`, `RETINA_PUBLIC_HOST`/`PORT`, `RETENTION_DAYS` (daily logs, default 90), `CASE_RETENTION_DAYS` (closed cases and GPS fixes, default 30), `EDGE_RTSP` (the edge's stream) and, for the perception service, `PERCEPTION_CAM` and `PERCEPTION_MODEL`.

## Endpoints

Public socket (read-only):

| Route | Purpose |
|---|---|
| `GET /` | dashboard (Thai and English): live video, online badge, vehicle counts, lane queue card, ambulance banner with optional beep, events table, log downloads |
| `GET /api/latest` | newest `snapshot` or `ambulance_detected` record per source, with its age in seconds |
| `GET /api/lanes` | newest `lane_state` record per source (lane id, count, queue length, motorcycles, blocked), with its age |
| `GET /api/events?limit=` | recent ambulance events, newest first |
| `GET /api/logs`, `GET /api/logs/{source}/{YYYY-MM-DD}.jsonl` | list and download the daily log files (one per source per day, JSON Lines) |
| `WS /ws` | pushes every ambulance event and the newest record of each source and event type |
| `GET /static/*` | dashboard assets |

Ingest socket (Bearer token):

| Route | Purpose |
|---|---|
| `POST /api/ingest` | one record or a list. Events: `snapshot`, `ambulance_detected`, `lane_state` (from `../perception/scripts/serve.py`) and `detections` (boxes per frame, for the traffic map; not logged) |
| `PUT /api/cases/{id}`, `POST /api/cases/{id}/events`, `GET /api/cases?open=1`, `GET /api/cases/{id}?events=1` | case record and its events |
| `PUT /api/units/{id}`, `GET /api/units`, `POST /api/units/{id}/positions`, `GET /api/units/{id}/position?source=app\|sumo` | units and ambulance GPS fixes |
| `POST /api/plans`, `GET /api/plans?state=pending`, `PUT /api/plans/{id}`, `GET /api/plans/by-case/{case_id}` | route plans: a request is posted, the planner answers it |
| `PUT /api/plans/{id}/explored`, `GET /api/plans/by-case/{case_id}/explored` | the planner's explored travel-time wave for a plan |
| `GET /api/incidents?since=` | anonymous incident records (no patient fields) |
| `GET /api/trafficmap?bbox=`, `PUT /api/trafficmap/sumo` | congestion level per road segment from camera detections; the planner's simulation writes its own layer |

A `lane_state` record looks like:

```json
{"timestamp": "...", "source": "cam1", "event": "lane_state", "frame_size": [352, 288], "model": "dfine_x", "latency_ms": 70,
 "lanes": [{"lane_id": "1", "count": 5, "queue_len": 3, "motorcycles": 1, "blocked": false, "ts": "..."}]}
```

`source` must match `[A-Za-z0-9_-]{1,32}`. Case data is demo data only. Closed cases and old GPS fixes are deleted after `CASE_RETENTION_DAYS`; open cases are kept.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/install.sh` | the older systemd installer (apt packages, venv, MediaMTX, `.env` with a random token); superseded by Docker Compose but still writes a usable `.env` |
| `scripts/check.sh` | check every hop: containers, edge stream, hub path, WebRTC, HLS, API, ingest auth, public URL |
| `scripts/funnel.sh` | publish the dashboard and the HLS video with Tailscale Funnel (the ingest port is never published) |
| `scripts/stub_planner.py` | stand-in planner: answers each pending plan with a straight line at 30 km/h and no clearing actions. The real one is `python -m planner.hub_daemon` in [../planner](../planner/README.md) |
| `scripts/export_cams.py` | export camera calibration and road lanes (map geometry only, no frames) into `hub/cams/` for the traffic map, from the planner's reviewed calibrations. The output is committed |
| `scripts/replay_detections.py` | demo feed for the traffic map: replays recorded detections as `detections` records, one tick per second |
| `scripts/latency.sh` | per-hop video delay, measured with `hub/static/clock.html` held in front of the camera |

## Tests

```bash
pytest
```

Each test starts a fresh hub on a temporary data directory with the fake token `test-token` and binds no port, so it is safe to run next to a live hub. The tests need `fastapi` and `httpx` (`hub/requirements-dev.txt`).

## Known limits

- WebRTC needs the viewer on the same tailnet; the public Funnel page falls back to video-only HLS, 1 to 3 s behind, with limited bandwidth.
- Over a mobile (CGNAT) uplink the edge-to-hub link may go through a relay, which adds delay.
- The placeholder video MediaMTX plays during outages is 1920x1080; anything reading the stream must check the MediaMTX API's `online` field (the perception service does).

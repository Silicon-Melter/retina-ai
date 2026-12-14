# planner

Ambulance route choice and traffic clearing for RETINA, tested in SUMO. Given an ambulance position and a goal, the planner picks the route that is easiest to clear (not just the shortest), then clears it ahead of the ambulance: it turns the approach green early so queued cars drain before the ambulance arrives (without spilling cars into the next junction), holds the cross streets, and models LED signs that ask cars to leave the ambulance's lane. It also picks the closest ambulance by travel time. In simulation the "global map" (queue state at every junction) is SUMO's true state; camera `lane_state` records from the hub can replace it at camera junctions. The folder also holds the camera-to-SUMO calibration tools and a 3D digital twin that shows SUMO traffic aligned to anonymous camera observations.

The design, algorithm, experiments and pass bar are in [docs/design.md](docs/design.md).

## Setup

From the repo root:

```bash
conda env create -f environment.yml
conda activate retina
cd planner
pytest
python -m sim.demand --levels mid
python -m sim.run --mode none --level mid --seed 0
```

All commands run from inside `planner/`. The environment includes SUMO 1.28 (`sumo`, `sumo-gui`), `traci` and `sumolib`. The narrow Hua Chiew net is read from `map/sumo/groups/huachiew/` in this repo and is never modified here. The wide nets are built from OpenStreetMap data committed under `net/` (see "Nets"). Run outputs, demand files, screenshots and videos go under `data/` (gitignored). Road network data is © OpenStreetMap contributors (ODbL).

Times are SUMO seconds inside the planner; only the hub JSON uses epoch seconds. The nets are left-hand traffic: lane 0 is the curb lane and the highest index is the median lane.

## Nets and configs

| Config | Net |
|---|---|
| `config/huachiew.yaml` | the narrow net of the Hua Chiew ambulance route (from `map/`), with corridor demand |
| `config/huachiew_wide.yaml` | all car roads of the Hua Chiew area, built here, with background traffic and route choice |
| `config/huachiew_wide_real.yaml` | the wide net with signals measured from archived CCTV footage |
| `config/huachiew_wide_calib.yaml` (+ `huachiew_wide_supply.fix.yaml`) | the real-signal net with lanes widened to measured supply and demand calibrated to archive counts; motorcycles filter between cars (SUMO sublane model) |
| `config/1654_wide.yaml` | about +-1 km around camera 1654 (Pradiphat junction), for the 3D twin |
| `config/site_9001.yaml`, `site_9001_mock.yaml` | a field-camera site (camera 9001), and a mock-up of it with plain SUMO traffic and a level crossing |

`python -m net.build [--config config/huachiew_wide.yaml]` builds a wide net into `data/net/` from the committed OpenStreetMap file under `net/` (the config's `build:` block holds the box, files and OSM fixes). `--refetch` downloads OSM again.

## Commands

Simulation and experiments:

| Command | Purpose |
|---|---|
| `pytest` | tests |
| `python -m sim.demand --levels low,mid,high` | demand files in `data/.../demand/` (corridor flows on the narrow net; with a wide config, background trips between main roads) |
| `python -m sim.run --mode none\|naive\|planner_fixed --level mid --seed 0 [--no-amb] [--naive-x 150] [--gui]` | one run with an ambulance; metrics to `<data>/runs/<id>/metrics.json` |
| `python -m sim.run --config config/huachiew_wide.yaml --mode shortest\|planner_noclear\|planner --incident none\|route1\|corridor\|<edge ids>` | wide net: `shortest` drives the shortest route; `planner_noclear` and `planner` choose the route once at departure by predicted arrival, and `planner` also clears it |
| `python -m sim.experiment --modes none,naive,planner_fixed --levels low,mid,high --seeds 0-4` | the grid in parallel; medians table in `data/reports/` |
| `python -m sim.grid --config config/huachiew_wide.yaml --modes ... --levels ... --incidents none,route1 --seeds 0-9` | the wide-net grid with incidents; prints and writes the trip table |
| `python -m sim.paired`, `python -m sim.e3`, `python -m sim.e6` | paired comparisons against each baseline (median saving with bootstrap CI), and trips from other start points and departure times |
| `python -m sim.case --config config/huachiew_wide_calib.yaml --level high --seed 138 --start=<edge> --t 813 --out <case.json>` | plan one trip on a fixed traffic state and print each candidate route's per-junction cost (use `--start=` with `=`, edge ids can start with `-`) |
| `python -m sim.render --run data/wide/runs/<id> --out data/wide/video/<id>.mp4` | offline demo video of a run (wave from the hospital, top-3 routes, the ambulance; no GUI) |
| `python -m sim.playback [--day 2026-10-19 --at 09:00]` | on-screen check: sumo-gui with `planner_fixed` beside recorded camera frames in sync (needs your own recorded frames) |
| `python -m sim.calibrate`, `sim.supply`, `sim.edge_counts` | calibrate demand and lane supply to measured edge counts (see the docstrings) |

Camera to SUMO (`cams/`):

| Command | Purpose |
|---|---|
| `python -m cams.calib_ui [--port 8090]` | local page (127.0.0.1) to review and edit `calib/<id>.yaml`: point pairs and drawn lines linking camera pixels to lat/lon on a satellite crop |
| `python -m cams.detect` | detect vehicles in recorded frames of a camera (D-FINE-X from `../perception`) |
| `cams/sync.py` | makes SUMO's vehicles in a camera's zone match its detections each frame (`cams.sync.SUMO_ARGS`) |
| `python -m cams.render --cam <id> --calib <file> --out <dir>` | check images for a calibration and its per-point and leave-one-out errors |
| `python -m cams.calib_eval --cam <id> --cand <A> --ref <B>` | score a calibration against a reference |

The calibration files in `calib/` map each camera's 352x288 frame to ground metres by a homography fitted to point pairs and lines. Satellite crops come from `../map/scripts/fetch_sat.py`.

Hub link:

| Command | Purpose |
|---|---|
| `HUB_INGEST_URL=http://<hub>:8001 RETINA_INGEST_TOKEN=<token> python -m planner.hub_daemon [--once]` | answer the hub's pending route requests with static free-flow costs (replaces `../server/scripts/stub_planner.py`) |
| `python -m planner.hub_daemon --live --incident none\|corridor\|route1\|<edges> --level mid --seed 0 [--twin-port 8096]` | with `--live`, run headless SUMO on the wide net with background demand, one sim second per wall second: routes are chosen by predicted arrival with clearing, the sim ambulance drives each answered leg, its position is POSTed to the hub every second and the SUMO traffic layer every 10 s. Wide net, mid demand: about 30 ms per sim second, a plan about 0.2 s. `--twin-port` also serves the 3D viewer from the daemon's own SUMO on 127.0.0.1 |

3D twin (`twin/`; viewer in `twin/web/`):

| Command | Purpose |
|---|---|
| `python -m sim.demand --config config/1654_wide.yaml --levels mid` | background trips for the twin (no corridor; density from the config's `background_period`) |
| `python -m twin.server --config config/1654_wide.yaml --level mid --seed 0 [--port 8093]` | SUMO on the 1654 net at 1 sim s per wall s, 127.0.0.1 only. `POST /observations` takes anonymous camera objects (class and position; the latest per camera is kept in memory), `GET /scene`, `WS /ws` (one frame per sim second), `GET /buildings.geojson`; the viewer is served at `/`. Camera observations come from `../perception/scripts/edge.py` |
| `python -m twin.public --twin http://127.0.0.1:8093` | read-only relay of a running twin (the viewer, scene and frames; nothing can be posted) |
| `python -m planner.twin_demo --case <case.json> --manual` | the twin with one planned ambulance trip and no hub, for recording demo videos |

Only camera 1654 is aligned in the twin; other cameras in the area are assumed working, with SUMO's generated traffic standing in for them. Camera lanes map to SUMO lanes through `camera_lanes` in the config, and only the last 100 m of them are aligned.

## Results

Pass bar: ambulance trip time at least 30% below no preemption, with spillback no worse than the naive baseline. All numbers below are simulation, with 10 seeds per cell unless stated.

- **Narrow net (M3, median ambulance trip, mid demand, 5 seeds):** none 499 s, naive 434 s, `planner_fixed` 328 s (-34% against none; an empty road takes 239 s). `planner_fixed` beats naive on every seed at every level, with less spillback. `naive` turns each control point's approach green when the ambulance is 150 m before its first stop line.
- **Wide net, route choice (A5, median trip in seconds, no incident):**

  | level | none | naive | planner_fixed | shortest | planner_noclear | planner |
  |---|---|---|---|---|---|---|
  | low | 390.5 | 326 | 293.5 | 289.5 | 375 | 257 |
  | mid | 526 | 487.5 | 377 | 288 | 376 | 255.5 |
  | high | 918 (8/10 arrived) | 802.5 | 453.5 | 292 | 376 | 258 |

  With the corridor blocked, `planner` leaves it on every seed at every level (median 0.30 to 0.32 of `planner_fixed`). Spillback is 0 s for `planner` in every cell. Predicted against realised arrival (median error) is 4.5 to 10.5%.
- **Caveat:** background demand runs on primary, secondary and tertiary roads only, so the side streets that `shortest` uses are nearly empty and it stays near 288 s whatever the level. Real side streets have parked cars and turning traffic, so `shortest` is not a strong baseline here, and its weakness shows only when its route is blocked (666 to 735 s with the first route closed).
- These are simulation results only. Today the planner reads SUMO's true queue state; feeding it camera `lane_state` records from the hub is planned (milestone M6 in the design), and perception does not yet meet its own pass bar (see [../perception](../perception/README.md)).

## Layout

| Path | Contents |
|---|---|
| `planner/` | the planner: corridor model (`corridor.py`), clearance schedule (`schedule.py`), route costs and choice (`routes.py`, `choose.py`, `costs.py`), live loop (`live.py`), hub daemon, twin feed |
| `sim/` | SUMO runs, controllers (`none`, `naive`, planner), demand, metrics, experiment runners |
| `net/` | wide-net builder and the committed OpenStreetMap extracts |
| `cams/` | camera calibration tools and camera-to-SUMO sync |
| `twin/` | 3D twin server, viewer and recorder |
| `config/`, `calib/` | net configs and camera calibrations |
| `tests/` | pytest suite |

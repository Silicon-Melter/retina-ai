# RETINA

**Clearing the road ahead of an ambulance, using the traffic cameras a city already has.**

In Bangkok, an ambulance stuck at a red light or behind a queue loses minutes that matter for the patient.
Traffic-light pre-emption, which turns the ambulance's light green as it gets close, often starts too late:
the queue in front of the light has no time to drive away. RETINA reads the queues from existing CCTV cameras,
picks the route that will be fastest *after* clearing, and turns each light green early enough that its queue
has gone by the time the ambulance arrives.

<p align="center">
  <a href="docs/video/retina-early-greens.mp4"><img src="docs/img/early-green.gif" width="420" alt="Simulation: about 25 cars wait at a red light; the light turns green 42 s before the ambulance arrives, the queue drives away and the ambulance passes through an empty lane"></a>
</p>
<p align="center"><em>How an early green works, at one junction of a simulated run (SUMO traffic, drawn in Blender on OpenStreetMap buildings).</em><br>
<a href="docs/video/retina-early-greens.mp4"><strong>▶ Watch the full video (51 s)</strong></a>: the problem, the plan and the same trip with and without RETINA.</p>

This repository holds the AI and traffic side of the project: perception, the map and digital twin, the
planner, the central server and the roadside devices. The EMS dispatch app, which talks to the server's API, is a separate
project and is not included.

> **Status: research prototype.** Every planner result below comes from simulation (SUMO). Nothing here has
> controlled a real traffic light. See [Results](#results) and [Limitations](#limitations).

## How it works

```mermaid
flowchart LR
    subgraph roadside["roadside/"]
        cam["CCTV camera<br/>(already installed)"]
        relay["Camera relay<br/>MediaMTX on Raspberry Pi 5"]
        amb["Ambulance detector<br/>YOLO11 + CLIP on Jetson Thor"]
    end

    subgraph perception["perception/"]
        det["Detect vehicles<br/>D-FINE-X, 1 frame/s"]
        lanes["Count queues<br/>per lane"]
        privacy["Privacy edge<br/>no pixels leave"]
    end

    calib["map/<br/>camera calibration<br/>pixel to lat/lon"]
    hub["server/<br/>ingest, dashboard,<br/>traffic map, plan queue"]

    subgraph planner["planner/"]
        costs["1. Live travel time<br/>per road and light"]
        routes["2. Up to 3 distinct<br/>routes to hospital"]
        greens["3. Early green for<br/>every light on each"]
        pick["4. Earliest predicted<br/>arrival wins"]
    end

    plan["Route + signal plan<br/>(simulated in SUMO)"]
    twin["Digital twin<br/>3D live view"]

    cam --> relay --> det --> lanes --> privacy
    calib -.-> privacy
    privacy -- "anonymous observations:<br/>class, position, lane, counts" --> hub
    privacy --> twin
    amb -- "ambulance sightings" --> hub
    hub --> costs --> routes --> greens --> pick --> plan
    plan --> twin
    plan -. "re-plan every second" .-> costs
```


1. **Perception** (`perception/`) detects vehicles in one camera frame per second (D-FINE-X) and turns them into
   per-lane queue counts. The privacy edge (`perception/scripts/edge.py`) sends only an anonymous observation per
   second: vehicle class, map position, lane and lane counts. No image, box or track ID leaves the device.
2. **Map** (`map/`) calibrates each camera to the ground: image pixel → local metres → latitude/longitude.
3. **Planner** (`planner/`) measures live travel times, finds up to three distinct routes to the hospital, plans
   an early green for every traffic light on each route, and picks the route with the earliest predicted arrival.
   While the ambulance drives, it re-plans the greens every second. [How the planner works](#the-planner-in-short).
4. **Server** (`server/`, called "the hub" in the code) sits between the parts: it takes observations in, serves the dashboard and the live
   traffic map, keeps the case record and queues route-plan requests for the planner.
5. **Roadside** (`roadside/`) is the hardware next to the camera: a camera relay (MediaMTX) on a Raspberry Pi 5, plus an
   ambulance detector on an NVIDIA Jetson Thor.

## What it looks like

**Perception.** The detector and the queue logic on a public photo. Each box takes the colour of the hand-drawn
lane it falls in; the per-lane counts come from `perception/perception/queue.py`.

![A queue at a Bangkok junction seen from a footbridge, with a box on every detected vehicle, four tinted lanes, a red stop line and a count and queue length per lane](docs/img/perception-example.jpg)

*Run it yourself: `python scripts/example_photo.py` in `perception/` (needs a CUDA GPU). This photo is not from a
project camera, and its lane outlines and ground scale are rough, so it shows what the pipeline does, not how
accurate it is; the measured accuracy is under [Results](#results). Photo: Bernard Spragg, public domain (CC0), via
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bangkok_Traffic._(48058090672).jpg); nearest licence
plates blurred.*

**Planner.** One run of the experiment, same traffic on both sides, 4 min 10 s after the ambulance (circled) left.

![Two SUMO views of the same road: with pre-emption the ambulance is at the back of a queue; with RETINA's early greens the road is clear and it is two junctions further on](docs/img/sumo-comparison.jpg)

*With pre-emption (left) the ambulance is at the back of a queue. With RETINA's early greens on the same route
(right) the queues have cleared and it is two junctions further on. It arrived after 587 s with pre-emption and
452 s with early greens. SUMO, measured signal timings, mid traffic, seed 43: one run, not an average.*

**Field test, 7 December 2026.** The roadside box on a footbridge at a KMITL level crossing, and the live twin it fed.

<p>
  <img src="docs/img/field-hardware.jpg" width="38%" alt="An open outdoor cabinet on a footbridge holding a Jetson Thor, a network switch and a router">
  <img src="docs/img/field-twin.jpg" width="60%" alt="3D twin of the level crossing with car models where the camera saw vehicles">
</p>

*Left: the Jetson Thor, a network switch and a router in an outdoor cabinet, wired to the camera. Right: the twin at
16:28. Each car model stands for a vehicle the camera saw at that second, placed from its class and map position
only. Map data © OpenStreetMap contributors.*

## Repository layout

| Folder | What it is | Main entry points |
|---|---|---|
| [`perception/`](perception/) | Vehicle detection, per-lane queues, evaluation, privacy edge, archive counting | `scripts/serve.py`, `scripts/edge.py`, `scripts/eval_queue.py` |
| [`planner/`](planner/) | Route choice, early-green scheduler, SUMO experiments, 3D digital twin | `python -m sim.run`, `python -m twin.server` |
| [`map/`](map/) | Camera calibration (homography), camera-to-map projection, SUMO nets per camera group | `scripts/run.py`, `scripts/check_calib.py` |
| [`server/`](server/) | Central server ("the hub", FastAPI): ingest, dashboard, case record, plan queue, traffic map | `docker compose up` (see `server/SETUP.md`) |
| [`roadside/`](roadside/) | Devices next to the camera: video relay (MediaMTX) and ambulance detector (YOLO11 + ByteTrack + CLIP) | `docker compose up` |
| [`docs/`](docs/) | Results of every experiment: question, setup, pass bar, numbers, verdict | [`docs/RESULTS.md`](docs/RESULTS.md) |

## Results

All figures are from the project's own measurements. [`docs/RESULTS.md`](docs/RESULTS.md) gives the setup, the
pass bar set before each test, the data split and the verdict; `perception/docs/design.md` and `planner/docs/design.md` have the method.

**Planner (simulation, SUMO 1.28, Hua Chiew Hospital area, Bangkok)**

![Map of the simulated network: every road, 38 traffic lights, the usual route to the hospital and 20 other start points](docs/img/network.svg)

*The test network, drawn from the simulation's own files: 3,596 roads, 38 traffic lights, the usual 2.5 km route to
Hua Chiew Hospital, and the 20 other start points of test E3. Road data © OpenStreetMap contributors.*

| Test | Result |
|---|---|
| Early-green clearing alone vs no help, mid traffic (corridor net) | Trip 328 s vs 499 s (−34 %); pre-emption 434 s |
| Full planner vs the strongest baseline, held-out seeds | Saving with 95 % CI above 0 in **9 of 9** traffic and incident conditions, 22–96 s (SUMO default 90 s signals) |
| Same, with signal timings measured from real cameras | Bar met in 8 of 9 conditions (7 of 9 on held-out seeds) |
| Trip duration, normal traffic (median; default signals, 180 trips pooled over 3 traffic levels) | No help 6.5 min · pre-emption 4.9 min · RETINA 4.8 min |
| Trip duration, usual road blocked (median; default signals, 60 trips, mid traffic) | No help 12.6 min · pre-emption 10.0 min · RETINA 5.0 min |
| RETINA vs pre-emption from 20 other start points, no incident (bar: faster on ≥ 90 % of trips) | **Not met**: a tie, faster on 48 / 52 / 62 % of trips at low / mid / high traffic |
| Chaining greens by the room between lights (E6) | **Not met**; the feature stays off |
| Extra delay for other traffic (bar: ≤ +5 s per vehicle) | **Not met** when an incident forces a detour; with partly calibrated traffic, not met in 8 of 9 conditions |
| Simulated traffic vs real counts (GEH < 5) | **Not met**: 1 of 6 edge-windows, 17 % (bar: ≥ 85 %) |

**Perception and map**

| Test | Result |
|---|---|
| Queue length per lane, P90 error vs hand counts (bar: ≤ 2 vehicles) | **Not met**: 3 / 2 / 4 / 3 on 153 hand-counted frames (best model: D-FINE-X fine-tuned on VisDrone) |
| D-FINE-X latency on NVIDIA Jetson Thor (Advantech MIC-743-AT), 1280×720, public weights, no TensorRT | 48–51 ms per frame |
| Camera-to-map fit, camera 1654 | Median error 0.5 m; worst two lines 2.95 and 3.15 m (leave-one-out) |
| Field camera (KMITL level crossing), lens correction | RMS 2.69 m → 0.99 m (in-sample) |
| Live digital twin at the field site, 7 Dec 2026 | ~15 of 19–20 vehicles shown; up to 15.3 observations/s from the Jetson Thor |

## The planner in short

Pre-emption turns a light green ~150 m before the ambulance. If 20 cars are queued in two lanes, they need
about 25 s to leave (2 s start-up + 20 ÷ (0.5 car/s × 2 lanes) + 3 s margin), but 150 m gives only ~15 s,
so the ambulance still meets the queue. The planner:

1. **Costs**: travel time per road from live speeds; at each light, 10 s plus the stopped cars ÷ 0.5 car/s per
   lane. Smoothed with a 30 s moving average. (`planner/planner/costs.py`)
2. **Time wave**: Dijkstra backwards from the hospital, so every road knows its seconds to the hospital.
   (`routes.py`)
3. **Alternatives**: penalty method: slow the best route's roads ×1.5 and search again; keep up to 3 routes that
   share ≤ 70 % and are ≤ 1.5× the best, plus the usual route. (`routes.py`)
4. **Early greens**: for each light in order, green start = arrival time − queue clearing time (at most 90 s early);
   any unavoidable delay pushes back the later lights; a green also starts early enough that the cars it releases
   don't fill the next road. (`schedule.py`)
5. **Choice**: each route is scored by its predicted arrival *with* the planned greens; the earliest wins.
   (`choose.py`)
6. **Control**: re-plan every second; yellow and 2 s all-red before each green; a green lasts at least 5 s and a
   hold at most 90 s; a green not needed for 30 s goes back to the cross street. (`planner/sim/controllers.py`)

## Quick start

Tested on Ubuntu 24.04 with Python 3.12 and an NVIDIA RTX 3060 Ti (8 GB).

```bash
conda env create -f environment.yml
conda activate retina

# planner: tests, then one simulated ambulance run
cd planner
pytest
python -m net.build --config config/huachiew_wide.yaml          # road network from OpenStreetMap (~3 s)
python -m sim.demand --config config/huachiew_wide.yaml --levels mid
python -m sim.run --config config/huachiew_wide.yaml --mode planner --level mid --seed 0   # ~1 min, prints the trip

# perception: tests, the example on a public photo (CUDA GPU), then the live service on your own video
cd ../perception
pytest
python scripts/example_photo.py                                 # writes data/example/bangkok.jpg, prints the lane states
RETINA_INGEST_HOST=127.0.0.1 RETINA_INGEST_TOKEN=<token> \
  python scripts/serve.py --src <video.mp4> --cam 1654 --model dfine_x   # posts lane states to a running server
```

Detector weights download from Hugging Face on first use. The server and roadside parts run in Docker; see
`server/SETUP.md` and `roadside/README.md`. Each folder's README lists its commands.

## Data and privacy

- **No footage, frames, labels or crops from the project's cameras are in this repository.** Under Thailand's
  PDPA they stay on the project's own machines. The tools here run on footage you supply. The one street photo
  (`perception/examples/bangkok.jpg`) is a public-domain picture from Wikimedia Commons.
- The privacy edge sends no pixels: only vehicle class, map position, lane and lane counts.
- Camera IDs, names and positions refer to public Bangkok traffic cameras.
- Any patient data in tests and examples is invented.
- The fine-tuned detector weights are not published; the base models are public (see below).

## Limitations

- **No field trial of the planner.** All planner results are from SUMO; the simulated traffic does not match
  real counts (GEH bar not met), and background traffic is concentrated on the main corridor.
- **The queue-counting gate was not met**, and the hand counts come from one annotator on one camera.
- **Single camera per site.** Multi-camera fusion is future work.
- In the simulation the planner reads queues directly from SUMO; camera errors were tested only as a simulated
  ablation.
- Route choice happens once, at departure. From other start points without an incident, RETINA only ties
  pre-emption (E3).

## Built with

[SUMO](https://eclipse.dev/sumo/) (EPL-2.0) · [OpenStreetMap](https://www.openstreetmap.org/copyright) data
(© OpenStreetMap contributors, ODbL) · [D-FINE](https://github.com/Peterande/D-FINE) and RT-DETRv2 via Hugging Face
Transformers · SAM 2.1 · [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) (fine-tuning) · YOLO11
([Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0, used by `roadside/` only) · OpenAI CLIP ·
FastAPI · MediaMTX · deck.gl · hls.js. Vendored files keep their own licences; see `THIRD_PARTY_NOTICES.md`.

## Licence

Code: [MIT](LICENSE). OpenStreetMap-derived data (road networks, OSM extracts, geometry files): ODbL, © OpenStreetMap
contributors. Vendored libraries and data keep their own licences: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

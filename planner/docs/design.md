# planner design (v1)

Ambulance route choice and traffic clearing (signals + LED signs) for RETINA, tested in SUMO on the Hua Chiew net.
Design fixed 2026-10-29. The net facts below were checked with sumolib.

## Context

The whiteboard's circled part: a **planner** that, assuming a "global map" (queue state at every junction), picks the
ambulance's route that is **easiest to clear** (not just shortest) and clears it **in advance**:
- turns the ambulance's approach **green early**, so queued cars drain before it arrives, **without** those cars
  blocking the next junction;
- **holds cross-street inflow**;
- turns on **LED signs** that tell cars to leave the ambulance's lane.

It also picks the **closest ambulance by travel time**.

Decisions (2026-10-29):
- **Network:** Hua Chiew group, using the real SUMO net already in `map`.
- **v1 scope:** route choice + clearing + closest ambulance.
- **Proof:** a SUMO A/B test.
- **LED signs:** modelled with a compliance rate.

In simulation, the "global map" is SUMO's true queue state (TraCI). Later, camera `lane_state` from the hub replaces
it at camera junctions.

## Facts checked on `map/sumo/groups/huachiew/huachiew.net.xml`

- **Network:** left-hand traffic, 1606 edges, 16 static traffic lights. Lane 0 is the curb lane; the highest index is
  the median lane.
- **Camera route:** 47 edges, 2555 m after the map-matched polyline's loop at Phan Fa is cut, 8 traffic lights,
  5 control points (M1, `planner/corridor.py`). The free-flow shortest path (2302 m) cuts
  through a 1-lane soi, and some OSM edges claim 100 km/h, so the cost needs speed caps and a 1-lane penalty.
- **Yen's k-shortest paths:** all near-copies (overlap 0.80–0.96), so candidates come from a penalty method.
- **Phan Fa:** one real junction modelled as 4 separate traffic lights 0–16 m apart, so nearby lights are merged
  into one control point.
- **Light ↔ road mapping:** light IDs differ from node IDs (`GS_…`), so routes map to lights through each
  connection's `tlid` / `linkIndex`.
- **Democracy Monument:** a roundabout with no traffic light, so only signs can help there.
- **Tools on hand:** SUMO 1.28, traci, sumolib, networkx and scipy, all in the `perception` env. No new
  dependencies.

## Algorithm

1. **Corridor model**
   - Controlled movements less than 60 m apart are merged into one **control point (CP)**.
   - The road between two CPs is a **link**, with storage = Σ length × lanes / 7.5 m.
   - **Ambulance lane:** the highest-index lane that leads on along the route, i.e. the median lane. Before a left
     turn it is lane 0.
2. **Signal state**
   - "Approach green": every movement from the ambulance's incoming road gets `G`; all others get `r`.
   - This also drains turning cars in front of the ambulance, and opposing right-turners (the crossing turn in
     left-hand traffic) are held.
   - Getting there: the program's yellow, then 2 s all-red. A cross-street green always runs at least 5 s.
3. **Schedule** (one forward pass; exact for these difference constraints, so no MILP is needed)
   - The ambulance reaches CP i at time `t_i`.
   - **Clearance time:** `C_i = 2 s + Q_i/s + 3 s`.
     - `Q_i` is the queue in the approach lanes plus queues on stretches without lights.
     - `s` is the saturation flow, measured in a baseline SUMO run.
   - **Green start:** `g_i = t_i − C_i`.
   - **Spillback rule:** `g_{i+1} ≤ g_i + tt_i + F_{i+1}/s`, where F is the free storage downstream. Cars released
     upstream force the next light to go green earlier.
   - **Hold cap 90 s:** if CP i would need more, it is infeasible. If `g_i` is already past, the ambulance is
     delayed by the difference, and that delay carries to every later CP.
4. **Route choice**
   - Candidates: penalty method (k=5; reused edges ×1.5 per round), speeds capped at 60 km/h, 1-lane edges ×2.
   - Score = ETA (incl. forced delay) + w × Σ hold-seconds × held cross lanes.
   - Hysteresis: switch routes only for a gain of more than 10 s. `w` is fixed before the experiment grid.
5. **LED signs**
   - **When:** on from (time the ambulance enters the edge − lead) until it leaves. Lead = clip(2 s × vehicles in the
     lane, 10, 60).
   - **Where:** only on edges with 2 or more lanes.
   - **Message:** "ชิดซ้าย / MOVE LEFT", or the opposite direction before a left turn.
   - **In SUMO:** each car rolls compliance once (p=0.6, seeded); compliers get `changeLane` away from the
     ambulance lane.
6. **Closest ambulance**
   - The same ETA model.
   - GPS snaps to every lane within 40 m, including the reverse direction, and the lowest ETA wins.
7. **Live loop (TraCI)**
   - Re-plan every 5 s and drive the lights with `setRedYellowGreenState`.
   - After the ambulance passes: yellow, then red, then back to the normal program on the cross-street phase.

## Repo layout

- **Location:** the `planner/` folder of the RETINA repo.
- **Conventions:** same as the sister folders:
  - a README with the commands;
  - `data/` gitignored;
  - the repo's shared conda env.
- **The net:** read from `../map`; map is never modified. If merging
  lights into CPs isn't enough, rebuild the net here from `huachiew.osm.xml` with
  `netconvert --tls.join --junctions.join`.

| Path | Purpose |
|---|---|
| `planner/corridor.py` | `build(net, edges) -> list[CP]`, link storage, `amb_lane(edge, next)` |
| `planner/signals.py` | `serve_state(...)`, `transition(cur, tgt, yellow, allred)` |
| `planner/routes.py` | `candidates(net, src, dst, k=5)`, `locate(net, x, y, r=40)` |
| `planner/schedule.py` | `schedule(cps, queues, t0, p) -> list[CPPlan]` |
| `planner/state.py` | `from_traci()` |
| `sim/demand.py` | background traffic via `randomTrips.py`: `data/demand/{level}_{seed}.rou.xml` |
| `sim/controllers.py` | `NoPreempt`, `Naive(x_m)`, `Planner` (shared transitions) + sign compliance |
| `sim/metrics.py`, `sim/run.py`, `sim/experiment.py` | monitors, one run → `data/runs/<id>/metrics.json`, grid → markdown table |
| `config/huachiew.yaml` | net path, start/goal, parameters |

**Hub link (M6):**
- **Input:** poll `GET /api/lanes`; records older than 10 s are ignored.
- **Output:** `POST /api/ingest` with `event: "plan"`. It carries:
  - route, ETA, alternatives;
  - per-CP arrive / green_start / hold_until / queue;
  - signs with on/off times.
- The hub already broadcasts any event, so no hub code change is needed for v1.

## Milestones (each with its check)

| | Milestone | Check |
|---|---|---|
| M0 | Repo skeleton, README, config | `pytest` passes; `sim.run --mode none` runs 300 s headless |
| M1 | Corridor model | Tests: camera route → expected CPs (Phan Fa merged); every CP has a route linkIndex |
| M2 | Demand, baselines (none, naive), metrics | `--no-amb` teleports < 1%; mid demand gives queues ≥ 10 at route CPs; naive ≤ none |
| M3 | Scheduler + planner on the fixed route (`planner_fixed`) | Toy schedule tests (cascade, infeasible → delay, monotone); beats naive on 5 seeds with no more spillback |
| M4 | LED signs | Occupancy of the ambulance lane on signed edges drops by ≥ 30% |
| M5 | Route choice + closest ambulance | A scripted jam on the main corridor → planner switches route; crafted case picks the lowest-ETA ambulance, not the nearest |
| M6 | Full grid, GUI demo, hub post | Pass bar met; the plan appears in the hub's `/api/latest` |

## Experiments and pass bar

```
python -m sim.demand --levels low,mid,high --seeds 0-9
python -m sim.run --mode {none,naive,planner,planner_fixed} --level mid --seed 3 [--gui] [--no-amb] [--bluelight]
python -m sim.experiment --levels low,mid,high --seeds 0-9 --naive-x 150
```

**Run setup:** 600 s warm-up; the ambulance departs at 900 s; the run ends 300 s after it arrives.

**Metrics:**
- ambulance trip time and number of stops;
- delay to other traffic (Σ timeLoss minus the same seed with no ambulance);
- spillback-seconds (link halting ≥ 0.9 × storage);
- junction-box-seconds;
- recovery time.

**Pass bar:**
- ambulance trip time **−30%** vs no preemption;
- spillback no worse than naive.

**Also reported:**
- `--bluelight` (the ambulance may pass red), so the gain isn't overstated;
- noisy queues at perception's real error level (P90 3–4, evening worse);
- `planner_fixed` vs `planner`, to separate the gain from route choice from the gain from clearing.

## Risks

- **Demand:** randomTrips on a cut-out network gives either empty roads or gridlock. Calibrate it against the queue
  lengths in the Hua Chiew camera recordings.
- **Traffic lights:** they are guessed from OSM, and Phan Fa is split into four. CP merging handles this, with
  netconvert joining as the fallback.
- **Stability and tuning:** re-plans may flap between routes, and `w` is arbitrary. Hysteresis handles the first;
  `w` is fixed before the grid.

## M2 probe: random demand (2026-10-29)

`randomTrips.py` (fringe factor 10, min 300 m, seed 0), 1200 s, teleport after 120 s; peak halting on the 5 route CP
approaches between 600 and 1200 s:

| demand (one trip every) | teleports | peak queue per CP |
|---|---|---|
| 2.0 s | 0 | 1 / 3 / 2 / 1 / 4 |
| 1.0 s | 32 | 1 / 14 / 4 / 4 / 6 |
| 0.5 s | 205 | 7 / 19 / 4 / 5 / 9 |
| 0.3 s | 700 | 8 / 26 / 7 / 8 / 14 |

- Teleports are "waited too long (yield)" deadlocks across the old-town grid; top lanes `24681047#4_3` (CP 1
  approach), `1289599129#0_1`, `626876097#5_1`.
- These don't fix it: `--tls.join` (20 m: 29 teleports at 1.0 s; 40 m: 146), trips weighted to wide fast roads
  (`--lanes --speed-exponent 3`: 68), `--time-to-impatience 30 --ignore-junction-blocker 15` (43).
- So random network-wide trips gridlock before CPs 0, 2, 3 and 4 see queues of 10. Next: corridor demand, i.e. flows
  along the route and its cross streets at each CP, calibrated to camera queue lengths, plus fixing the top deadlock
  junctions.


## M2 demand: corridor flows (2026-10-30)

`sim/demand.py` writes one file per level to `data/demand/<level>.rou.xml`:
- a through flow along the 47-edge camera route;
- 11 cross-street flows, one per non-route approach of each CP. Each goes straight through (200 m before, 300 m
  after). CP 4 has none, because its side approach merges and has no straight exit.
- Arrivals are exponential, so `sumo --seed` varies them.
- Cross rates are per lane that continues straight, capped by the narrowest edge before the CP. One flow enters
  Phan Fa from a 2-lane stub, and was first rated as 6 lanes, which left an entry backlog of about 80 cars.

Results: 1200 s, teleport after 120 s, seeds 0 and 1. The queue is the peak halting count on the link before each CP,
between 600 and 1200 s.

| level | route veh/h | cross veh/h per lane | teleports | entry backlog at 1200 s | peak queue per CP |
|---|---|---|---|---|---|
| low | 400 | 150 | 0.1–0.2% | 0 | 6–11 / 12–13 / 8–10 / 9–12 / 2–3 |
| mid | 600 | 250 | 0.2% | 0–1 | 12–13 / 34–35 / 11–12 / 22–24 / 8–9 |
| high | 700 | 300 | 0.0–0.4% | 0 | 12–13 / 43–50 / 11–36 / 11–16 / 5–8 |

- The route carries at most ~770 veh/h. At Phan Fa (CP 1), only lane 3 of the six on `24681047#4` continues along
  the route (an OSM lane guess), and it gets ~43% green.
  - At 750 veh/h the queue reached back to the entry, and the ambulance was inserted behind about 160 waiting cars.
    So **high** stays at 700 veh/h; **mid** is the main test level.
- Most teleports left are collisions at insertion on the first edge. `departSpeed="avg"` cut them from 19 per run
  to a few.
- Not calibrated to camera queues yet: no Hua Chiew camera has lane counts. CP 4 stays under 10 at mid because it has
  no cross flow.

## M2 baselines (2026-10-30)

`python -m sim.experiment --modes none,naive --levels low,mid,high --seeds 0-4`

- The ambulance (vClass emergency, no blue-light rules) departs at 900 s on the camera route. The run ends 300 s
  after it arrives, or at 2400 s.
- **naive** turns each CP's approach green when the ambulance is 150 m before its first stop line. It uses the
  program's yellow, then 2 s all-red, and never cuts a green shorter than 5 s. Once the ambulance passes the CP's
  last light, the light goes back to its program at the cross phase.
- **Spillback-seconds:** per link after a CP, the seconds in which a halted car is within 7.5 m of the link's start.
  Link storage over all lanes was dropped as the test, because traffic uses only the lanes that continue along the
  route, so total storage is never reached.
- **Junction-box:** vehicle-seconds halted on the internal lanes of the CP junctions.

Medians of 5 seeds:

| level | mode | ambulance trip | stops | spillback-s | junction-box veh-s | others' time loss |
|---|---|---|---|---|---|---|
| empty road | none / naive | 281 / 251 s | 2 / 0 | | | |
| low | none | 405 s | 6 | 0 | 445 | 62,640 s |
| low | naive | 348 s | 3 | 0 | 169 | 60,417 s |
| mid | none | 584 s | 10 | 1 | 2,217 | 166,138 s |
| mid | naive | 529 s | 10 | 1 | 1,444 | 174,133 s |
| high | none | 1,013 s | 30 | 5 | 4,759 | 353,836 s |
| high | naive | 802 s | 20 | 10 | 3,600 | 307,173 s |

M2 checks:
- **`--no-amb` teleports, seed 0:** low 0.13%, mid 0.21%, high 1.01%. High is over 1% only because the no-ambulance
  run lasts the full 2400 s.
- **Queues of 10 or more:** at 4 of the 5 CPs at mid. CP 4 reaches 8–9.
- **naive ≤ none:** holds at every level (mid −9%, high −21%).

Where the ambulance loses time (mid, seed 0):
- With no preemption it is halted 313 s, mostly in the one-lane queue before Phan Fa (`24681047#0/#3/#4`, lane 3).
- Naive cuts the halted time to 86 s. The trip is still 567 s, because the ambulance crawls through a queue of
  30 or more cars that starts draining only 150 m ahead of it.
- That queue is what the planner's early green is for. The pass bar at mid (−30% vs none) is ≤ 409 s.

## M3: scheduler and planner_fixed (2026-10-30)

**Route fix first.** The camera polyline wiggled near `32111769#5`, and the map-matching turned it into a detour.
- The detour went into a 17 m side stub, U-turned and came back (`-899117781#2`, `899117781#2`). Every car on the
  route did this.
- `route_from_shape` now cuts any detour that returns to the same junction, when a direct connection exists.
- The route is now 45 edges and 2522 m, with CPs at 419 / 985 / 1349 / 1550 / 2442 m.
- The demand levels stay the same: Phan Fa still caps the route at about 800 veh/h (a probe at 800–1200 veh/h gave
  CP 1 queues of 51–124).
- The M2 tables above came before this fix. Baselines after it are below.

**`planner/schedule.py`:** the forward pass from the Algorithm section, plus `green_since`. A CP that is already
green keeps its real green start in every re-plan.
- Without `green_since`, every re-plan recomputed a served CP's green as "now". So the spillback bound for the next
  CP slid forward forever and never fired.
- One mid run held CP 2 green for 290 s while CP 3 stayed red, and filled the 1-lane link between them.

**`planner/state.py`** (from TraCI), per CP:
- **Queue:** every car ahead of the ambulance on the route lanes, moving or not. Counting only cars under 2 m/s
  gave 378 s at mid, against 354 s.
- **Free storage:** on the link before the CP.
- **Discharge rate:** 0.5 veh/s per route lane.
- **Travel time:** length ÷ min(limit, 60 km/h) × 1.25. The empty-road trip is 251 s, against 196 s at the limits.
- **Route lanes:** worked out backwards from the goal. Through edges shorter than 30 m (no room to change lanes), a
  lane must connect to a lane that leads on.
  - At Phan Fa, 4 lanes enter but only 1 reaches the 2-lane section beyond, so the discharge rate is 0.5 veh/s, not
    2.
  - This took mid from 354 s to 328 s.

**`PlannerFixed`** (`sim/controllers.py`):
- Re-plans every 1 s.
- Starts a CP's switch when the scheduled green start, minus its yellow and 2 s all-red, has come.
- Hands each light back to its program at the cross phase once the ambulance has passed the CP's last light (as
  naive does).

**Results:** `python -m sim.experiment --modes none,naive,planner_fixed --levels low,mid,high --seeds 0-4`. Medians;
empty road: none 281 s, naive and planner_fixed 239 s.

| level | mode | ambulance trip | vs none | stops | spillback-s (total of 5) | junction-box veh-s | others' time loss |
|---|---|---|---|---|---|---|---|
| low | none | 376 s | | 4 | 0 | 382 | 55,740 s |
| low | naive | 305 s | −19% | 2 | 0 | 509 | 54,463 s |
| low | planner_fixed | 277 s | −26% | 0 | 0 | 121 | 52,533 s |
| mid | none | 499 s | | 7 | 98 | 2,219 | 150,172 s |
| mid | naive | 434 s | −13% | 4 | 8 | 2,137 | 146,926 s |
| mid | planner_fixed | **328 s** | **−34%** | 1 | 2 | 962 | 127,128 s |
| high | none | 592 s | | 11 | 50 | 3,390 | 227,949 s |
| high | naive | 534 s | −10% | 6 | 80 | 2,402 | 224,361 s |
| high | planner_fixed | 373 s | −37% | 3 | 17 | 1,349 | 194,110 s |

M3 checks:
- **Beats naive on every seed at every level.**
  - mid: 325 / 355 / 358 / 328 / 317 s, against naive 437 / 451 / 402 / 434 / 378 s.
- **Spillback no worse than naive:**
  - mid: 1 / 0 / 1 / 0 / 0 s, against naive 0 / 5 / 1 / 2 / 0 s. Seed 0 is 1 s against 0 s; the 5-seed total is
    2 s against 8 s.
  - high: 17 s in total, against 80 s.
- **Pass bar −30% at mid:** met (−34%).
- **Others' time loss:** lower than both baselines. Teleports stay under 1% (high: 0.76%).

**Not yet tested:**
- noisy queues (perception P90 3–4);
- `--bluelight`;
- 10 seeds.

## Wide net for route choice (A1, 2026-11-03)
The demo now searches routes outward from the hospital (decided 2026-11-03), so the corridor net
(route + 250 m, from map) is too narrow. `python -m net.build` builds `data/net/huachiew_wide.net.xml` from the
committed Overpass snapshot `net/huachiew_wide.osm.xml.gz` (2026-11-03, lat 13.741-13.766, lon 100.485-100.526,
© OpenStreetMap contributors, ODbL) with map's netconvert options plus `--remove-edges.by-type` for service,
footway and other non-car ways. Config: `config/huachiew_wide.yaml` (start/goal in lat/lon, runs and demand under
`data/wide/`); the narrow config gives byte-identical metrics as before.

| | narrow (map) | wide |
|---|---|---|
| nodes / edges / tls | 808 / 1606 / 16 | 1820 / 3596 / 38 |
| corridor | 45 edges, 2521.7 m, 5 CPs | 46 edges, 2516.6 m, 5 CPs (same tls) |
| amb trip mid seed 0: none / naive / planner_fixed | 499 / 437 / 325 s | 491 / 434 / 319 s |
| 1768 detections snapped (2026-10-19 09:00) | 123,288 | 123,271 |

Open: 22 of the 38 tls are new and partly guessed (`--tls.guess-signals`); one-way and turn restrictions on the
detours are unchecked (no turn-restriction relations were imported); edges past the bbox end as dead-end stubs; no
background demand yet (A3), so detours are empty.

## Travel-time wave and alternatives (A2, 2026-11-03)
`planner/costs.py`: `Costs.static(net)` (free time = length / min(speed, 60 km/h) x 1.25, x2 on 1-lane edges; 10 s
per signalised turn) and `Costs.from_traci` (edge time = max(free, length / mean speed), turn = 10 s + halting cars on
the lanes into that turn / (0.5 veh/s x lanes), EMA over 30 s; TraCI subscriptions, about 5 ms per call on the wide
net after a 1.5 s first call). `planner/routes.py`: `wave()` is a reverse edge-based Dijkstra from the goal edge
(passenger connections, no U-turns; T(goal) = tt/2), `path()`, `candidates()` (penalty x1.5, overlap <= 0.7 of the
shorter route, eta <= 1.5 x best, extras such as the corridor always shown), `shortest_distance()`.
`planner/choose.py`: `score()` (schedule() on a route with live tt) and `choose()` (switch only for > 10 s).
`RouteView(edges, cps, tt=None)`.

Static costs on the wide net, bridge to Hua Chiew (`python -m scripts.wave_demo`; wave 3.4 ms, 2592 edges settled):

| route | free eta | length | via | corridor overlap |
|---|---|---|---|---|
| 1 | 301 s | 2233 m | Ratchadamnoen Klang > Atsadang > Bamrung Mueang | 25% |
| 2 | 327 s | 2298 m | corridor to Ratchadamnoen Nok, then Damrong Rak > Boriphat > Chakkraphatdi Phong | 79% |
| 3 | 356 s | 2984 m | Atsadang > Charoen Krung > Worachak > Bamrung Mueang | 22% |
| corridor | 368 s | 2517 m | Democracy Monument > Ratchadamnoen Nok > Nakhon Sawan > Chakkraphatdi Phong | 100% |
| shortest distance | 431 s | 2152 m | Atsadang > Tanao > Dinso (973 m of 1-lane streets) | 26% |

The camera corridor was chosen for camera coverage, not speed: on empty roads Bamrung Mueang is 67 s faster. So the
demo's "incident makes a detour win" needs the incident on Bamrung Mueang (A3), or the story says the wave finds
Bamrung Mueang over the obvious Ratchadamnoen route. Unchecked: one-way and turn restrictions on route 1 (no OSM
turn-restriction relations imported).

## Background demand, incident and route-choice modes (A3, 2026-11-03)
**Background** (`sim/demand.py`, wide config only; the narrow demand files are byte-identical to before): random trips
(`randomTrips.py`, seed 1, min 600 m, validated by duarouter) whose origin and destination weights are length x lanes
on primary/secondary/tertiary edges and their `_link`s, zero elsewhere, merged with the corridor and cross flows. One
trip every 8 s (low), 5 s (mid), 5 s (high); the trip list is fixed per level, `sumo --seed` varies the rest. First try
was 1.8-4 s: mid 2.5 s gave 1.1-1.8% teleports and an ambulance trip of 831-1454 s; high 3.5 s gave 1.4% and 4.5 s 1.1%.
Evidence, `--mode none` with the ambulance (seeds 0-2; mean halting cars on the 5 links before the CPs, 600-900 s):

| level | background | teleports | stuck >= 900 s at the end | queues at CP 1-5 | same without background |
|---|---|---|---|---|---|
| low | 8 s | 0.06-0.12% | 0% | 1.4 / 2.0 / 0.4 / 1.7 / 0.7 | 1.0 / 2.1 / 0.6 / 1.6 / 0.8 (seed 0) |
| mid | 5 s | 0.27-0.64% | 0.1% | 2.2 / 17.0 / 1.9 / 8.7 / 2.1 | 2.1 / 8.0 / 0.6 / 8.3 / 3.2 |
| high | 5 s | 0.44-0.91% | 0.9% | 3.2 / 18.7 / 1.1 / 7.5 / 2.0 | 2.2 / 10.0 / 2.8 / 11.5 / 2.0 (seed 0) |

The CP 1 (Phan Fa) queue doubles; the others stay within a few cars. "Still running at the end" is 10-13% of those
inserted even without background (6-9%), because a run stops 300 s after the ambulance arrives with traffic in flight,
so the gridlock test uses vehicles in the net for 900 s or more (at most 1.5%). Mid with the ambulance: none
500 s median (464-591) against 491-571 s before.

**`--incident none|route1|corridor|<edge ids>`** (`sim/incident.py`): from 700 s for 900 s every lane of the edges has
max speed 1 m/s. `route1`: a 312 m stretch of Bamrung Mueang (7 edges, `975270198` ... `1466727397#0`) in the middle of
the static-cost best route; `corridor`: 307 m of Ratchadamnoen Klang and the Democracy Monument roundabout between CP 0
and CP 1 (`351091866#0`, `1025536242#0/#1`, `24681046`). metrics.json gets `incident` (edges, length, start/end, lat/lon
of the midpoint).

**Modes:** `shortest` (shortest-distance route, no clearing), `planner_noclear` and `planner`. The last two keep
`Costs.from_traci` updated every 5 s from the start (EMA warm), and at 899 s run `planner.choose.pick_route`: the best 3
penalty routes plus the corridor, each scored by the clearing planner's predicted arrival on live costs; the lowest wins.
The route is set once, at departure (no re-routing during the trip). `planner` then runs PlannerFixed with the chosen
route's CPs, stop lines and RouteView (no CP: no clearing). metrics.json: `route` and `candidates` (edge ids, length,
via street names, overlap with the corridor, live ETA, predicted ETA from departure). The Monitor is built at departure on
the chosen route, so its `recovery_s` baseline is one sample; teleports before departure are carried over.
`python -m sim.grid` runs modes x levels x incidents x seeds.

Mid, seeds 0-4 (`--incident corridor`: seeds 0-2), median ambulance trip in s (min-max); route 1 = Ratchadamnoen Klang >
Atsadang > Bamrung Mueang:

| incident | none | planner_fixed | shortest | planner_noclear | planner (route chosen) |
|---|---|---|---|---|---|
| none | 500 (464-591) | 380 (343-405) | 288 (287-299) | 380 (288-382) | **256** (236-267), route 1 x5 |
| route1 | 750 (407-838) | 390 (338-453) | 667 (651-743) | 840 (570-1011) | 357 (271-482), 2304 m via Nok / Damrong Rak x4 |
| corridor | 1108 (951-1271) | 1009 (796-1081) | 288 (286-295) | 379 (287-380) | **256** (235-266), route 1 x3 |

- ETA error |predicted - real| / real, median: planner 2% (none), 15% (route1), 1% (corridor); planner_noclear 31-64%,
  because the prediction assumes clearing.
- Without an incident planner beats planner_fixed on every seed (-33%). With the corridor incident it leaves the corridor
  (live ETA 799 s) and takes route 1. With the route1 incident it avoids Bamrung Mueang but wins on 3 of 5 seeds only
  (median 357 against 390 s): the alternatives go through Phan Fa / Democracy Monument, whose queues the clearing has to
  work through, and the prediction misses by 15%. `planner_noclear` takes the same route and loses 840 s there.
- `shortest` (Atsadang > Tanao > Dinso) is fast on empty-ish roads (288 s) but drives straight into the route1 incident
  (667 s). Other routes get clearing from the planner for free, which is the point of `planner` over `shortest`.
- Teleports: planner_fixed 0.9-1.1% (route1) and 3.1% (corridor incident, the jam backs up into the cross streets that
  it holds red); other modes under 0.5%.
- The route 1 and route 2 numbers are the A2 wave's; the wide net's new lights are partly guessed (A1), so the absolute
  times are not calibrated.

Next: re-route during the trip (choose again with hysteresis `choose()` as the incident appears), the visual layer for
the incident marker and the chosen route.

## Visual outputs: wave and route docs, offline video (A4, 2026-11-03)
`planner/explored.py`: `explored_doc` (the hub's explored-wave document: edges with t_s <= 1.2 x the chosen route's ETA, sorted, at most 3000,
5 decimals, lines simplified by 2 m, then 4, 8, 16 m, until under 295 kB) and `routes_doc` (chosen + at most 2 alternatives
by ETA, polylines [lat, lon], `via` = the street with the most length outside the chosen route, incident marker).
In `--mode planner|planner_noclear`, `sim.run` computes the wave on the same live costs as the choice, at departure, and
writes `explored.json`, `routes.json`, `trace.json` (ambulance each second), `signals.json` (CP lat/lon, serve, green and
restore times) next to metrics.json; other modes and the simulation itself are unchanged. The wave is cut at 1.2 x the
chosen route's *live* ETA (same costs as the wave); routes.json shows the *predicted* ETA with clearing (planner/corridor
seed 0: wave 316 s to the start, route 263 s). `python -m sim.render --run <run dir> --out <mp4>` draws the 1280x720
video (wave 6 s, routes 3 s, ambulance at 10x) with OpenCV + ffmpeg, and a still of the routes. Mid, seed 0, corridor
incident: explored.json 2701 edges, 186 kB; video 34 s, 0.9 MB. Without RETINA = the `none` run of the same incident.

## Demo outputs and video (A4, 2026-11-03)
Choosing modes write, next to metrics.json: `explored.json` (the wave in the hub's explored-wave shape, `planner/explored.py`:
edges with t_s <= 1.2 x the chosen route's live ETA, at most 3000, 5 decimals; 2701 edges, 186 kB for
planner/mid/0/corridor), `routes.json` (chosen route, at most 2 alternatives, incidents; polylines in lat/lon),
`trace.json` (ambulance every second) and `signals.json` (green events per CP). The wave's t_s are travel times on
live costs without clearing, so `t_max_s` can exceed the chosen route's `eta_s` (which includes clearing).
`python -m sim.render --run data/wide/runs/<id> --out data/wide/video/<id>.mp4` draws a 1280x720 video without a GUI:
the wave growing from Hua Chiew, the top-3 routes with ETAs and the incident, then the ambulance at 10x with greens
(about 34 s). planner/mid/0 with the corridor incident: 235 s against 1271 s for `none`. `sim/playback.py --wave`
(sumo-gui) is not done: playback still runs the narrow net with planner_fixed.

## A5 experiment grid against the M5 bar (2026-11-03)
`python -m sim.grid --config config/huachiew_wide.yaml --modes none,naive,planner_fixed,shortest,planner_noclear,planner
--levels low,mid,high --incidents none,corridor,route1 --seeds 0-9 --jobs 12`: 540 runs, about 40 min on 16 cores (12 jobs); report
`data/wide/reports/grid_2026-11-03.md`. Median ambulance trip (s), 10 seeds:

| incident | level | none | naive | planner_fixed | shortest | planner_noclear | planner |
|---|---|---|---|---|---|---|---|
| none | low | 390.5 | 326 | 293.5 | 289.5 | 375 | **257** |
| none | mid | 526 | 487.5 | 377 | 288 | 376 | **255.5** |
| none | high | 918 (8/10 arrived) | 802.5 | 453.5 | 292 | 376 | **258** |
| corridor | low | 844 | 838.5 | 837 | 288.5 | 375 | **256** |
| corridor | mid | 951 (9/10) | 1014.5 | 806 | 287 | 374 | **255** |
| corridor | high | 844 (4/10) | 1062 (8/10) | 867.5 | 289 | 379 | **257** |
| route1 | low | 384.5 | 331 | 291 | 735 | 377 | **267** |
| route1 | mid | 742 | 570 | 383 | 666.5 | 841 | **327** |
| route1 | high | 983 | 736.5 | 451 | 672 | 467 | **364** |

**M5 bar: pass on every point.**
- Corridor blocked: the planner leaves the corridor on 10/10 seeds at every level; median 0.30-0.32 × planner_fixed (bar ≤ 0.8).
- No incident: planner ≤ 0.89 × the better of planner_fixed and shortest at every level (bar ≤ 1.05).
- Spillback: 0 s for the planner in every cell (naive 0-305 s).
- ETA error (predicted vs realized, median): 4.5-10.5 % (bar ≤ 15 %); planner_noclear 30 % because its prediction assumes the
  greens it doesn't get.

**Caveat for the report:** background demand runs on primary/secondary/tertiary roads only (A3), so the side streets
`shortest` uses (ตรอกสาเก, ถนนตะนาว) are nearly empty and it stays at about 288 s whatever the level. Real side streets
have parked cars and turning traffic; say so rather than claim `shortest` is a strong baseline. Its weakness shows
when its route is blocked (route1: 666-735 s).

## Camera calibration from Street View (2026-11-01)

**Why.** The first calibration drafts of 2026-10-30 were far off. 1768 was then calibrated by hand (16 point
pairs, `calib/1768.yaml`, the reference), and a blind test calibrated 1768 from Street View without seeing the
reference, scored by the difference from its lanes.

**Tools** (commands in `README.md`):
- `cams/render.py`: check images (clean plate, heatmap, lanes, satellite grid, bird's-eye overlay, corner candidates).
- `cams/streetview.py`: the official Static API; key in `data/google_maps.key`; cache `data/streetview/<cam>/`, at
  most 200 images per camera, to be deleted within 30 days.
- `cams/calib_eval.py`: scoring against a reference.

**Smoke test on 1506.**
- 51 panos within 60 m.
- 11 of them are user photo spheres, one dated 1970. The tool now marks them, and bearings are not taken from
  them.
- The lane overlay meets the road's vanishing point at about 103°.

**Blind test on 1768.**
- **Input:** 51 Street View images and the camera frames only; 11 point pairs. The reference, the review UI and the
  scorer were not used while calibrating.
- **Frozen answer:** sha256 52217f03….
- **Gate**, fixed before scoring from the noise floor of the reference's own points (40 split-half refits: lane 4.16 px,
  ground median 1.61 m, P90 4.01 m, same lane 0.788):
  - lane ≤ 6.24 px;
  - ground median ≤ 2.42 m and P90 ≤ 6.02 m;
  - same lane ≥ 0.80.

| calibration | lane px median | ground median | ground P90 | same lane | 0–30 m | 30–60 m | 60–100 m |
|---|---|---|---|---|---|---|---|
| old draft | 8.99 | 3.70 m | 10.35 m | 0.64 | 2.21 m | 3.32 m | 9.53 m |
| blind, Street View | 17.73 | 4.88 m | 23.03 m | 0.39 | 3.17 m | 3.29 m | 21.24 m |

**Result:** fails all four bars, and worse than the old draft.

**Where it fails** (each calibration applied to the other's points):
- **Far field.** The blind calibration placed no point beyond about 38 m from the BMA pin; the reference has 4 points at 70–94 m on the
  far-left road. Stretched that far, the homography is off by 11–48 m there.
- **Near field** (bottom of the frame, 12–22 m). There is a steady 4–7 m north–south disagreement. The blind calibration
  matched the red crosswalk paint, which does not line up with the satellite (the crossing was likely repainted after
  the photo).
- **Mid field** (28–43 m) agrees within 0.8–2.5 m. Both picked the same pixels for 2 points.

**What Street View added:**
- **The pole:** the signal mast on the SW corner, PTZ dome about 11 m up. A Feb 2024 box camera at 5.8 m was ruled out
  by the frame geometry.
- **The heading:** about 83°.
- **Road identity.**
- **Not** the far field or the repainted near-field paint.

**Next, if this route is kept:**
- require points out to the end of the traffic zone, or limit `sync` to the points' hull;
- prefer kerbs and islands over paint when the satellite and frames differ in date.

1768 has the most paint of the 8 cameras, so bare (1506) or treed (1439) junctions would be harder. The reviewed
`calib/1768.yaml` stays as is; the blind answer is kept locally in `data/calib_blind/` and not committed.

### Pose pre-fill of the other cameras (2026-11-01)
The same Street View method, extended to deliver a camera `pose` for the review UI's sliders, pre-filled
`calib/<id>.yaml` for the other cameras, still `reviewed: false`. None of them is used: on 2026-11-03 only 1768 and
1654 were kept, because calibrating every camera by hand cost too much.

| camera | pose from | ground points | confidence |
|---|---|---|---|
| 1159 | pole from 4 Google panos (±1.5 m); heading, tilt, height and zoom fitted to 6 measured constraints (post, mast-arm heads, plaza kerb, two landmark tops) | 3 measured + 10 projected through the pose | moderate: probably within ~3 m mid-range |
| 1650 | by hand from the two kerb lines; the camera is ~16 m from the only CCTV pole in the 2020–2024 panos (moved after 2024?) | 10 kerb-line snaps | low-moderate; far junction too far out (tilt ~22–23°, not 25°) |
| 1506 | unfinished: stopped after finding a pole and 7 points; heading, tilt, height and zoom then fitted with the camera held at that pole | 7 measured; residuals 1.3–3.3 m, worst at the frame edges | low |
| 1782 (2026-11-02) | camera held at the NW-corner pole (2 panos, ±2 m); heading, tilt and zoom fitted | 4, all ~25 m away; 1.1–2.5 m | fair; near field has no points |
| 1039 (2026-11-02) | pole at the NW corner from 3 panos (miss < 0.3 m, 9.2 m); pose fitted near it | 7; near < 0.1 m, far bridge end 4–7 m (hump, lens) | medium |
| 1589 (2026-11-02) | camera not seen in Street View; pin on the south kerb from the fit | 4; 0.4–2.2 m | low-medium |
| 1439 (2026-11-02) | **not applied**: the frames show a one-way 3-lane road seen from ~8.5 m, while BMA's site (Bamrung Mueang at Soi Maen Si 2) is two-way with a 3 m CCTV pole | – | the camera is probably elsewhere; **dropped** 2026-11-02 (location unknown), kept off the traffic map |

**Lessons:**
- Where the satellite is dark or treed (1159), or the junction bare (1506), there are too few ground features. Two
  things worked better there: landmark tops with known heights, and the Street View pole held fixed.
- Points that only lie on a line (kerb snaps), or that are projections of the pose, make `--fit-pose` and the UI's
  "Fit pose to points" degenerate: the pixel aspect runs to its bound. Fit fewer parameters instead (the camera
  position held at the pole, roll 0, aspect 1).
- 1782, 1039, 1589 and 1439 were done on 2026-11-02 with the lessons above applied.
- Street View: 93 + 153 new images (all cached, under `data/streetview/`, to be deleted by 2026-12-01).

## Hub daemon (2026-11-03)
`planner/hub_daemon.py` replaces the hub's straight-line `stub_planner.py`. It polls `GET /api/plans?state=pending`
every second and answers each row with the fastest of up to 3 routes on static free-flow costs (`answer`, pure), then
`PUT /api/plans/{id}` and `PUT /api/plans/{id}/explored`. Start and goal are snapped to edges within 100 m; of the
edges within 15 m of the nearest, the pair with the shortest travel time is used (the nearest start edge alone gave
543 s instead of 301 s at the bridge). No edge in range, or no position, gives `no_route`. Steps are one per change of
street name (turn from the bearing change, 30 deg). `baseline_eta_s` equals `eta_s` and `actions` is empty until
clearing and live costs are wired in. Standard library HTTP only; the token goes in the header and is never printed.

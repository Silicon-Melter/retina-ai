# RETINA results

This page holds every measured result behind the project's claims: the question, the setup, the pass bar, the
number and the verdict. The bars of E1–E6 and of the perception gate were written down before the runs and were not
moved afterwards. Failed bars are stated as failed.

**All planner results come from simulation.** RETINA has never controlled a real traffic light.

## Terms

| Term | Meaning |
|---|---|
| SUMO | The open-source traffic simulator used for every planner test (version 1.28), driven step by step. The simulated ambulance cannot pass a red light or push through traffic. |
| Control point (CP) | A traffic light, or several lights less than 60 m apart, that the planner controls as one unit. |
| Pre-emption (`naive`) | Today's commercial approach: a light turns green when the ambulance is within 150 m. |
| No help (`none`) | The ambulance takes the usual route and gets no help at signals. |
| Early green | RETINA's clearing: each light on the route turns green early enough that its queue has left before the ambulance arrives. |
| Other baselines | `shortest` (shortest-distance route), `planner_noclear` (RETINA's route choice, no early greens), `planner_fixed` (RETINA's early greens on the usual route only). |
| Cell | One combination of traffic level (low / mid / high) and incident (none / usual route blocked (`route1`) / corridor blocked). |
| Paired runs, seed | A seed fixes the random traffic. Every mode runs on the same seeds, so each comparison is between the same traffic with and without RETINA. |
| Held-out seeds | Seeds never used while the method was built or fixed. A result on them is the honest test. |
| Saving | Baseline trip time minus RETINA trip time, per paired run; reported as the median with a bootstrap 95 % confidence interval (CI, 10,000 resamples). |
| Strongest baseline | In each cell, the baseline that comes closest to RETINA. |
| Censored | The ambulance did not arrive before the run ended. E1 counts such a trip as 1500 s; E3 counts it as the run end (2400 s) minus the departure time. |
| Other traffic | Extra time lost per vehicle (SUMO `timeLoss`) compared with `none`, for vehicles departing in a fixed window around the ambulance's trip. |
| GEH | The standard statistic for comparing simulated with counted traffic flows: GEH = √(2(M − C)² / (M + C)) on hourly flows, M simulated, C counted. GEH < 5 is the usual acceptance level. |
| P90 | 90th percentile: 90 % of the errors are at or below this value. |

## Simulation setup (all planner tests from E1 on)

- **Network:** built from OpenStreetMap around a hospital in central Bangkok (`planner/config/huachiew_wide.yaml`):
  3,596 roads, 38 traffic lights. The usual ambulance route is 2.5 km long with 5 control points.
- **Traffic:** three levels (400 / 600 / 700 vehicles per hour along the route), cross flows at each junction and
  random background trips. Vehicle mix 70 % cars, 26 % motorcycles, 3 % trucks, 1 % buses (from hand-drawn boxes on
  one Bangkok camera).
- **Protocol:** 600 s warm-up; the ambulance departs at 900 s; runs end at 2400 s. Statistics: median paired saving
  with bootstrap 95 % CI, Wilcoxon signed-rank test, wins per seed. Scorers: `planner/sim/paired.py`,
  `planner/sim/e3.py`, `planner/sim/e6.py`.
- **Three signal and traffic setups:**
  1. *Default signals:* SUMO's default 90 s two-phase plan at all 38 lights (`huachiew_wide.yaml`).
  2. *Measured signals:* cycle lengths measured from archive video at three junctions (E4) replace the defaults there
     (`huachiew_wide_real.yaml`); the other lights keep 90 s.
  3. *Partly calibrated traffic:* measured signals plus demand and lanes fitted to archive counts
     (`huachiew_wide_calib.yaml`). Its own count test failed (E4), so read it as "SUMO with real signals and partly
     calibrated traffic", not as calibrated to reality.

## Planner results

### M3: early greens alone, before route choice (2026-10-30)

- **Question:** do early greens on a fixed route cut the ambulance's trip?
- **Setup:** an earlier, narrow corridor network (45 road segments, 2,522 m, 8 lights in 5 control points); seeds 0–4
  (n = 5 per mode and level); medians.
- **Bar:** trip at least 30 % shorter than `none` at mid traffic.

| Traffic | `none` | `naive` (pre-emption) | `planner_fixed` (early greens) |
|---|---|---|---|
| low | 376 s | 305 s (−19 %) | 277 s (−26 %) |
| mid | 499 s | 434 s (−13 %) | **328 s (−34 %)** |
| high | 592 s | 534 s (−10 %) | 373 s (−37 %) |

- **Verdict: met** (−34 % at mid). A milestone check on 5 seeds, not the controlled experiment.

### A5 / M5: route choice (2026-11-03)

- **Question:** does the planner leave a blocked route, and is it no slower than the alternatives when nothing is
  blocked?
- **Setup:** the wide network above, default signals, 540 runs (6 modes × 3 levels × 3 incidents × 10 seeds).
- **Bar:** with the corridor blocked, leave it on ≥ 9 of 10 seeds with a median trip ≤ 0.8 × `planner_fixed`; without
  an incident, ≤ 1.05 × the better of `planner_fixed` and `shortest` at every level; spillback no worse than `naive`;
  median ETA error ≤ 15 %.
- **Result:** corridor blocked: planner 255–257 s vs `planner_fixed` 806–868 s, 10 of 10 seeds leave the corridor.
  No incident: planner 255–258 s vs the best other mode 288–292 s. Spillback 0. ETA error 4.5–10.5 %.
- **Verdict: met.** Caveat: in this version the side streets carried no background traffic.

### E1: full planner vs every baseline (2026-11-24 to 2026-11-28)

- **Question:** is the full planner (route choice + early greens) faster than every baseline in every cell, and what
  does it cost other traffic?
- **Setup:** 6 modes × 3 levels × 3 incidents × 30 seeds = 1,620 runs per seed set. A controller fix (v2) was made on
  seeds 0–29 and then tested on **held-out seeds 30–59**.
- **Bars:** (a) ambulance: saving vs the strongest baseline > 0 with the 95 % CI above 0 in every one of the 9 cells;
  (b) other traffic: at most +5 s per vehicle vs `none`.

| Setup | Ambulance bar (cells passed) | Other-traffic bar |
|---|---|---|
| Default 90 s signals, seeds 0–29 | 9 of 9 | fails on `route1` (+8.0 / +23.6 / +6.7 s/veh at low / mid / high) |
| Default 90 s signals, held-out seeds 30–59 | **9 of 9**, by 22–96 s vs the strongest baseline | **fails on `route1`** (+6.4 / +23.0 / +11.5 s/veh); no incident and corridor ≤ +1.2 |
| Measured signals, seeds 0–29 / held-out | 8 of 9 / 7 of 9 | fails on `route1` (+7 / +27 / +5; held-out +5 / +48 / +26) |
| Partly calibrated traffic, seeds 0–29 / held-out | 7 of 9 / 7 of 9 | **fails in 8 of 9 cells** (+8 to +66 s/veh); only no incident, low passes |

- On held-out seeds with default signals, the planner saves 120–1,007 s (29–78 %) vs `none` and 60–962 s (18–78 %) vs
  `naive`.
- With measured signals, the failing cells are `route1` mid (vs `naive`: 94 s [−36, 229]; held-out 18 s [−290, 122])
  and `route1` high on held-out seeds (vs `shortest`: 234 s [−398, 386]). Long real red phases (3–7 min) make a
  detour costly when it is chosen at the wrong point of a cycle.
- With partly calibrated traffic, the large savings partly come from the calibration gap itself: the planner's detour
  uses a road the calibration could not fill (SUMO 53–66 vs 170–330 real vehicles per 15 min).
- **Why the other-traffic bar fails on `route1`:** switching off one control point at a time (route1, mid, seeds 0–9)
  showed that the whole cost comes from one junction on the detour (CP 1): other traffic +25.3 s/veh with it, −2.3
  without it, while the ambulance trip rises from 276 s to 684 s. Its early green clears a long queue for the
  ambulance and jams the held cross street.
- **Green budget at that junction** (route1, mid, picked on seeds 0–9, confirmed on 20 held-out seeds 10–29):

| Mode | Ambulance trip (median) | Other traffic, s/veh [95 % CI] |
|---|---|---|
| `naive` | 503 s | +6.7 [+2.8, +10.7] |
| planner, 30 s budget | 512 s | +2.9 [−1.3, +7.6] |
| planner, 45 s budget | 468 s | +6.0 [+2.3, +10.1] |
| planner, no budget (default) | 368 s | +23.2 [+17.9, +30.7] |

  No setting meets both bars: the budget is a trade-off the traffic operator would have to choose.
- **Verdict: partly met.** Ambulance bar met on default signals (also held-out), 8/9 and 7/9 with measured signals,
  7/9 with partly calibrated traffic. Other-traffic bar **not met** whenever an incident forces a detour, and not met
  in 8 of 9 cells with partly calibrated traffic.

### E2: realistic sensing (2026-11-24)

- **Question:** how much of the E1 saving survives when the planner sees the road only through cameras?
  **Setup:** default signals, held-out-tested v2 controller. Camera coverage of signals 100 / 50 / 25 / 0 %, queue
  noise σ 1.2–2.4 vehicles per lane (matching the perception P90 of 2–4), speed noise, 5–30 s latency.
- **Bar:** at least 70 % of the E1 saving vs the strongest baseline kept at the realistic setting.
- **Result** (share of the E1 saving, min / median over the 9 cells):
  - every road observed, σ 1.2, 5 s latency: 71 % / 100 %; σ 2.4, 30 s latency: 62 % / 103 %.
  - 50 %, 25 % or 0 % of lights with a camera: no-incident and corridor cells keep 87–100 %; `route1` turns negative
    (the planner drives into an incident it cannot see).
  - a camera at every light, seeing only its approaches: 8 of 9 cells keep 90–105 %; `route1` high fails (no arrival
    in 9 of 30 runs).
- **Verdict: partly met.** Without an incident the saving needs almost no sensing; with an incident it needs a
  camera that sees it.

### E3: 20 other start points (2026-11-26)

- **Question:** does the gain hold for trips the planner was not designed on? **Setup:** 20 start points on main roads 1.5–4 km from the hospital, ≥ 300 m apart, chosen once from a fixed seed
  (`planner/config/e3_trips.json`); 3 trips each with their own seed and a departure between 800 and 1,400 s, so
  60 trips per cell. Cells: low / mid / high with no incident, plus mid with each start's usual route blocked.
  6 modes, 1,440 runs, default signals. The usual route is the fastest at free flow.
- **Bar (fixed 2026-11-25, before the runs):** in every cell, RETINA faster than both `none` and `naive` on ≥ 90 % of
  trips.

| Cell (60 trips) | `none` median | `naive` median | RETINA median | RETINA faster than `none` | RETINA faster than `naive` |
|---|---|---|---|---|---|
| low | 359 s | 280 s | 278 s | 95 % | **48 %** |
| mid | 412 s | 296 s | 295 s | 97 % | **52 %** |
| high | 436 s | 298 s | 294 s | 97 % | **62 %** |
| mid, usual route blocked | 757 s | 600 s | 301 s | 97 % | 97 % |

- Trip durations in minutes (computed from the same runs; censored trips as defined above):

| | `none` | `naive` (pre-emption) | RETINA |
|---|---|---|---|
| Normal traffic, all 180 trips (low + mid + high): median | 6.5 min | 4.9 min | 4.8 min |
| same, mean | 7.2 min | 5.2 min | 5.1 min |
| Usual route blocked, 60 trips (mid): median | 12.6 min | 10.0 min | 5.0 min |
| same, mean | 12.2 min | 10.4 min | 5.6 min |

- **Verdict: not met, as pre-registered.** What failed: without an incident RETINA only **ties** pre-emption (median
  saving 0–2 s; faster on 48 / 52 / 62 % of trips). It beats `none` from every start (median saving 78–104 s), and with
  the usual route blocked it beats `naive` by a median 312 s [238, 362].
- **Why:** on these routes the early greens add nothing over pre-emption (`planner_fixed` also ties `naive`), because
  few queues stand on them (the largest queue per route has a median of 1.4–2.6 vehicles). And the planner leaves the
  usual route on 21–23 of 60 trips on small predicted gains, with no switch margin, while its arrival-time error is
  larger than those gains.
- The same verdict holds with measured signals and with partly calibrated traffic.

### E4: simulated traffic vs real video (2026-11-26 to 2026-11-27)

- **Question:** does SUMO reproduce the real signal timing and traffic counts? **Data:** archive video from the city's traffic cameras at three junctions inside the network (PN-10, PP-03,
  DS-33), 10–12 Nov 2026. Signal cycles from the brightness of the pedestrian lamp per frame; counts from the
  detector, a tracker and count lines (`perception/scripts/lamp_series.py`, `archive_detect.py`, `e4_counts.py`).
- **Signal cycles** (11 Nov): DS-33 has no fixed daytime plan (hourly medians 157–416 s) and runs 115 s at night;
  PP-03 runs a fixed 180 s by day and 95 s at night. SUMO's default is 90 s at every light. These measured cycles
  became the "measured signals" setup.
- **Count test bar:** on a held-out day, GEH < 5 on ≥ 85 % of 15-min direction counts, teleports < 1 % of inserted
  vehicles, every vehicle inserted.
- **Result** (final, one-shot test on fresh windows; calibrated on 10 and 12 Nov, scored once on 11 Nov):
  GEH < 5 on **17 % of 6 edge-windows** (1 of 6); teleports 2.0–3.0 %; about 2,200 vehicles never inserted per run.
- **Verdict: not met.** The OpenStreetMap-built network cannot insert or carry the real volumes on the old-town
  streets around the counted roads, and no camera measures those streets.

### E5: blocked-exit model (2026-11-30)

A planner that knows when the road after a junction is full. Bars fixed before any run (no regression in any E1 cell;
other traffic at most +2 s/veh over the current planner; E3 share faster than `naive` at most 5 points lower).
**Result:** identical to the current planner, to the second, in 780 of 780 paired runs (measured signals, E1 seeds
0–59 and the E3 trips); the rule as registered can never fire. Stopped early. **Verdict:** bars held only because
nothing changed; **not adopted**.

### E6: chain clearing (2026-12-01)

- **Question:** does chaining greens by the room between lights, holding greens longer and serving lights within
  150 m at once fix the greens that run out with the queue still standing?
- **Setup:** fresh test data no version had run on: 60 new trips (seeds 300–359) and E1 seeds 60–89, both
  measured-signal and partly calibrated setups, 3,780 runs.
- **Bars** (fixed before the runs): B1 early greens alone better than today (mean saving CI above 0); B2 the same for
  the whole system; B3 no cell clearly worse; B4 other traffic at most +2 s/veh in every cell; B5 share of trips
  faster than `naive` at most 5 points lower.
- **Result:** B1 5.8 s [−0.4, 11.8] (fails); B2 4.5 s [−3.4, 14.0] (fails); B3 holds; B4 fails in 4 of 24 cells
  (+2.7, +12.7, +15.0, +2.3 s/veh); B5 holds at the limit (51.1 % vs 56.1 %).
- **Verdict: not met** (B1, B2, B4). Stays off.

## Perception results

### Queue length per lane (gate)

- **Question:** can one existing city camera count the queue in each lane? **Setup:** camera 1654 (one public Bangkok traffic camera, 352×288 snapshots, about 1 frame/s), one fixed view,
  4 lanes; 153 frames counted by hand (one annotator; 9 of them marked as estimates). Detector D-FINE-X fine-tuned
  on VisDrone, score threshold 0.3, class-agnostic non-maximum suppression; queue = vehicles from the stop line back
  to the first gap > 5 m. Scorer: `perception/scripts/eval_queue.py`.
- **Bar (set 2026-10-16, before labelling):** queue-length absolute error per lane ≤ 2 vehicles at P90.

| Lane | P90 abs error | Mean abs error | Bias (predicted − true) |
|---|---|---|---|
| 1 | 3.0 | 1.21 | −0.57 |
| 2 | 2.0 | 0.73 | −0.39 |
| 3 | 4.0 | 1.33 | −0.59 |
| 4 | 3.0 | 0.96 | −0.61 |

| Condition (all lanes pooled) | P90 | Mean abs error | Lane-frames |
|---|---|---|---|
| morning peak | 2.0 | 0.79 | 324 |
| off-peak | 2.0 | 0.90 | 48 |
| night | 1.1 | 0.38 | 120 |
| evening peak | 5.0 | 2.54 | 120 |

- Without the 9 estimated frames, the worst lane's P90 is 3.7. The detector undercounts (negative bias in every lane).
- Other configurations (the COCO-trained detector, a fine-tune on the project's own boxes, SAM 2.1 and SAM 3 masks)
  gave no gain on the gate.
- **Verdict: not met** (only lane 2 meets the bar). Night and off-peak pass; dense evening queues fail.

### Detector latency

- **Bar:** under 1 s per frame. **Met.**
- Desktop GPU (NVIDIA RTX 3060 Ti, batch 1): D-FINE-X 52.6 ms per frame; the live service end to end about 70 ms.
- NVIDIA Jetson Thor (Advantech MIC-743-AT), 1280×720, FP16, no TensorRT: **51.2 ms p50 / 55.7 ms p95** in a
  300-frame benchmark with the public D-FINE-X weights (same architecture as the fine-tuned model), and **48 ms** in
  the field run. An earlier reading in the field run was 75–77 ms. A first report of 116–135 ms was measured while
  another job held the GPU at 98 %, and is withdrawn.

## Map results

| Test | Result | Verdict |
|---|---|---|
| Camera 1654, first view, 10 ground points | held-out error 0.6 / 1.6 / 2.3 m; about 4–5 m at the far end (~50 m) | accepted (no formal bar) |
| Camera 1654, current view, line calibration (6 lines + 4 points) | fit error median 0.5 m; the two worst lines 2.95 m and 3.15 m leave-one-out (each line left out of the fit in turn) | above the 1–2 m target on those lines |
| Camera 1768, calibration from street-level imagery without a person's input | lane error 17.73 px (bar ≤ 6.24); ground median 4.88 m (≤ 2.42); ground P90 23.03 m (≤ 6.02); same lane 0.39 (≥ 0.80) | **not met** (all 4 bars) |
| Field camera, lens correction (division model, k1 = −0.32), 7 lines | line-fit RMS 2.69 m → 0.99 m; worst line 6.8 m → 1.76 m; in-sample | no independent check |

## Field twin (2026-12-07)

- **Setup:** the project's own camera on a footbridge at a level crossing; the detector and calibration ran on the
  Jetson Thor at the roadside and sent only anonymous observations (class, position, lane, lane counts) to the
  digital twin for about one hour (16:00–17:00).
- **Result:** observations arrived once a second until 16:47 and then from every frame (15.3 a second). In a dense
  queue the twin shows about 15 of the 19–20 vehicles the camera reports, because SUMO cannot stack a dense queue on a
  network with fewer lanes than the real road.
- **Verdict:** ran live end to end; no bar was set, and positions were not checked against GPS or a survey.

## What was not tested

- **No field trial of the planner.** Every arrival-time result is from SUMO; no real traffic light was switched.
- **The simulated traffic does not match real counts** (E4: GEH bar not met). Signal timing was measured at three
  junctions; most of the 38 lights keep SUMO's default 90 s plan. Background traffic sits mostly on the main corridor.
- **In simulation the planner reads queues and speeds from SUMO itself.** Camera error was tested only as simulated
  noise and coverage (E2). In the demo, too, simulated traffic stands in for cameras on the planning route.
- **Route choice happens once, at departure.** The simulated ambulance keeps to one lane and cannot cut across
  traffic as a real one would.
- **Perception:** one camera, one view, one annotator, 153 of the 500 sampled frames counted. The human noise floor
  (a second annotator) is not measured yet, so the error of the hand counts themselves is unknown.
- **Map:** no GPS or survey check of any calibration; the field lens term is measured in-sample only.
- **Edge:** the fine-tuned detector was not benchmarked on the Jetson Thor, and TensorRT was not tried. The roadside
  ambulance detector has not yet seen a real ambulance.
- **Field twin:** one site, about one hour.

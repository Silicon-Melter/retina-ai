# Field site: live camera → map → 3D twin

For a camera of our own at a new place (first use: 2026-12-07 near KMITL, camera id `9001`). The camera has no lane
file. The edge sends each vehicle's class and lat/lon; the twin puts it on the nearest road lane inside the camera's
ground footprint. The hub PC holds a checkout of this repository (`perception/` and `planner/`).

```
camera ─► Thor: scripts/edge.py (detect → lat/lon with lanes/9001.yaml → drop the frame)
                    │ observation v1 (class + lat/lon), tailnet only
                    ▼
          hub PC: twin.server on config/site_9001.yaml ─► viewer http://retina-hub:8093/
```

## Steps
All hub PC commands run in the repository's conda env (`environment.yml`), from `planner/` unless stated.

| # | Where | Command | Result |
|---|---|---|---|
| 1 | hub PC | `python -m twin.site --cam 9001 --lat <lat> --lon <lon> --radius-m 1000` | config, road net, demand, buildings, satellite crop (about 2 minutes; Overpass may need a retry) |
| 2 | hub PC | `python -m twin.site --cam 9001 --frame-from <relay rtsp URL>` | one frame of the mounted camera, `data/calib_frames/9001.jpg` (stays on the hub PC) |
| 3 | hub PC | `python -m cams.calib_ui --host <hub-ip>`, open `http://retina-hub:8090/`, choose 9001 | click at least 4 points, or lines along and across the road, on the frame and the satellite; Save |
| 4 | hub PC | `python -m cams.site_file --cam 9001 --out ../perception/lanes/9001.yaml`, then copy it to the Thor's checkout | the site file the edge reads |
| 5 | Thor | `docker restart retina-observe` (first time: build and run, see `deploy/thor.Dockerfile`) | observations with real positions |
| 6 | hub PC | `python -m twin.server --config config/site_9001.yaml --host <hub-ip>` (restart it after step 3: it reads the calibration at start) | viewer at `http://retina-hub:8093/` |

Stop the calibration UI after step 3 (it serves the camera frame on the tailnet while it runs).

## Checks
- Edge log (`docker logs retina-observe`): one line a second with `objects=`, `detect=` ms and `post=200`.
- Viewer card "Camera 9001": age under 3 s, vehicles in view by class. The yellow outline is the camera's footprint.
- Calibration UI: each point's error under 2 m; the cyan lanes should lie on the road in the camera image.

## Limits
- Parked vehicles at the kerb are detected every second and stand in a lane of the twin. Add mask boxes
  `[u1, v1, u2, v2]` (frame pixels) to `masks:` in `lanes/9001.yaml`; a re-export keeps them.
- No heading is sent: a vehicle near the centre line can land on the opposite direction.
- No per-lane queue numbers (no lane file). Positions beyond `far_m` (100 m) of the pin are dropped.
- Outside the footprint the twin is empty (`observed_only: true` in the site config, the default of `twin.site`): it
  shows only what the camera sees. With `observed_only: false` the rest of the net carries simulated background traffic.
- SUMO cannot put two vehicles in the same spot of a lane, and the net has fewer lanes than a wide crossing, so a dense
  queue shows fewer vehicles than the camera counts (2026-12-07: about 15 of 19).
- On any GPU machine the edge can also be run against any relay or video file:
  `python scripts/edge.py --src <rtsp or file> --cam 9001 --to-url http://<hub-ip>:8093/observations`.

Measured 2026-12-07 on the hub PC (RTX 3060 Ti): D-FINE-X on 1280x720 about 60 ms per frame; a 1654 video through a
site file gave about 54 twin vehicles in the footprint for about 60 observed.

## Added on the field day (2026-12-07, camera 9001 on the footbridge over the Chalong Krung Rd level crossing, KMITL)
- **Lens term.** A wide lens bends lines near the frame edges. `python -m cams.lens --cam 9001 --write` (planner) searches
  `k1` from the calibration's own points and lines and stores it; the site file then carries `k1`, and the edge
  straightens each pixel before the matrix. 9001: `k1 = -0.32`, 7 lines fit with RMS 0.99 m (2.69 m without).
- **Vehicle-free calibration frame.** A busy crossing is never empty: sample the stream for some minutes, mask every
  detected vehicle and take the per-pixel median of the rest (7 min were needed here; 150 s still left ghosts).
- **Railway.** `python -m twin.site --cam 9001 --rails` (planner) fetches tracks and platforms; the viewer draws them.
- **Recording.** The camera is recorded on the Thor (container `retina-record`, 10-min MKV segments, stays there).
  On the hub PC `twin.server --obs-log <dir>` keeps every received observation as JSON lines, and
  `python -m twin.live_record --url "<viewer url>" --out <dir>` records the viewer at 2 fps in 10-min segments named by
  their start time, with the wall clock on screen to line them up with the camera's.

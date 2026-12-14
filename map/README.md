# map

Camera to map. It puts vehicle bounding boxes from one fixed traffic CCTV camera onto a real lat/lon map, and holds the SUMO networks of the camera areas. The work is the image-to-map geometry: detection accuracy is out of scope here, so a stock pretrained detector is used.

- Camera **1654**: TF-PY-03, Pradiphat junction (แยกประดิพัทธ), Bangkok. It looks SSW down the west frontage road beside the elevated expressway. The far crosswalk, stop line and SW corner island are in view.
- Frames are 352x288 at about 1 fps, recorded as in [../recorder-pi](../recorder-pi/README.md) (the packed day files are read by `../perception`; `recorder-pi/recorder/pack_day.py --unpack` writes JPEGs back out for `scripts/run.py`).
- Pipeline: RT-DETRv2 box, ground point at the box bottom-centre, planar homography (image px to local metres), lat/lon.
- Another camera only needs its own `calib/<id>.yaml` and satellite image.

## Setup

From the repo root:

```bash
conda env create -f environment.yml
conda activate retina
cd map
```

All commands run from inside `map/`. The environment has torch, transformers, opencv, SUMO 1.28 (`sumo`, `sumo-gui`, `netconvert`), `sumolib`, `pyproj` and `matplotlib`. The detector weights (`PekingU/rtdetr_v2_r18vd`) download from Hugging Face on first use. The camera group maps need a Thai font (`fonts-noto`: Noto Sans Thai).

## Commands

```bash
# 1. satellite image (Esri World Imagery, Wayback release 22252 = 2026-01-29, zoom 19) -> data/sat/1654.png + .json
python scripts/fetch_sat.py --lat 13.79192 --lon 100.53784 --zoom 19 --radius-m 120 --release 22252 --out data/sat/1654
# 2. check the calibration: per-point leave-one-out error + data/check/1654_overlay.png
python scripts/check_calib.py --cam 1654 --frame <frame.jpg>
# 3. detect + map: data/out/1654/<stem>.geojson + <stem>.png (camera | satellite, matching numbers)
python scripts/run.py --cam 1654 --frames <jpg files and/or dirs> --out data/out
# tests
pytest
```

- `fetch_sat.py` writes the Web-Mercator pixel origin (`x0`, `y0`, `zoom`) into the JSON, so pixel and lat/lon convert exactly.
- Without `--release` it fetches the current World Imagery. Here the current imagery is blurrier and has more of the junction in deck shadow than the 2026-01-29 release.
- The calibration is tied to the exact image it was read from.
- In the PNGs the satellite half is rotated 180 degrees (south up) to match the camera view, and an arrow marks north.
- Each GeoJSON point has the properties `id`, `cls`, `score`, `bbox`, `ts` (taken from the recorder's `index.csv`) and `outside_sat`. A point that maps outside the satellite image is kept in the GeoJSON with `outside_sat: true` and is not drawn.

## Layout

- `cam2map/geo.py`: lat/lon and local metres (equirectangular), Web-Mercator px and lat/lon, `fit` (cv2.findHomography, plain least squares), `image_to_latlon` and `loo_errors`.
- `cam2map/detect.py`: RT-DETRv2-r18 in FP16 on CUDA. It keeps COCO car/motorcycle/bus/truck with score at least 0.4. COCO checkpoints in `transformers` call motorcycles `motorbike`; this filter matches `motorcycle`, so it drops motorcycles (`../perception/perception/detect.py` maps the name).
- `calib/1654.yaml`: 10 points `{px, latlon, note}`, the origin and the frame size.
- `sumo/1654.net.xml`: SUMO net of the junction. `sumo/groups/<group>/`: nets of the ambulance camera groups.
- `scripts/`: `fetch_sat.py`, `check_calib.py`, `run.py`, `fetch_osm.py`, `replay_sumo.py`, `replay_video.py`, `group_maps.py`.

## Calibration of camera 1654 and its accuracy

`calib/1654.yaml` holds 10 points. Each point's `note` says whether it is `observed` or `inferred (<constraint>)`.

**3 points are observed**, meaning the same footpath or curb feature was read in both the frame and the satellite image:
- O1: the far crosswalk's north edge at the SW island tip
- O2: the far crosswalk's south edge at the west curb
- O3: the bend at the north end of the SW island curb, where the west-arm crosswalk starts

Nothing else on the ground can be seen in both images:
- The east half of the road, the far crosswalk's east end and the near-left kerb lie under the expressway deck or its black shadow in the imagery. A strong gamma boost shows no detail there.
- The camera shows a plain, newly patched junction box. The 2026-01 imagery shows older markings that aren't there now.
- The far field has no point features on the road.

**7 points are inferred** from a fit (the fitting tool was not committed). The fit uses:
- the 3 observed points
- the observed west-curb line and island-curb curve
- three assumptions:
  - **Horizon row v = -65.** The lane-line vanishing point gives about -55, car width against image row gives -52 to -65, and spacing between queued cars gives -75 to -85.
  - **Road width 16.5 m.** The road has 6 lanes, scaled from car widths.
  - **The far crosswalk is perpendicular to the curb.**

Accuracy, measured on observed points only:

| check | result |
|---|---|
| **Held out**: each observed point left out of the whole fit, then predicted | O1 0.60 m, O2 1.59 m, O3 2.32 m |
| LOO over the observed points, from the YAML fit | 0.41, 0.88, 0.85 m |
| `check_calib` over all 10 points | median 0.45 m, max 1.17 m |

Treat the held-out numbers as the accuracy figure. The `check_calib` LOO numbers are optimistic, because the inferred points were placed using the observed ones.

Expected error by region:

| image region | error | why |
|---|---|---|
| near the SW island and far crosswalk | about 1-2.5 m | held-out errors above |
| east side of the junction and road | about 1-2.5 m plus about 1 m | rests on the 16.5 m width (+-1.5 m) |
| approach road about 30 m out (v about 30) | about 2-3 m | |
| far end of the approach road (v about 10, about 50 m) | about 4-5 m | weakest; depth there depends on the horizon assumption (+-10 rows) |

**Absolute position also inherits the imagery's georeferencing.** For example, the 2026-01 and 2026-08 Esri releases differ by about 3-4 m at this junction.

In the overlay (`check_calib`), the warped island curb and the west curb line up with the satellite image. The red band of the far crosswalk is about 1-2 m deeper than the faded paint in the satellite image.

## Known bias: the ground point is the box bottom-centre

`run.py` maps `(u, v) = ((x1 + x2) / 2, y2)`, the bottom-centre of the box. For a vehicle facing the camera, this point is near the front bumper on the road, not the vehicle centre. Vehicles therefore land up to about half a vehicle length (about 2 m for a car, more for a bus) towards the camera.

**Tall vehicles add a further error.** When the bottom edge of a bus or truck is hidden, the box bottom isn't on the road, and the point maps too far away. This is documented and not fixed.

**Above-ground false detections are mapped as if they were on the road.** For example, the blue sign on the island is sometimes detected as a car.

## Data, PDPA and Esri terms

- Camera frames, satellite images and all outputs live under `data/` (gitignored) and are never committed.
- Imagery © Esri (World Imagery / Wayback): Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community.
- Tiles are fetched only for local, non-commercial research use. They are rate-limited (0.2 s per tile) and are not redistributed.
- Rendered outputs carry an "Imagery (c) Esri" label.

## SUMO replay (see it in action)

Each frame's mapped vehicles are placed, standing still, on the lanes of a SUMO network of the same junction. It is a per-frame replay with no tracking: every frame removes the previous vehicles and adds the new ones, one SUMO step (1 s) per frame.

```bash
# OSM (Overpass, 400 m box) -> sumo/1654.osm.xml -> netconvert -> sumo/1654.net.xml  (--net-only: rebuild the net only)
python scripts/fetch_osm.py
# detections for 5 min of morning peak -> data/out/1654_peak/1654/
python scripts/run.py --cam 1654 --frames <jpg dir of 08:00-08:05> --out data/out/1654_peak
# replay in sumo-gui with one screenshot per frame, then a camera | SUMO mp4 at 5x speed
python scripts/replay_sumo.py --geojson-dir data/out/1654_peak/1654 --gui --shots data/sumo/shots
python scripts/replay_video.py --run-dir data/out/1654_peak/1654     # -> data/sumo/1654_replay.mp4
# watch it live: 300 ms per frame, window stays open at the end
python scripts/replay_sumo.py --geojson-dir data/out/1654_peak/1654 --gui --delay 300 --keep-open
```

- **Lane matching.** Each point goes to the nearest lane within 6 m that allows passenger cars and is not elevated: `highway=motorway*/trunk*` with `bridge` or `layer>0`, read from the OSM tags that `netconvert --osm.extra-attributes bridge,layer` keeps as edge params. In 2D, the Sirat Expressway deck lies next to and over the frontage road. The vehicle's front is placed at the point, because the ground point is the front bumper of an oncoming vehicle.
- **Network fixes.** The net is built `--lefthand` (Thailand). OSM maps Rama VI Road at the camera as one untagged two-way way, which gives 1 lane each way. `fetch_osm.py` tags it, in a temporary copy only, with 6 lanes, 4 northbound and 2 southbound, 16.5 m wide, as seen in the camera. With this fix, the calibrated west curb lies 1.7-1.9 m from the curb-lane centre (1.4 m expected), and the stop-line lane divider lies 1.4 m from the inner approach lane.
- **Result for 08:00-08:05 on 2026-10-17 (283 frames, 3377 points): 90.9 % matched.** Of the matched points:

  | edge | road | points |
  |---|---|---|
  | `1427233544#1` | Rama VI northbound (approach, 4 lanes) | 2315 |
  | `-1427233544#2` | Rama VI southbound (departure, 2 lanes) | 608 |
  | `-481757225#4` and `481757225#2` | Pradiphat Road (west arm) | 146 |

  None were matched to the expressway. Almost all of the 308 unmatched points are the blue sign on the SW island (u about 330, v about 120), which the detector reports as a car in most frames. The approach queue grows to about 25 vehicles and clears twice in the 5 minutes, with a cycle of about 2.2 min.
- **Limits.** The SUMO signal colours come from netconvert's guessed program, not the real signal. Vehicles in the junction box itself are matched to the nearest arm or left unmatched, because internal lanes are not used. Far-field points (about 50 m out) carry 4-5 m of calibration error and may land a lane off.
- The SUMO network is derived from OpenStreetMap data, © OpenStreetMap contributors, available under the ODbL. Screenshots and videos stay under `data/` and are not committed.

## Camera group maps (ambulance routes)

One satellite map and one SUMO map per camera group (5 routes, each ending at a hospital; the groups are defined in `../perception/docs/camera_groups.yaml`). Every camera is numbered in route order and named in a legend. The tables and per-group notes are in [docs/groups.md](docs/groups.md).

```bash
python scripts/group_maps.py --group all       # or --group <name>; --refetch downloads Esri tiles and OSM again
sumo-gui -c sumo/groups/rajavithi/rajavithi.sumocfg
```

- `group_maps.py` also needs BMA's camera list `../perception/data/cameras/all.csv` (English camera names), which is not included in this repo, so it does not run as shipped. Its outputs (`sumo/groups/` and `docs/groups.md`) are committed; `sumo-gui` on them works as is.

- Images: `data/groups/<group>_sat.png` (Esri, zoom 18), `data/groups/<group>_sumo.png` (SUMO lanes) and `data/groups/all_groups_sat.png`. They stay local (Esri terms).
- `sumo/groups/<group>/`: OSM roads for the route bbox plus 250 m and a lefthand net built with `fetch_osm.py`'s options. `<group>.poi.xml` has POIs `cam_<id>` (each with a `label` param `n | id | Thai name`), `start` and `hospital`, plus the route as a polyline. sumo-gui shows each POI's short `gui_label` (`n | id`), because its font has no Thai glyphs. © OpenStreetMap contributors, ODbL.

# Third-party notices

The RETINA code is under the MIT licence (`LICENSE`). These parts come from others and keep their own licences.

## Vendored files

| File | Project | Licence |
|---|---|---|
| `planner/twin/web/vendor/deck.gl-9.1.14.min.js` | [deck.gl](https://github.com/visgl/deck.gl) 9.1.14; the bundle includes long.js (Apache-2.0) and buffer (MIT) | MIT |
| `planner/twin/web/vendor/hls-1.5.20.min.js`, `server/hub/static/hls.min.js` | [hls.js](https://github.com/video-dev/hls.js) | Apache-2.0 |
| `planner/twin/web/vendor/mediamtx-reader.js`, `server/hub/static/mediamtx-reader.js` | [MediaMTX](https://github.com/bluenviron/mediamtx) v1.21.2 WHEP reader | MIT |

## Data

| Files | Source | Licence |
|---|---|---|
| `map/sumo/**/*.osm.xml`, `*.net.xml`, `*.poi.xml`, `planner/net/*.osm.xml.gz`, `planner/net/*_buildings.osm.json.gz`, `server/hub/cams/segments.geojson`, `perception/docs/camera_groups.geojson`, `planner/net/site_9001_rail.json`, and the SUMO networks built from them | [OpenStreetMap](https://www.openstreetmap.org/copyright) | © OpenStreetMap contributors, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/) |
| `perception/examples/bangkok.jpg`, `docs/img/perception-example.jpg` | Bernard Spragg, ["Bangkok Traffic"](https://commons.wikimedia.org/wiki/File:Bangkok_Traffic._(48058090672).jpg), via Wikimedia Commons; scaled down, nearest licence plates blurred | CC0 (public domain) |

Camera IDs, names and positions refer to the public traffic cameras of the Bangkok Metropolitan Administration (BMA).

## Dependencies (installed, not included)

SUMO (EPL-2.0 or GPL-2.0+), PyTorch (BSD-3-Clause), Hugging Face Transformers (Apache-2.0), D-FINE and RT-DETRv2
checkpoints (Apache-2.0), SAM 2.1 (Apache-2.0), SAM 3 (Meta's SAM License, used only by `perception/scripts/sam3_frames.py`), OpenCV (Apache-2.0), FastAPI (MIT), osmnx (MIT).
`roadside/` uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and OpenAI CLIP `openai/clip-vit-base-patch16` (MIT);
running or distributing `roadside/` with Ultralytics is subject to the AGPL-3.0 or an Ultralytics licence.
Satellite imagery fetched by `map/scripts/fetch_sat.py` (Esri World Imagery) is not included and is subject to Esri's
terms of use.

Full licence texts: Apache-2.0 in [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt); MIT at <https://opensource.org/license/mit>, ODbL at
<https://opendatacommons.org/licenses/odbl/1-0/>, AGPL-3.0 at <https://www.gnu.org/licenses/agpl-3.0.html>.

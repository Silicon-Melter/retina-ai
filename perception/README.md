# perception

Camera to per-lane vehicle queues. It takes frames from one fixed CCTV camera (352x288 JPEG snapshots at about 1 per second), detects vehicles, assigns each to a hand-drawn lane and writes one `LaneState` per lane: vehicle count, queue length, motorcycles in the queue and a blocked flag. The first test camera is Bangkok Metropolitan Administration (BMA) camera **1654** (Pradiphat junction), looking down four approach lanes.

**Pass bar (not met yet):** queue-length error per lane of at most 2 vehicles at P90 against hand counts. The best detector so far reaches P90 3 / 2 / 4 / 3 on lanes 1-4 (see "Result" below). Goal, approach and evaluation are in [docs/design.md](docs/design.md).

## Setup

From the repo root:

```bash
conda env create -f environment.yml
conda activate retina
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
cd perception
```

All commands below run from inside `perception/`. A CUDA GPU is needed for the detectors. Everything is sized to fit an 8 GB card (RTX 3060 Ti); every speed figure below names its GPU.

Footage, frames, labels and model checkpoints go under `data/` (gitignored). The frames show faces and licence plates (PDPA), so they are not published. The scripts expect packed camera-days at `data/raw/<cam>/<YYYY-MM-DD>.parquet` (original JPEG bytes plus a timestamp) (one row per frame with columns `ts, file, md5, jpeg`; any recorder that saves one JPEG per second can be packed into it). Detector weights download from Hugging Face on first use, except `dfine_x_vd` (D-FINE-X fine-tuned on VisDrone), which is read from `data/models/dfine_x_visdrone` and is not included in this repo.

## Try it on a public photo

No footage of your own is needed for this one:

```bash
python scripts/example_photo.py     # examples/bangkok.jpg -> data/example/bangkok.jpg, prints one LaneState per lane
```

![The example photo with a box on every detected vehicle, four tinted lanes, a stop line and the count and queue per lane](../docs/img/perception-example.jpg)

The photo (Bernard Spragg, public domain, via Wikimedia Commons) is taken from a footbridge, not from a project camera. Its lane file `examples/bangkok.yaml` is drawn by hand, and its ground scale rests on an assumed lens and lane width, so the output shows what the pipeline does, not how accurate it is. From this low viewpoint the cars hide each other's wheels, which is why the lanes stop about 35 m behind the stop line.

## How it works

1. **View registration** (`perception/view.py`). Camera 1654 is a PTZ camera that its operator moves. Lanes are drawn on a reference view (the per-pixel median of a time window named in the lane file). Every frame is registered to it by phase correlation, its boxes are moved back by the frame's offset, and frames that do not match the view are skipped.
2. **Detector** (`perception/detect.py`). A pretrained COCO model (RT-DETRv2 or D-FINE, FP16, `transformers`) keeps car, motorcycle, bus and truck, then drops duplicate boxes (class-agnostic NMS at IoU 0.6, plus any box more than 80% inside a better-scoring one). There is no tracking: at 1 fps a vehicle moves too far between frames.
3. **Lane file** (`lanes/<cam>.yaml`). Per camera: frame size, reference window, a ground homography (image pixels to metres), `gap_m`, lane polygons and boxes to mask (timestamp and logo overlays). On 1654 the queue runs about 100 m up the road, so a vehicle-length gap cannot be a fixed pixel count. `lanes/9001.yaml` is a site file for a second camera, written by `../planner/cams/site_file.py`.
4. **Queue rule** (`perception/queue.py`). A box's bottom-centre is the vehicle's front. It is placed in metres along its lane, 0 at the stop line. Walking back from the stop line, the queue ends at the first gap longer than `gap_m` (5 m, one car length) between the queue's rear and the next vehicle's front. `blocked` is true when the queue reaches the far end of the lane polygon.

`LaneState` fields: `lane_id`, `count`, `queue_len`, `motorcycles`, `blocked`, `ts`. The `blocked` flag has no hand labels, so it is not scored.

## Commands

Frame sampling, detection and scoring (the gate):

| Command | Purpose |
|---|---|
| `python scripts/draw_lanes.py --cam 1654 --day 2026-10-19 --times 08:54 17:30` | draw the lane outlines on frames (moved by each frame's view offset) under `data/lanes/`, for a person to check |
| `python scripts/sample_frames.py --cam 1654 --n 500 --out data/labels/1654` | labeling sample stratified by time of day (JPEGs plus `frames.csv`) |
| `python scripts/detect_frames.py --model rtdetr_v2_r18\|dfine_s\|dfine_m\|dfine_x` | detect on the sample (score >= 0.2) into `data/det/<model>/1654.parquet`; `--lane-mask` greys out everything outside the lanes first |
| `python scripts/eval_queue.py --det <model>` | the gate: queue error P90 per lane with a threshold sweep, error by condition, annotator agreement and per-class AP50; report in `data/reports/` |
| `python scripts/bench_detect.py --model <model>` | per-frame detector latency at batch 1 |

Labeling (rules in [docs/labeling.md](docs/labeling.md)):

| Command | Purpose |
|---|---|
| `deploy/label-studio.sh` | start a local Label Studio on http://localhost:8080 (own conda env `label-studio`, telemetry and update checks off) |
| `python scripts/labelstudio.py tasks\|setup\|export --token <token>` | build overlays and tasks, create the projects, export `data/labels/1654/queue_counts.csv` and `boxes.csv` |
| `python scripts/prefill_boxes.py --token <token>` | pre-fill the box-labeling tasks with D-FINE-X (plus Grounding DINO for motorcycles) |

Models and demos:

| Command | Purpose |
|---|---|
| `python scripts/finetune.py --init data/models/dfine_x_visdrone --train-days 2026-10-18 --out data/models/dfine_x_ft_18` | fine-tune D-FINE on the hand boxes of the given days (RTX 3060 Ti: batch 4, 5.3 GB peak, about 0.8 s/step); detect with `--lane-mask` afterwards |
| `python scripts/segment_frames.py`, `python scripts/draw_seg.py` | SAM 2.1 masks on the detector's boxes, and overlays (`perception/segment.py`) |
| `python scripts/sam3_frames.py` | SAM 3 text-prompted vehicles and their union with D-FINE (`perception/sam3.py`); score with `eval_queue.py --det sam3\|union_sam3` |
| `python scripts/showcase_1654.py --day 2026-10-19 --from 17:20 --to 17:35` | demo MP4: camera with masks on the detector's boxes, vehicles as dots on a satellite map, per-lane queue bars (`--stills 3` for a quick look); needs the line calibration `../planner/calib/1654.yaml` |
| `python scripts/pipeline_video.py` | the 150 s demo video "camera, map, plan" (ffmpeg only) |
| `python scripts/frames_to_mp4.py --cam 1654 --day <day> --from HH:MM --to HH:MM --out <mp4>` | make a test video from packed frames |

Live use:

| Command | Purpose |
|---|---|
| `RETINA_INGEST_HOST=127.0.0.1 RETINA_INGEST_TOKEN=<token> python scripts/serve.py --src <rtsp or file> --cam 1654 --model dfine_x` | read the newest keyframe every second, run the detector and queue logic (lanes from `lanes/<cam>.yaml`), and POST a `lane_state` record to a running hub's ingest at `RETINA_INGEST_HOST:RETINA_INGEST_PORT` (port default 8001). Both variables are required; use the hub's values from its `.env`, see [../server](../server/README.md). About 70 ms per frame with D-FINE-X on an RTX 3060 Ti. The stream must show the lane file's view: view registration is not applied here. Docker image: `deploy/server.Dockerfile`, run by `../server/docker-compose.yml` (profile `perception`) |
| `python scripts/edge.py --replay 2026-10-19 --from 17:20 --to-url http://127.0.0.1:8093/observations` | privacy edge for the 3D twin: each frame becomes an anonymous observation (class, lat/lon, lane, lane counts; no pixels, boxes, scores or track ids, see `perception/observe.py`) POSTed to the twin server of [../planner](../planner/README.md). `--src <stream>` reads a live stream instead; the only pixels go to a local presenter panel on 127.0.0.1 |

Vehicle counts from archived CCTV footage (used to calibrate SUMO demand; line files and camera poses are in `docs/e4/`):

| Command | Purpose |
|---|---|
| `python scripts/archive_detect.py "<archive export folder>" --channel <n> --from ... --to ... --out data/e4/det/<x>.parquet` | run D-FINE-X on every 2nd frame of an archive window (RTX 3060 Ti: about 11 min per 15 min of video; no frame is written) |
| `python scripts/e4_counts.py jobs\|clips\|count\|compare\|targets` | detection jobs, hand-count clips, counts at the lines in `docs/e4/count_lines.yaml` (IoU tracker plus line crossing, `perception/count.py`), comparison with hand counts, and SUMO calibration targets |
| `python scripts/lamp_series.py "<archive export folder>" --channel <n> --from ... --to ... --lamp green X0,Y0,X1,Y1 --out data/e4/lamps/<x>.csv` | signal timing from the brightness of a lamp in the footage; `python docs/figures/e4_cycles.py docs/figures/e4_cycles` charts the cycles |
| `python scripts/e4_ui.py [--port 8096]` | local page (127.0.0.1) for hand counts and for drawing count lines |

## Result: the gate is not met

Queue error P90 per lane (lanes 1-4) on 153 hand-counted frames of camera 1654 over two days (one annotator), best score threshold per model. The bar is 2 or less in every lane.

| Detector | All frames | Evening peak (30 frames) | Night (30) | Morning + off-peak (93) |
|---|---|---|---|---|
| D-FINE-X COCO | 4 / 2.8 / 4 / 3 | 11.3 / 5.1 / 9 / 6.1 | 2 / 1 / 2 / 1 | 3 / 2 / 2.8 / 2 |
| D-FINE-X fine-tuned on VisDrone | 4 / 3 / 4 / 3 | 6.1 / 4.1 / 6.1 / 5 | 2 / 1 / 2 / 1.1 | 4 / 2 / 4 / 2 |
| + fine-tuned on our hand boxes (day folds, lane mask) | 4 / 3 / 4 / 3 | 7.9 / 4.1 / 6 / 5 | 2 / 1 / 2 / 1 | 3 / 1 / 3 / 1.8 |

- With duplicate-box removal added to the VisDrone model, all frames reach 3 / 2 / 4 / 3 (pooled P90: night 1.1, morning peak and off-peak 2, evening peak 5.0). That is still above the bar on lanes 1, 3 and 4. Dense evening jams fail most: the detector misses vehicles in them (the bias is an undercount of about 0.6 vehicles per lane).
- VisDrone fine-tuning raises motorcycle AP50 on our boxes from 0.59 to 0.80, but the gate does not move. Fine-tuning on our own hand boxes (82 to 129 frames) gives no clear gain.
- SAM 2.1 masks and SAM 3 (alone or united with D-FINE) do not beat the D-FINE baseline on any lane's P90, so queue numbers stay on D-FINE boxes. SAM 3 on an RTX 3060 Ti: 488 ms/frame p50, 2.8 GB.
- The queue rule is not the cause: a 5 m gap beats 10 m and plain in-lane counts.
- The human noise floor is unknown: there are no double labels yet. If an annotator's own P90 disagreement is near 2, no model can meet the bar.
- Per-class AP50 is used to diagnose misses, never as a gate.

Detector latency at batch 1, FP16, on an RTX 3060 Ti: RT-DETRv2-r18 21.8 ms p50, D-FINE-S 29.7 ms, D-FINE-M 36.5 ms, D-FINE-X 52.6 ms. All are under the 1 s feed interval.

## Tests

```bash
pytest
```

The tests cover the queue logic, view registration, lane masks, AP50 and scoring, the observation schema, line counting and the archive-count tools.

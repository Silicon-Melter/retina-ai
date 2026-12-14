# Perception PoC design

As of 2026-10-16.

The Perception PoC answers one question: **can one BMA CCTV camera measure queue length per lane well enough for the planner?** It passes when the queue-length error per lane is ≤ 2 vehicles at P90 against hand counts.

Image-to-map work (vehicle boxes placed at lat/lon on a satellite map) lives in `map/` of this repository, built on camera 1654 since 2026-10-17. Perception stays in image space.

It shares nothing with the SUMO planner (`planner/`) except a thin link: the measured queue can drive one SUMO edge.

## Goal

On each feed update, produce one `LaneState` per lane:

| Field | Meaning |
|---|---|
| `lane_id` | lane name from the camera's lane file |
| `count` | vehicles inside the lane polygon |
| `queue_len` | vehicles queued back from the stop line |
| `motorcycles` | motorcycles within `queue_len` |
| `blocked` | the queue reaches the far end of the lane polygon |
| `ts` | frame timestamp |

## Approach

We use the simplest pipeline that can pass, and add a part only when a measured failure calls for it.

1. **Frame source.** A recorded BMA feed of 352×288 JPEG snapshots, about 1 per second (see "BMA feed" below). Everything works **per frame**. At 1 fps a vehicle moves a long way between frames, so tracking is unreliable and isn't planned.
2. **Detector.** A pretrained COCO model in PyTorch FP16 through `transformers`: try D-FINE first, then RT-DETRv2.
    - Classes are car, motorcycle, bus and truck.
    - Tuk-tuks, songthaews and vans map to car or truck.
    - Fine-tune on a few hundred labeled frames only if motorcycle misses cause the pass bar to fail.
    - Use no TensorRT unless the latency check fails.
3. **Lanes.** Hand-drawn lane polygons in image space plus a stop-line segment, in one YAML file (`lanes/<cam>.yaml`). The YAML also holds a ground homography: on 1654 the queue runs ~100 m up the road, so a vehicle-length gap can't be a fixed pixel count. 1654 is a PTZ camera that BMA moves, so each frame is first registered to the lane file's reference view (`perception/view.py`) and skipped if it doesn't match.
4. **Queue.** Assign each detection to a lane by its bottom-centre point. Walk back from the stop line through the lane's vehicles.
    - The queue ends at the first gap longer than one car length (5 m), measured along the lane in metres.
    - `blocked` is true when the queue reaches the far end of the polygon.
5. **Masks.** Mask the timestamp text and logo overlays on the image so they never produce detections.

## Evaluation

| Metric | Bar | Role |
|---|---|---|
| Queue-length abs error per lane, P90 | ≤ 2 vehicles | **Pass/fail gate** |
| Queue MAE by condition (AM peak, PM peak, off-peak, night, rain) | report | find weak conditions |
| Blocked-flag precision / recall | report, aim ≥ 0.9 | planner input |
| Per-class AP50, small motorcycles shown separately | report only | diagnose misses |
| Latency per frame, 3060 Ti (and 4090 if used) | < 1 s (the feed's update interval) | runtime check |

Ground truth is a hand-counted queue per lane on sampled frames. Two annotators double-label 10% of frames. If their P90 disagreement is above 1 vehicle, the queue definition is tightened before any model is judged.

## Results so far (2026-10-29, 153 hand-counted frames, 1654 view B)

Queue error P90 per lane (lanes 1-4), best score threshold per model; gate is <= 2 in every lane.

| Detector | All frames | Evening peak (30) | Night (30) | Morning + off-peak (93) |
|---|---|---|---|---|
| D-FINE-X COCO | 4 / 2.8 / 4 / 3 | 11.3 / 5.1 / 9 / 6.1 | 2 / 1 / 2 / 1 | 3 / 2 / 2.8 / 2 |
| D-FINE-X VisDrone | 4 / 3 / 4 / 3 | 6.1 / 4.1 / 6.1 / 5 | 2 / 1 / 2 / 1.1 | 4 / 2 / 4 / 2 |
| + fine-tuned on our boxes (day folds, lane mask) | 4 / 3 / 4 / 3 | 7.9 / 4.1 / 6 / 5 | 2 / 1 / 2 / 1 | 3 / 1 / 3 / 1.8 |
| + fine-tuned on 129 box frames incl. 50 evening (day folds, lane mask) | 4 / 2 / 4 / 3 | 9 / 5 / 7.1 / 5 | 1 / 1 / 2 / 1.1 | 3 / 2 / 3 / 1 |

- VisDrone fine-tuning lifts motorcycle AP50 on our boxes from 0.59 to 0.80 (small-motorcycle recall 0.62 to 0.84), but the gate doesn't move: dense evening jams still fail, and lanes 1 and 3 sit at 3-4 elsewhere.
- Fine-tuning on our 82 box frames (49 on 18 Oct, 33 on 19 Oct; each fold scored only on the other day) gives no clear gain yet.
- With all 100 evening/night box frames (2016 boxes on 129 frames; 40 of the 50 evening frames are on 19 Oct) it still gives no gain: evening gets worse (MAE 3.08 vs 2.65, undercounting), the rest slightly better. `dfine_x_vd` (the VisDrone fine-tune; its weights are not published) stays the live model (2026-10-29).
- The queue rule isn't the cause: a 5 m gap beats 10 m and plain in-lane counts.
- **SAM 2.1 masks (2026-11-03, B1):** `perception/segment.py` prompts SAM 2.1-large with each `dfine_x_vd` box (`scripts/segment_frames.py`, masks in `data/seg/`; overlays with `scripts/draw_seg.py`). RTX 3060 Ti: 165 ms/frame p50, 256 ms p90 for about 58 boxes, 1.85 GB VRAM. Gate unchanged or worse: mask boxes 3 / 2 / 4 / 3 (MAE 1.25 / 0.74 / 1.40 / 0.97), plus mask dedupe (IoU 0.5, inside 0.8) 3 / 2 / 4 / 3 with more undercount (evening MAE 2.54 -> 2.85). Masks only reshape boxes the detector found; the error is mostly vehicles it misses in dense evening jams. Decided 2026-11-03: masks in the demo visuals, queue numbers stay on boxes.
- **SAM 3 (2026-11-03, B1):** `perception/sam3.py` runs facebook/sam3 (fp16) with one text prompt per class (car, motorcycle, bus, truck; one image encode, 4 prompts batched), score >= 0.2, then class-agnostic mask dedupe (IoU 0.6 or 80% inside); `scripts/sam3_frames.py` writes `data/det/sam3` (SAM's own boxes) and `data/det/union_sam3` (`dfine_x_vd_nms` plus every SAM 3 box with IoU < 0.5 to all D-FINE boxes and not > 80% inside one: 28622 + 5867 boxes); masks in `data/seg/sam3`. RTX 3060 Ti, batch 1: 488 ms/frame p50, 689 ms p90 (43 instances/frame), peak VRAM 2.79 GB. Gate at score >= 0.3, lanes 1-4 P90 / MAE: `dfine_x_vd_nms` 3 / 2 / 4 / 3, 1.21 / 0.73 / 1.33 / 0.96; `sam3` 3 / 2 / 4 / 3, 1.25 / 0.85 / 1.37 / 0.92, bias -0.8 (undercount, worse than D-FINE's -0.6); `union_sam3` 3 / 2 / 4 / 3, 1.24 / 0.75 / 1.45 / 0.95, bias -0.2 (the added boxes cancel the undercount but add false ones). Evening (pm_peak) MAE 2.54 (D-FINE) vs 3.08 (SAM 3) vs 2.59 (union); night 0.38 / 0.34 / 0.36. SAM 3 motorcycle AP50 0.54 vs 0.64. No variant beats the baseline on any lane's P90, so queue numbers stay on D-FINE boxes.
- **Duplicate boxes (2026-11-02):** D-FINE has no NMS, and on 1654 it boxed about 1 in 6 vehicles twice (33 pairs over IoU 0.5 among 157 boxes on a morning frame, 9 of them car + truck). `perception/detect.py` now runs class-agnostic NMS at IoU 0.6 (`dedupe`), so `serve.py`, `detect_frames.py` and the demo pictures all get it. `dfine_x_vd` re-detected with it (`data/det/dfine_x_vd_nms`): lanes 1-4 P90 4 / 3 / 4 / 3 -> **3 / 2 / 4 / 3**, MAE 1.54 / 0.88 / 1.71 / 1.01 -> 1.19 / 0.75 / 1.29 / 0.95; pooled P90 morning peak 3 -> 2, off-peak 3 -> 2, night 2 -> 1.1, evening 5.1 -> 5.0. Still FAIL (lane 3; evening). The bias turns slightly negative (about -0.4). IoU 0.5 and 0.7 gave the same P90 with worse MAE. Then (same day) a box more than 80% inside a better-scoring kept box is dropped too (a small box on part of a vehicle, which IoU misses): 7% fewer boxes, P90 still 3 / 2 / 4 / 3, MAE 1.21 / 0.73 / 1.33 / 0.96, bias about -0.6 per lane (undercount), evening MAE 2.44 -> 2.54. Cost: when a vehicle has a car and a truck box the car usually wins, so truck AP50 drops 0.47 -> 0.26 (67 truck boxes of 1993); car 0.83 -> 0.82, motorcycle 0.64 unchanged.
- The human noise floor is unknown (no double labels yet). If the annotator's own P90 disagreement is near 2, the gate can't be met by any model; measure it first.

## Data collection

There's no Thai traffic dataset that fits. The Roboflow sets ["Thailand-vehicles 3"](https://universe.roboflow.com/mtltransportation/thailand-vehicles-3) and ["Thai-Traffic"](https://universe.roboflow.com/classification-chickhen/thai-traffic-aud0j) (233 images, CC BY 4.0) are small and have no queue labels. Evaluation data therefore came from our own recording of BMA cameras, in October 2026 (see "Data on hand").

1. **Image quality.** A KMITL study ("Vehicle Make and Model Recognition from Low-Detail Bangkok Metropolitan Administration CCTV Footage") calls BMA CCTV low-detail, and at 352×288 a far motorcycle is only a few pixels.
2. **Camera.** One camera facing one intersection approach, with the stop line and the full queue in view, on the SUMO corridor; a few backup cameras were recorded alongside it.
3. **Coverage.** AM peak (07–09), PM peak (16–19), off-peak and night, at 1 fps. October is late rainy season.
4. **Sample and label.**
    - About 100 frames per condition, ~500 frames in all.
    - Hand-count queues per lane into a CSV.
    - Box-label ~200 frames (CVAT or Label Studio) for the AP diagnosis.
5. **Thai-specific labeling rules.** Write these down before anyone labels.
    - Motorcycles filter between lanes and mass ahead of cars at the stop line. Each counts as 1 vehicle and is also counted in `motorcycles`.
    - A motorcycle on a lane line belongs to the lane its front wheel is in.
    - Vehicles parked or stopped at the curb (taxis, food stalls) are not part of the queue.
6. **Legal (PDPA).** The footage shows faces and plates.
    - Raw data stays on local disk under `data/` (gitignored).
    - No frames are published.
7. **Other data.** The Roboflow Thai sets are used only to top up fine-tuning, never for evaluation.

## Data on hand

Recording stopped on 2026-10-21 because the network was unreliable. Development uses only these packed camera-days in `data/raw` (1 fps Parquet, md5-verified, 46 GiB in all). The perception camera is 1654 (Pradiphat junction), chosen 2026-10-21; the first main camera, 1380, was dropped on 2026-10-18 because its feed froze.

| Cameras | Span | Frames each | Notes |
|---|---|---|---|
| 1654, 1563, 1072 | 16 Oct 23:24 to 19 Oct 18:41 (~67 h) | 205k–211k | 56–57 full hours (≥ 3,000 frames). 1654 is the map and SUMO camera |
| Hua Chiew route (8) and Chulalongkorn route (6) | 18 Oct ~17:00 to 19 Oct 18:41 (~26 h) | 60k–70k | 1039 dead from ~10:00 on 19 Oct (44k); 1439 low 13:00–16:00 on 19 Oct |
| 1380, 1752 | 16 Oct to 18 Oct 17:15 | 29k, 62k | feeds froze most of the time |
| Rajavithi route (9) | 18 Oct 16:53–17:16 | ~1,200 | short test only |

Every recording camera has the same gaps: 18 Oct 18:00–21:00, 19 Oct 07:50–08:35 and part of 19 Oct 12:00. On 1654 that leaves AM peak on 17, 18 and 19 Oct, PM peak in full on 17 Oct and up to 18:00 on 18 Oct and 18:41 on 19 Oct, and 3 nights. Rain coverage is unchecked.

**BMA archive drives** (provided by BMA on 4 USB drives, inventoried 2026-11-23, read-only): full-rate video of 17 camera sites (folder names are BMA site codes, not the web camera IDs), 10–12 Nov 2026 (folder dates are Thai years: `10-11-69` = 10 Nov 2026), ~4.1 TB. The video is not published (PDPA, same rule as `data/`); file lists in `data/bma_archive/*.tsv`.

| Drive | Sites | Format |
|---|---|---|
| Drive 1 (1 TB) | TF2-PP-V2, TF2-DS-V19 | MP4, H.264 1280x720 25 fps, ~1 GB files named `..._<start>_<end>_...` (local time) |
| | DS-33, PT-36, TF2-DS-S18-01 | DVMS archive |
| Drive 2 (1 TB) | TF2-DS-V18, DS-26, DS-20 (11–12 Nov) | MP4 as above |
| | TF2-ST-S55-02, TF2-KL-S61-02, TF2-KL-S57, DS-20 (10 Nov) | DVMS archive |
| Drive 3 (2 TB) | TF2-RW-V23 | MP4 as above |
| | PN-10, PP-03, PT-07 (channels 02-03, 05, 06, 09) | DVMS archive |
| | TF-PN-03 | Spotter export (`dvrfile*.dat`, `.sef`, `SpotterPlayer.exe`); ffprobe sees `luodat`, H.264 1920x1080 inside |
| Drive 4 (500 GB) | RW-06, TF2-DS-16 | DVMS archive |

- **DVMS archive** (Mirasys-style `DVMSArchiveFile*.dat` 2 GiB parts, `DVMS Archive log.txt`, `.vaf` contents, `VideoChannel_<n>.vat` index): raw H.264 Annex B (Baseline, 1920x1080, `yuvj420p`) between container records; `ffmpeg -f h264 -i <part>` decodes it with a few header errors. Wall-clock times live in the index (`.vat`), not in the stream; not parsed yet. Logs give the period in UTC (17:00 to 17:00 = one Bangkok day) and images per channel per day: ~5 fps (RW-06, ~460k/day), ~10 fps (most, ~860k/day), ~23 fps (PN-10 ch 30, ~2.0M/day).
- **Checks 2026-11-23:** 697 MP4s all open (ffprobe duration); 72 h per channel except DS-20 (48 h as MP4, 10 Nov as DVMS). TF2-DS-V18 ch 34 reports impossible durations (~1,760 h in total), so decode it before use. Every DVMS log says the export completed and its part count matches, except **PT-07-02-09 12 Nov 18:00–24:00** (empty log, no contents entry: the export likely stopped early) and **PT-07-02-09 12 Nov 00:00–12:00**, which is channel 41 while the other PT-07-02-09 days are channel 31 (maybe another camera). 9 zero-byte files (PT-07, TF2-RW-V23, TF2-DS-V18, TF2-DS-V19). Which sites match our web camera IDs (1654, 1768, …) is unchecked.

**Where the archive cameras are** (2026-11-23). Names come from the DVMS contents files (`name=` is base64); positions from OSM Nominatim for the junction names. The MP4 sites carry only their code on screen (one downscaled frame per channel in `data/bma_archive/peek/`), so their junctions are unknown. District codes: PN Phra Nakhon, PP Pom Prap, DS Dusit, RW Ratchathewi, PT Pathum Wan, ST Sathon, KL Bang Kho Laem.

| Site (channels) | Junction | lat, lon | In a SUMO net? |
|---|---|---|---|
| PN-10 (30, 32) | แยกผ่านพิภพ, Phan Phiphop | config `start` 13.75712, 100.49471 | **Hua Chiew wide**: the ambulance's start; the planner's usual route passes it |
| PP-03 (17) | หลานหลวง, Lan Luang | 13.75640, 100.50963 | **Hua Chiew wide**, 2 signals within 60 m |
| DS-33 (58, 59) | แยกยมราช, Yommarat | 13.75709, 100.52063 | **Hua Chiew wide**, 3 signals within 60 m |
| RW-06 (44) | ราชเทวี, Ratchathewi | 13.75320, 100.53170 | just east of Hua Chiew wide |
| PT-07 (53, 55, 56, 31) | สามย่าน, Sam Yan | 13.73295, 100.52865 | no (Chulalongkorn area) |
| PT-07 12 Nov 00-12 (41) | PT 09-02-09 อโศก-สุขุม, Asok | 13.73636, 100.56121 | no: a different camera than the other PT-07-02-09 days |
| PT-36 (1, 2) | แนวถนนพระราม 4/5 | ? | ? |
| DS-20 (52, 54, 55; MP4 1, 2) | แยกราชวัตร, Ratchawat | 13.77946, 100.52231 | no |
| TF2-DS-16 (52, 53) | แยกศรีย่าน, Si Yan | 13.78535, 100.51179 | no |
| TF2-DS-S18-01 (40) | opposite Kankul Engineering | ? | ? |
| TF2-KL-S57 (38), TF2-ST-S55-02 (26), TF2-KL-S61-02 (50) | Thanon Tok, Chan expressway, Charoen Krung 85 (traffic from Trok Chan) | 13.697-13.710, 100.497-100.511 | no |
| TF2-PP-V2, TF2-DS-V18, TF2-DS-V19, TF2-RW-V23 (under a BTS line), DS-26 (ถ. พิษณุโลก sign), TF-PN-03 (Spotter) | unknown | ? | DS-26, TF2-PP-V2 and TF-PN-03 may be in Hua Chiew wide |

## Camera feed

Frames came from the public traffic-camera website of the Bangkok Metropolitan Administration (BMA).

| Property | Value |
|---|---|
| Format | JPEG snapshot, 352×288 (CIF) at ~28 KB; camera 1380 is 348×261 at ~75 KB. 1654 is a 16:9 picture squeezed into 352×288 (cars look natural only when stretched to 512×288), so show frames at 16:9 in visuals; detection and lane files stay in the stored pixels |
| Update rate | ~1 new frame per second, with occasional 2–4 s stalls |
| Freezes | some cameras stall upstream for ~22 s at a time, and the server re-sends the last frame re-encoded (new bytes, same pixels; the camera clock overlay stops). On 1380 the night of 2026-10-16, 41% of frames were re-sends at 21:30, rising to 88% by 22:50. 1752 froze too; 1654 didn't |
| Overlays | date and time at top-left, camera code and name at bottom-left: mask both |
| Night | live with street lighting; headlight glare and blur |

The site is not an official API. This repository does not document how to read it; `recorder-pi/` records from any camera snapshot URL you are allowed to use.

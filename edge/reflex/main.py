"""reflex: RETINA's fast edge ambulance detector.

YOLO + ByteTrack finds and tracks vehicles; CLIP scores each car/bus/truck crop as ambulance or not. A track that
scores high on AMB_MIN_HITS consecutive checks becomes ambulance N, and an `ambulance_detected` record goes to the
hub immediately. A `snapshot` record goes every SNAPSHOT_PERIOD_S. Every record is also appended to logs/*.jsonl.
"""

import logging
import math
import os
import signal
import time

import numpy as np
import torch
from ultralytics import YOLO

from .ambulance import AmbulanceScorer
from .capture import LatestFrameReader
from .logger import DetectionLogger, now_iso
from .publisher import CloudPublisher

log = logging.getLogger("reflex")

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO ids
CLIP_CLASSES = {"car", "bus", "truck"}  # an ambulance is detected as one of these
DROP_TRACK_S = 5.0  # forget a vehicle track unseen this long
LOST_AMBULANCE_S = 1.0  # an ambulance track unseen this long is "lost" ...
REID_S = 10.0  # ... and a new ambulance near it within this window reuses its id
REID_DIST = 0.2  # as a fraction of the frame diagonal


def env(name, default=None, cast=str):
    v = os.environ.get(name, "")
    if v == "":
        if default is None:
            raise SystemExit(f"missing environment variable {name}")
        return default
    return cast(v)


class Track:
    __slots__ = ("ema", "hits", "scored_at", "last_seen", "amb_id", "box")

    def __init__(self):
        self.ema = None
        self.hits = 0
        self.scored_at = None
        self.last_seen = 0.0
        self.amb_id = None
        self.box = None


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    source = env("SOURCE", "cam1")
    yolo_path = os.path.join(env("MODEL_DIR", "/models"), env("YOLO_MODEL", "yolo11s.pt"))
    imgsz = env("YOLO_IMGSZ", 960, int)
    det_conf = env("DET_CONF", 0.3, float)
    clip_every = env("CLIP_EVERY", 3, int)
    amb_thr = env("AMB_THRESHOLD", 0.6, float)
    amb_hits = env("AMB_MIN_HITS", 2, int)
    ema_a = env("AMB_EMA", 0.5, float)
    min_crop = env("MIN_CROP_PX", 40, int)
    snap_period = env("SNAPSHOT_PERIOD_S", 1.0, float)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log.warning("CUDA not available, running on CPU (slow)")
    yolo = YOLO(yolo_path)
    scorer = AmbulanceScorer(env("CLIP_MODEL", "openai/clip-vit-base-patch16"), device)
    quant = "fp16" if device == "cuda" else None
    warm = np.zeros((720, 1280, 3), np.uint8)
    yolo.predict(warm, imgsz=imgsz, quantize=quant, device=device, verbose=False)
    scorer.score(warm, [[0, 0, 224, 224]])
    log.info("models ready on %s: %s imgsz=%d, CLIP %s", device, yolo_path, imgsz, scorer.model.name_or_path)

    pub = CloudPublisher(env("HUB_URL"), env("RETINA_INGEST_TOKEN"), env("SPOOL_DIR", "/app/spool"))
    dlog = DetectionLogger(env("LOG_DIR", "/app/logs"), source)
    reader = LatestFrameReader(env("RTSP_URL", "rtsp://127.0.0.1:8554/cam1"))

    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    tracks = {}
    lost = []  # [amb_id, (cx, cy), t_lost]
    next_amb = 1
    seq = frame_no = 0
    last_snap = 0.0
    stat_t, stat_n, stat_lat = time.time(), 0, 0.0

    while running:
        got = reader.get(seq, timeout=5.0)
        if got is None:
            log.warning("no frames from the relay for 5 s")
            continue
        frame, ts, seq = got
        frame_no += 1
        h, w = frame.shape[:2]
        diag = math.hypot(w, h)

        r = yolo.track(frame, persist=True, tracker="bytetrack.yaml", classes=list(VEHICLES), conf=det_conf,
                       imgsz=imgsz, quantize=quant, device=device, verbose=False)[0]
        dets = []
        if r.boxes.id is not None:
            for tid, cls, conf, xyxy in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(),
                                            r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
                box = [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]
                dets.append((tid, VEHICLES[cls], conf, box))

        # CLIP-score new tracks, candidates (every frame) and everything else every CLIP_EVERY frames.
        to_score = []
        for tid, name, _, box in dets:
            t = tracks.setdefault(tid, Track())
            t.last_seen, t.box = ts, box
            if name not in CLIP_CLASSES or min(box[2] - box[0], box[3] - box[1]) < min_crop:
                continue
            candidate = t.amb_id is None and t.hits > 0
            if t.scored_at is None or candidate or frame_no - t.scored_at >= clip_every:
                to_score.append((t, box))
        new_ids = []
        for (t, box), s in zip(to_score, scorer.score(frame, [b for _, b in to_score])):
            t.ema = s if t.ema is None else ema_a * s + (1 - ema_a) * t.ema
            t.hits = t.hits + 1 if s >= amb_thr else 0
            t.scored_at = frame_no
            if t.amb_id is None and t.hits >= amb_hits and t.ema >= amb_thr:
                cx, cy = center(box)
                match = next((l for l in lost if ts - l[2] <= REID_S
                              and math.hypot(cx - l[1][0], cy - l[1][1]) <= REID_DIST * diag), None)
                if match:
                    lost.remove(match)
                    t.amb_id = match[0]
                else:
                    t.amb_id = next_amb
                    next_amb += 1
                    new_ids.append(t.amb_id)

        # Expire tracks; remember where ambulances were last seen.
        for tid in [tid for tid, t in tracks.items() if ts - t.last_seen > LOST_AMBULANCE_S]:
            t = tracks[tid]
            if t.amb_id is not None:
                lost.append([t.amb_id, center(t.box), t.last_seen])
                t.amb_id = None
            if ts - t.last_seen > DROP_TRACK_S:
                del tracks[tid]
        lost = [l for l in lost if ts - l[2] <= REID_S]

        vehicles, counts = [], {n: 0 for n in VEHICLES.values()}
        for tid, name, conf, box in dets:
            t = tracks[tid]
            counts[name] += 1
            vehicles.append({"track_id": tid, "class": name, "conf": round(conf, 3), "bbox": box,
                             "ambulance_score": None if t.ema is None else round(t.ema, 3),
                             "is_ambulance": t.amb_id is not None, "ambulance_id": t.amb_id})
        amb = [v for v in vehicles if v["is_ambulance"]]
        scores = [v["ambulance_score"] for v in vehicles if v["ambulance_score"] is not None]

        def record(event):
            return {
                "timestamp": now_iso(ts), "source": source, "event": event, "frame_size": [w, h],
                "emergency_detection": {
                    "ambulance_detected": bool(amb),
                    "new_ambulance_ids": new_ids if event == "ambulance_detected" else [],
                    "ambulance_ids": sorted({v["ambulance_id"] for v in amb}),
                    "ambulance_track_ids": [v["track_id"] for v in amb],
                    "max_ambulance_score": max(scores, default=0.0),
                    "siren_audio_detected": None,
                },
                "traffic": {"total_vehicles": len(vehicles), "counts": counts},
                "vehicles": vehicles,
            }

        if new_ids:
            rec = record("ambulance_detected")
            pub.publish(rec)
            dlog.write(rec)
            log.info("AMBULANCE new ids %s (score %.2f)", new_ids, rec["emergency_detection"]["max_ambulance_score"])
        if ts - last_snap >= snap_period:
            rec = record("snapshot")
            pub.publish(rec)
            dlog.write(rec)
            last_snap = ts

        stat_n += 1
        stat_lat += time.time() - ts
        if time.time() - stat_t >= 10:
            dt = time.time() - stat_t
            gpu = torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else 0
            log.info("%.1f fps, frame-to-result %.0f ms, %dx%d, GPU %.0f MiB, hub sent=%d queued=%d",
                     stat_n / dt, 1000 * stat_lat / stat_n, w, h, gpu, pub.sent, pub.pending())
            stat_t, stat_n, stat_lat = time.time(), 0, 0.0

    log.info("stopping")
    reader.stop()
    pub.close()
    dlog.close()


if __name__ == "__main__":
    main()

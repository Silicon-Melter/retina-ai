"""Re-fill the "1654 boxes" project's unlabeled tasks with better boxes, so the annotator draws fewer by hand.

    python scripts/prefill_boxes.py --token <token>

D-FINE-X on the full frame plus the lane area enlarged 3x (cars, trucks, buses, motorcycles, score >= 0.4), and
Grounding DINO on the full frame for motorcycles only (score >= 0.2); one box per vehicle (class-agnostic NMS).
Tested 2026-10-28 on the 26 hand-boxed frames: motorcycles found 13/67 -> 37/67 vs the D-FINE-M pre-fill.
Tasks that already have an annotation keep theirs. Boxes go to data/det/prefill/1654.parquet.
"""
import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd
import requests
import torch
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.detect import Detector  # noqa: E402
from perception.lanes import load  # noqa: E402
from labelstudio import BOXES, prefill  # noqa: E402

LANE_AREA = (90, 110, 270, 288)  # reference coords, around all 4 lanes
SCALE = 3


class GroundingDino:
    def __init__(self, rid="IDEA-Research/grounding-dino-base"):
        self.p = AutoProcessor.from_pretrained(rid)
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(rid).cuda().eval()

    @torch.no_grad()
    def motorcycles(self, im, thresh=0.2):
        x = self.p(images=im[:, :, ::-1].copy(), text="motorcycle.", return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.m(**x)
        r = self.p.post_process_grounded_object_detection(out, x.input_ids, threshold=thresh, text_threshold=thresh,
                                                          target_sizes=[im.shape[:2]])[0]
        return [("motorcycle", s, *b) for s, b in zip(r["scores"].tolist(), r["boxes"].tolist())]


def boxes(dfine, gdino, im, dx, dy):
    x0, y0, x1, y1 = LANE_AREA
    x0, x1 = int(max(0, x0 + dx)), int(min(im.shape[1], x1 + dx))
    y0, y1 = int(max(0, y0 + dy)), int(min(im.shape[0], y1 + dy))
    crop = cv2.resize(im[y0:y1, x0:x1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    full, big = dfine([im, crop], thresh=0.4)
    d = full + [(c, s, a / SCALE + x0, b / SCALE + y0, e / SCALE + x0, g / SCALE + y0) for c, s, a, b, e, g in big]
    d += gdino.motorcycles(im)
    if not d:
        return []
    keep = nms(torch.tensor([r[2:] for r in d], dtype=torch.float32), torch.tensor([float(r[1]) for r in d]), 0.4)
    return [d[i] for i in keep.tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--token", required=True)
    args = ap.parse_args()

    cfg = load(args.labels.name)
    fr = pd.read_csv(args.labels / "frames.csv")
    fb = fr[fr.box == 1]
    dfine, gdino = Detector("dfine_x"), GroundingDino()
    rows = [(f, *r) for f, dx, dy in zip(fb.image, fb.dx, fb.dy)
            for r in boxes(dfine, gdino, cv2.imread(str(args.labels / "frames" / f)), dx, dy)]
    det = pd.DataFrame(rows, columns=["image", "cls", "score", "x1", "y1", "x2", "y2"])
    out = Path("data/det/prefill") / f"{args.labels.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    det.to_parquet(out)
    pre = prefill(det, fr, cfg)

    s = requests.Session()
    s.headers["Authorization"] = f"Token {args.token}"
    pid = next(p["id"] for p in s.get(f"{args.url}/api/projects", params={"page_size": 100}).json()["results"]
               if p["title"] == BOXES)
    tasks = s.get(f"{args.url}/api/tasks", params={"project": pid, "page_size": 1000}).json()["tasks"]
    n = 0
    for t in tasks:
        if t["total_annotations"]:
            continue
        for p in s.get(f"{args.url}/api/predictions", params={"task": t["id"]}).json():
            s.delete(f"{args.url}/api/predictions/{p['id']}").raise_for_status()
        s.post(f"{args.url}/api/predictions", json={"task": t["id"], "model_version": "prefill",
                                                    "result": pre[t["data"]["frame"]]}).raise_for_status()
        n += 1
    s.patch(f"{args.url}/api/projects/{pid}", json={"model_version": "prefill"}).raise_for_status()
    print(f"{len(det)} boxes on {len(fb)} frames -> {out}; re-filled {n} unlabeled tasks in project {pid}")


if __name__ == "__main__":
    main()

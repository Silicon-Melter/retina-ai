"""Fine-tune the VisDrone D-FINE checkpoint on our hand boxes (camera 1654), single GPU.

    python scripts/finetune.py --init data/models/dfine_x_visdrone --train-days 2026-10-18 --out data/models/dfine_x_ft_18

Annotators boxed only vehicles inside the lanes, so every frame goes through lane_mask first: the rest of the frame is
grey and never teaches the model that unlabeled vehicles are background. Same loop as the VisDrone fine-tune.
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.lanes import lane_mask, load  # noqa: E402

CLS2COCO = {"car": "car", "motorcycle": "motorbike", "bus": "bus", "truck": "truck"}


class BoxFrames(torch.utils.data.Dataset):
    def __init__(self, labels, cfg, days, cls2id):
        frames = pd.read_csv(labels / "frames.csv")
        boxes = pd.read_csv(labels / "boxes.csv")
        frames = frames[frames.day.isin(days) & frames.image.isin(boxes.image)].reset_index(drop=True)
        self.items = []
        for _, fr in frames.iterrows():
            img = lane_mask(cv2.imread(str(labels / "frames" / fr.image)), cfg, (fr.dx, fr.dy))[:, :, ::-1]
            b = boxes[boxes.image == fr.image]
            self.items.append((img, b[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), np.array([cls2id[c] for c in b.cls])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, b, c = self.items[i]
        h, w = img.shape[:2]
        b = b.copy()
        if random.random() < 0.5:
            img = img[:, ::-1]
            b[:, [0, 2]] = w - b[:, [2, 0]]
        s = random.uniform(0.8, 1.2)  # scale about the centre, grey padding / crop back to the frame size
        M = np.array([[s, 0, w / 2 * (1 - s)], [0, s, h / 2 * (1 - s)]], np.float32)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        b = b * s + np.array([M[0, 2], M[1, 2]] * 2, np.float32)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
        keep = ((b[:, 2] - b[:, 0]) >= 2) & ((b[:, 3] - b[:, 1]) >= 2)
        b, c = b[keep], c[keep]
        img = img.astype(np.float32)
        img = (img - 128) * random.uniform(0.8, 1.2) + 128 + random.uniform(-25, 25)  # contrast, brightness
        img = img.clip(0, 255).astype(np.uint8)
        ann = [{"bbox": [x1, y1, x2 - x1, y2 - y1], "category_id": int(k), "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0}
               for (x1, y1, x2, y2), k in zip(b.tolist(), c)]
        return img, {"image_id": i, "annotations": ann}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--train-days", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50, help="optimizer steps")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-steps", type=int, help="stop early (smoke test)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    log_f = open(a.out / "train.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    dev = torch.device("cuda")
    model = AutoModelForObjectDetection.from_pretrained(a.init).to(dev)
    processor = AutoImageProcessor.from_pretrained(a.init, size={"height": a.imgsz, "width": a.imgsz})
    name2id = {v: k for k, v in model.config.id2label.items()}
    cls2id = {c: name2id[m] for c, m in CLS2COCO.items()}
    cfg = load(a.labels.name)
    ds = BoxFrames(a.labels, cfg, a.train_days, cls2id)
    per_class = pd.Series([model.config.id2label[k] for _, _, c in ds.items for k in c]).value_counts().to_dict()
    log(f"train frames {len(ds)} (days {a.train_days}), boxes per class: {per_class}")
    log(f"args {vars(a)}")

    def collate(batch):
        enc = processor(images=[b[0] for b in batch], annotations=[b[1] for b in batch], return_tensors="pt")
        return enc["pixel_values"], enc["labels"]

    loader = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, drop_last=len(ds) >= a.bs, collate_fn=collate)
    total = len(loader) * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)

    bb, rest = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (bb if n.startswith("model.backbone.") else rest).append((n, p))

    def groups(params, lr):
        dec = [p for n, p in params if p.ndim > 1 and "norm" not in n]
        nodec = [p for n, p in params if not (p.ndim > 1 and "norm" not in n)]
        return [{"params": dec, "lr": lr, "weight_decay": a.wd, "base_lr": lr},
                {"params": nodec, "lr": lr, "weight_decay": 0.0, "base_lr": lr}]

    opt = torch.optim.AdamW(groups(bb, a.lr_backbone) + groups(rest, a.lr), betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda")

    def set_lr(step):
        f = (step + 1) / a.warmup if step < a.warmup else max(0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, total - a.warmup))), 0.01)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f

    model.train()
    step, t0, run, nrun = 0, time.time(), 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    done = False
    for ep in range(a.epochs):
        for x, ys in loader:
            labels = [{"class_labels": y["class_labels"].to(dev), "boxes": y["boxes"].to(dev)} for y in ys]
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(pixel_values=x.to(dev), labels=labels)
            if not torch.isfinite(out.loss):
                log(f"non-finite loss at step {step}, skipping")
                opt.zero_grad(set_to_none=True)
                continue
            set_lr(step)
            scaler.scale(out.loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            run += out.loss.item()
            nrun += 1
            if step % 10 == 0:
                log(f"ep {ep} step {step}/{total} loss {run / nrun:.3f} lr {opt.param_groups[2]['lr']:.2e} "
                    f"mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G {(time.time() - t0) / step:.2f}s/step")
                run, nrun = 0.0, 0
            if step >= total:
                done = True
                break
        if done:
            break
    torch.cuda.synchronize()
    log(f"finished {step} steps in {time.time() - t0:.0f}s ({(time.time() - t0) / max(step, 1):.2f}s/step), "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    model.save_pretrained(a.out)
    processor.save_pretrained(a.out)
    log(f"saved -> {a.out}")


if __name__ == "__main__":
    main()

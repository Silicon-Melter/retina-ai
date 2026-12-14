"""Per-frame detector latency at batch 1, FP16, pre- and post-processing included, on real 1654 frames.

    python scripts/bench_detect.py --model rtdetr_v2_r18
Prints p50/p95 ms, frames per second and peak VRAM, with the GPU name.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.detect import MODELS, Detector  # noqa: E402
from perception.frames import read_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--cam", default="1654")
    ap.add_argument("--day", default="2026-10-17")
    ap.add_argument("--from", dest="t_from", default="08:00")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    imgs = [im for _, (_, _, im) in zip(range(args.n + 20), read_frames(args.cam, args.day, args.t_from))]
    det = Detector(args.model)
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for i, im in enumerate(imgs):
        t0 = time.perf_counter()
        det([im])
        torch.cuda.synchronize()
        if i >= 20:  # the first 20 are warm-up
            ms.append((time.perf_counter() - t0) * 1000)
    p50, p95 = np.percentile(ms, [50, 95])
    print(f"{args.model} on {torch.cuda.get_device_name()}: p50 {p50:.1f} ms, p95 {p95:.1f} ms, "
          f"{1000 / np.mean(ms):.1f} fps, peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB ({len(ms)} frames)")


if __name__ == "__main__":
    main()

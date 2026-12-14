"""Draw saved SAM masks as translucent class-coloured overlays with a thin outline, no boxes (local demo picture).

    python scripts/draw_seg.py --seg sam21_box --image 2026-10-19_162510_161.jpg [--thresh 0.3 --dedupe]
Reads data/seg/<seg>/<image>.npz and data/labels/1654/frames/<image>; writes data/demo/seg_<image>.png (3x upscale).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.segment import MASK_INSIDE, MASK_IOU, mask_dedupe  # noqa: E402

BGR = {"car": (80, 200, 60), "motorcycle": (0, 140, 255), "bus": (230, 120, 30), "truck": (200, 40, 200)}
SCALE = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--image", required=True, nargs="+")
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--dedupe", action="store_true")
    ap.add_argument("--mask-iou", type=float, default=MASK_IOU)
    ap.add_argument("--inside", type=float, default=MASK_INSIDE)
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--prefix", default="seg_", help="output file prefix under data/demo")
    ap.add_argument("--wide", action="store_true", help="resize the result to 16:9 (BMA squeezes 16:9 into 352x288)")
    args = ap.parse_args()
    for name in args.image:
        z = np.load(Path("data/seg") / args.seg / (name + ".npz"), allow_pickle=True)  # our own file
        masks = list(np.unpackbits(z["bits"], axis=-1)[..., :z["w"]].astype(bool))
        dets = [(c, float(s), 0, 0, 0, 0) for c, s in zip(z["cls"], z["score"])]
        keep = [i for i, d in enumerate(dets) if d[1] >= args.thresh]
        dets, masks = [dets[i] for i in keep], [masks[i] for i in keep]
        if args.dedupe:
            dets, masks = mask_dedupe(dets, masks, args.mask_iou, args.inside)
        img = cv2.imread(str(args.labels / "frames" / name))
        img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        layer = img.copy()
        outlines = []
        for d, m in sorted(zip(dets, masks), key=lambda t: t[1].sum(), reverse=True):  # small masks on top
            big = cv2.resize(m.astype(np.uint8) * 255, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR) > 127
            layer[big] = BGR[d[0]]
            cs, _ = cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            outlines.append((cs, BGR[d[0]]))
        img = cv2.addWeighted(layer, 0.45, img, 0.55, 0)
        for cs, col in outlines:
            cv2.drawContours(img, cs, -1, tuple(int(v * 0.6) for v in col), 1, cv2.LINE_AA)
        if args.wide:
            img = cv2.resize(img, (img.shape[0] * 16 // 9, img.shape[0]), interpolation=cv2.INTER_CUBIC)
        out = Path("data/demo") / f"{args.prefix}{Path(name).stem}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        print(f"{len(dets)} masks -> {out}")


if __name__ == "__main__":
    main()

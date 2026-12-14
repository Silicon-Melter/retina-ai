"""Score a detector's queue lengths against the hand counts (the gate), plus diagnostics.

    python scripts/eval_queue.py --det dfine_m --labels data/labels/1654
Gate: queue_len abs error per lane at P90 <= 2 on primary (non-skipped) frames. Also reported: score-threshold
sweep, MAE by condition and rain, annotator disagreement on double frames, and AP50 per
class (with small-motorcycle recall) on the box frames. Writes data/reports/eval_<det>_<date>.md and prints it.
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.lanes import inside, load  # noqa: E402
from perception.metrics import ap50, match  # noqa: E402
from perception.queue import frame_states  # noqa: E402
from perception.view import unshift  # noqa: E402

THRESHOLDS = [0.3, 0.4, 0.5, 0.6]
SMALL = 16 * 16  # px^2, frame pixels


def predict(det, fr, cfg, thresh):
    """Per frame and lane: predicted queue_len and motorcycles."""
    det = det[det.score >= thresh]
    by = {k: list(g[["cls", "score", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)) for k, g in det.groupby("image")}
    rows = []
    for f, dx, dy in zip(fr.image, fr.dx, fr.dy):
        for s in frame_states(by.get(f, []), cfg, (dx, dy), f):
            rows.append((f, s.lane_id, s.queue_len, s.motorcycles))
    return pd.DataFrame(rows, columns=["image", "lane", "p_queue", "p_moto"])


def in_lanes(rows, fr, cfg):
    """Keep (image, cls, score, box) rows whose bottom-centre, back in reference coordinates, is inside a lane."""
    off = fr.set_index("image")[["dx", "dy"]]
    keep = []
    for r in rows:
        _, _, x1, _, x2, y2 = unshift([("", 0, *r[3])], tuple(off.loc[r[0]]))[0]
        keep.append(any(inside(lane.polygon, (x1 + x2) / 2, y2) for lane in cfg["lanes"]))
    return [r for r, k in zip(rows, keep) if k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--thresh", type=float, default=None, help="score threshold; default: best P90 in the sweep")
    args = ap.parse_args()

    cam = args.labels.name
    cfg = load(cam)
    fr = pd.read_csv(args.labels / "frames.csv")
    det = pd.read_parquet(Path("data/det") / args.det / f"{cam}.parquet")
    q = pd.read_csv(args.labels / "queue_counts.csv", dtype={"lane": str})
    gt = q[(q.source == "primary") & (q.skip == 0)].drop_duplicates(["image", "lane"])
    gt = gt.merge(fr[["image", "condition"]], on="image")
    out = [f"# Queue eval: {args.det} on {cam} view B, {dt.date.today()}", "",
           f"{gt.image.nunique()} hand-counted frames ({q[q.skip == 1].image.nunique()} skipped). "
           f"Detector latency: see README.md (RTX 3060 Ti).", ""]

    def errors(thresh):
        m = gt.merge(predict(det, fr, cfg, thresh), on=["image", "lane"])
        m["err"] = (m.p_queue - m.queue_len).abs()
        return m

    sweep = {t: errors(t) for t in THRESHOLDS}
    p90 = {t: m.groupby("lane").err.quantile(0.9).max() for t, m in sweep.items()}
    thresh = args.thresh or min(p90, key=p90.get)
    out += ["## Threshold sweep (worst lane's P90 error)", "", "| score >= | worst-lane P90 |", "|---|---|"]
    out += [f"| {t} | {v:.1f} |" for t, v in p90.items()] + [""]

    m = sweep.get(thresh, None)
    if m is None:
        m = errors(thresh)
    per_lane = m.groupby("lane").agg(p90=("err", lambda e: e.quantile(0.9)), mae=("err", "mean"),
                                     bias=("p_queue", "mean"), gt=("queue_len", "mean"), n=("err", "size"))
    per_lane["bias"] -= per_lane.pop("gt")
    passed = (per_lane.p90 <= 2).all()
    exact = m[m.est == 0].groupby("lane").err.quantile(0.9)
    out += [f"## Gate at score >= {thresh}: {'PASS' if passed else 'FAIL'}", "",
            f"Without the {m[m.est == 1].image.nunique()} frames counted as estimates: worst-lane P90 "
            f"{exact.max():.1f} ({'PASS' if (exact <= 2).all() else 'FAIL'}).", "",
            "| lane | P90 abs error | MAE | bias (pred - true) | frames |", "|---|---|---|---|---|"]
    out += [f"| {l} | {r.p90:.1f} | {r.mae:.2f} | {r.bias:+.2f} | {int(r.n)} |" for l, r in per_lane.iterrows()] + [""]

    m = m.merge(gt[["image", "lane", "rain"]].rename(columns={"rain": "r"}), on=["image", "lane"])
    m["group"] = m.condition + np.where(m.r == 1, " (rain)", "")
    out += ["## MAE by condition", "", "| condition | MAE | P90 | lane-frames |", "|---|---|---|---|"]
    out += [f"| {c} | {g.err.mean():.2f} | {g.err.quantile(0.9):.1f} | {len(g)} |" for c, g in m.groupby("group")]
    out += ["", f"Motorcycles in queue: MAE {(m.p_moto - m.motorcycles).abs().mean():.2f}, "
            f"bias {(m.p_moto - m.motorcycles).mean():+.2f}.", ""]

    dbl = q[q.source == "double"].merge(q[q.source == "primary"], on=["image", "lane"], suffixes=("_2", "_1"))
    dbl = dbl[(dbl.skip_1 == 0) & (dbl.skip_2 == 0)]
    if len(dbl):
        d = (dbl.queue_len_1 - dbl.queue_len_2).abs()
        out += [f"## Annotator agreement ({dbl.image.nunique()} double frames)", "",
                f"queue_len disagreement P90 {d.quantile(0.9):.1f} (must be <= 1), mean {d.mean():.2f}.", ""]

    bx_path = args.labels / "boxes.csv"
    if bx_path.exists():
        bx = pd.read_csv(bx_path)
        frames = set(bx.image)
        gts_all = in_lanes([(r.image, r.cls, 1, (r.x1, r.y1, r.x2, r.y2)) for r in bx.itertuples()], fr, cfg)
        dd = det[det.image.isin(frames)]
        preds_all = in_lanes([(r.image, r.cls, r.score, (r.x1, r.y1, r.x2, r.y2)) for r in dd.itertuples()], fr, cfg)
        out += [f"## Detection AP50 inside the lanes ({len(frames)} box frames; diagnosis only)", "",
                "| class | AP50 | boxes | recall at score >= thresh |", "|---|---|---|---|"]
        for c in ["car", "motorcycle", "bus", "truck"]:
            g = {}
            for img, cls, _, b in gts_all:
                if cls == c:
                    g.setdefault(img, []).append(b)
            p = [(img, s, b) for img, cls, s, b in preds_all if cls == c]
            hit = match([x for x in p if x[1] >= thresh], g)[1]
            n = sum(len(v) for v in g.values())
            rec = sum(sum(v) for v in hit.values()) / max(1, n)
            out.append(f"| {c} | {ap50(p, g):.2f} | {n} | {rec:.2f} |")
        g = {}
        for img, cls, _, b in gts_all:
            if cls == "motorcycle" and (b[2] - b[0]) * (b[3] - b[1]) < SMALL:
                g.setdefault(img, []).append(b)
        hit = match([(img, s, b) for img, cls, s, b in preds_all if cls == "motorcycle" and s >= thresh], g)[1]
        n = sum(len(v) for v in g.values())
        out += ["", f"Small motorcycles (< 16x16 px): {n} boxes, recall {sum(sum(v) for v in hit.values()) / max(1, n):.2f}.", ""]

    rep = Path("data/reports") / f"eval_{args.det}_{dt.date.today()}.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"-> {rep}")


if __name__ == "__main__":
    main()

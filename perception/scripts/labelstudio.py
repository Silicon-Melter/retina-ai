"""Label Studio projects for the labeling sample (rules: docs/labeling.md). Everything stays on this PC.

    python scripts/labelstudio.py tasks                      # lane overlays + task files under data/labelstudio
    python scripts/labelstudio.py setup --token <token>      # create the 3 projects in a running Label Studio
    python scripts/labelstudio.py gaps --token <token>       # extra project: 30 evening + 30 night frames not yet counted
    python scripts/labelstudio.py gap_boxes --token <token>  # extra box project: evening-peak frames first, then night
    python scripts/labelstudio.py export --token <token>     # -> data/labels/1654/queue_counts.csv, boxes.csv

Projects: "1654 queue" (all frames), "1654 queue, second annotator" (the double frames) and "1654 boxes" (the box
frames, pre-filled with the detector's boxes at score >= 0.4 inside the lanes). Start Label Studio with
deploy/label-studio.sh; the API token is in data/labelstudio/admin.env.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perception.lanes import draw, inside, load  # noqa: E402
from perception.view import unshift  # noqa: E402

ROOT = Path("data/labelstudio")
SCALE = 3
CLASSES = ["car", "motorcycle", "bus", "truck"]
QUEUE, DOUBLE, BOXES = "1654 queue", "1654 queue, second annotator", "1654 boxes"
GAPS = "1654 queue, evening and night"
GAP_BOXES = "1654 boxes, evening first"


def queue_config(lane_ids):
    lanes = "".join(f"""
    <View style="display:inline-block; margin-right:2em">
      <Header value="Lane {i}" size="5"/>
      <Text name="tq{i}" value="Queue: all vehicles"/>
      <Number name="q{i}" toName="img" min="0" hint="queue_len; empty = same as motorcycles"/>
      <Text name="tm{i}" value="of which motorcycles"/>
      <Number name="m{i}" toName="img" min="0" hint="motorcycles in the queue; empty = 0"/>
    </View>""" for i in lane_ids)
    return f"""<View>
  <Image name="img" value="$image" zoom="true"/>
  <View>{lanes}
  </View>
  <Choices name="rain" toName="img"><Choice value="rain"/></Choices>
  <Choices name="est" toName="img"><Choice value="estimated" hint="too dense to count exactly"/></Choices>
</View>"""


BOX_CONFIG = f"""<View>
  <Image name="img" value="$image" zoom="true"/>
  <RectangleLabels name="box" toName="img">{"".join(f'<Label value="{c}"/>' for c in CLASSES)}</RectangleLabels>
</View>"""


def prefill(det, fr, cfg):
    """{image: Label Studio rectangle results} for the box frames, from detections inside the lanes."""
    h, w = cfg["frame"][1], cfg["frame"][0]
    out = {}
    for f, dx, dy in zip(fr.image[fr.box == 1], fr.dx[fr.box == 1], fr.dy[fr.box == 1]):
        res = []
        for c, s, x1, y1, x2, y2 in det[det.image == f][["cls", "score", "x1", "y1", "x2", "y2"]].itertuples(index=False):
            _, _, rx1, _, rx2, ry2 = unshift([(c, s, x1, y1, x2, y2)], (dx, dy))[0]
            if any(inside(lane.polygon, (rx1 + rx2) / 2, ry2) for lane in cfg["lanes"]):
                res.append({"from_name": "box", "to_name": "img", "type": "rectanglelabels",
                            "original_width": w * SCALE, "original_height": h * SCALE,
                            "value": {"x": x1 / w * 100, "y": y1 / h * 100, "width": (x2 - x1) / w * 100,
                                      "height": (y2 - y1) / h * 100, "rectanglelabels": [c]}})
        out[f] = res
    return out


def tasks(args):
    cfg = load(args.labels.name)
    fr = pd.read_csv(args.labels / "frames.csv")
    out = ROOT / "files" / "overlays"
    out.mkdir(parents=True, exist_ok=True)
    for f, dx, dy in zip(fr.image, fr.dx, fr.dy):
        cv2.imwrite(str(out / f), draw(cv2.imread(str(args.labels / "frames" / f)), cfg, SCALE, (dx, dy)),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    url = lambda f: f"/data/local-files/?d=overlays/{f}"
    q = [{"data": {"image": url(f), "frame": f}} for f in fr.image]
    d = [{"data": {"image": url(f), "frame": f}} for f in fr.image[fr.double == 1]]

    det = pd.read_parquet(Path("data/det") / args.det / f"{args.labels.name}.parquet")
    pre = prefill(det[det.score >= 0.4], fr, cfg)
    b = [{"data": {"image": url(f), "frame": f}, "predictions": [{"model_version": args.det, "result": pre[f]}]}
         for f in fr.image[fr.box == 1]]
    for name, t in [("queue", q), ("double", d), ("boxes", b)]:
        (ROOT / f"tasks_{name}.json").write_text(json.dumps(t))
    (ROOT / "config_queue.xml").write_text(queue_config([lane.id for lane in cfg["lanes"]]))
    (ROOT / "config_boxes.xml").write_text(BOX_CONFIG)
    print(f"{len(fr)} overlays, tasks: queue {len(q)}, double {len(d)}, boxes {len(b)} "
          f"({sum(len(t['predictions'][0]['result']) for t in b)} pre-filled boxes) -> {ROOT}")


def api(args):
    s = requests.Session()
    s.headers["Authorization"] = f"Token {args.token}"
    return lambda method, path, **kw: s.request(method, args.url + path, **kw)


def create(call, title, config, tasks_json):
    r = call("POST", "/api/projects", json={"title": title, "label_config": (ROOT / config).read_text()})
    r.raise_for_status()
    pid = r.json()["id"]
    call("POST", "/api/storages/localfiles", json={
        "project": pid, "title": "overlays", "path": str((ROOT / "files" / "overlays").resolve()),
        "use_blob_urls": True}).raise_for_status()
    r = call("POST", f"/api/projects/{pid}/import", data=tasks_json, headers={"Content-Type": "application/json"})
    r.raise_for_status()
    print(f"project {pid} '{title}': {r.json().get('task_count')} tasks")


def setup(args):
    call = api(args)
    for title, config, name in [(QUEUE, "config_queue.xml", "queue"), (DOUBLE, "config_queue.xml", "double"),
                                (BOXES, "config_boxes.xml", "boxes")]:
        create(call, title, config, (ROOT / f"tasks_{name}.json").read_bytes())


def gaps(args):
    """Project GAPS: --n unlabeled frames per missing condition (evening and night), across all days, shuffled."""
    call = api(args)
    pid = {p["title"]: p["id"] for p in call("GET", "/api/projects", params={"page_size": 100}).json()["results"]}[QUEUE]
    done = {t["data"]["frame"] for t in call("GET", f"/api/projects/{pid}/export", params={"exportType": "JSON"}).json()
            if t["annotations"]}
    fr = pd.read_csv(args.labels / "frames.csv")
    fr = fr[fr.condition.isin(["pm_peak", "night"]) & ~fr.image.isin(done)]
    pick = fr.groupby("condition").sample(args.n, random_state=0).sample(frac=1, random_state=0)
    print(pick.groupby(["condition", "day"]).size().to_string())
    t = [{"data": {"image": f"/data/local-files/?d=overlays/{f}", "frame": f}} for f in pick.image]
    create(call, GAPS, "config_queue.xml", json.dumps(t).encode())


def gap_boxes(args):
    """Project GAP_BOXES: box frames not yet boxed, evening peak first then night (each shuffled), pre-filled from
    data/det/prefill (scripts/prefill_boxes.py). Fine-tuning needs these: the detector fails in evening jams."""
    call = api(args)
    pid = {p["title"]: p["id"] for p in call("GET", "/api/projects", params={"page_size": 100}).json()["results"]}[BOXES]
    done = {t["data"]["frame"] for t in call("GET", f"/api/projects/{pid}/export", params={"exportType": "JSON"}).json()
            if t["annotations"]}
    fr = pd.read_csv(args.labels / "frames.csv")
    fr = fr[(fr.box == 1) & ~fr.image.isin(done)]
    pre = prefill(pd.read_parquet(Path("data/det/prefill") / f"{args.labels.name}.parquet"), fr, load(args.labels.name))
    order = [fr[fr.condition == c].sample(frac=1, random_state=0) for c in ["pm_peak", "night"]]
    t = [{"data": {"image": f"/data/local-files/?d=overlays/{f}", "frame": f},
          "predictions": [{"model_version": "prefill", "result": pre[f]}]} for o in order for f in o.image]
    print(" then ".join(f"{len(o)} {o.condition.iloc[0]}" for o in order if len(o)))
    create(call, GAP_BOXES, "config_boxes.xml", json.dumps(t).encode())


def export(args):
    call = api(args)
    projects = {p["title"]: p["id"] for p in call("GET", "/api/projects", params={"page_size": 100}).json()["results"]}
    users = {u["id"]: u["email"] for u in call("GET", "/api/users").json()}
    cfg = load(args.labels.name)
    w, h = cfg["frame"]
    rows, boxes = [], []
    for title, source in [(QUEUE, "primary"), (GAPS, "primary"), (DOUBLE, "double")]:
        if title not in projects:
            continue
        for t in call("GET", f"/api/projects/{projects[title]}/export", params={"exportType": "JSON"}).json():
            for a in t["annotations"]:
                who = users.get(a["completed_by"], a["completed_by"])
                if a.get("was_cancelled"):
                    rows.append((t["data"]["frame"], who, source, None, None, None, 0, 0, 1))
                    continue
                v = {r["from_name"]: r["value"] for r in a["result"]}
                rain, est = int("rain" in v), int("est" in v)
                for lane in cfg["lanes"]:
                    i = lane.id
                    # empty fields: motorcycles -> 0; total -> the motorcycle count (0 when both are empty)
                    m = v.get(f"m{i}", {}).get("number", 0)
                    rows.append((t["data"]["frame"], who, source, i, v.get(f"q{i}", {}).get("number", m), m, rain, est, 0))
    for t in [t for title in (BOXES, GAP_BOXES) if title in projects
              for t in call("GET", f"/api/projects/{projects[title]}/export", params={"exportType": "JSON"}).json()]:
        for a in t["annotations"]:
            who = users.get(a["completed_by"], a["completed_by"])
            for r in a["result"]:
                v = r["value"]
                x1, y1 = v["x"] / 100 * w, v["y"] / 100 * h
                boxes.append((t["data"]["frame"], who, v["rectanglelabels"][0], x1, y1,
                              x1 + v["width"] / 100 * w, y1 + v["height"] / 100 * h))
    q = pd.DataFrame(rows, columns=["image", "annotator", "source", "lane", "queue_len", "motorcycles", "rain",
                                    "est", "skip"])
    bx = pd.DataFrame(boxes, columns=["image", "annotator", "cls", "x1", "y1", "x2", "y2"])
    q.to_csv(args.labels / "queue_counts.csv", index=False)
    bx.to_csv(args.labels / "boxes.csv", index=False)
    print(f"queue_counts.csv: {q.image.nunique()} frames ({(q.source == 'double').sum()} double rows); "
          f"boxes.csv: {len(bx)} boxes on {bx.image.nunique()} frames -> {args.labels}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tasks", "setup", "gaps", "gap_boxes", "export"])
    ap.add_argument("--labels", type=Path, default=Path("data/labels/1654"))
    ap.add_argument("--det", default="dfine_m", help="detector whose boxes pre-fill the box project")
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--token")
    ap.add_argument("--n", type=int, default=30, help="gaps: frames per missing condition")
    args = ap.parse_args()
    {"tasks": tasks, "setup": setup, "gaps": gaps, "gap_boxes": gap_boxes, "export": export}[args.cmd](args)


if __name__ == "__main__":
    main()

"""Local web UI for E4: hand-count clips, count lines + SUMO edges, locating archive cameras.
`python scripts/e4_ui.py [--port 8096]`, binds 127.0.0.1 only. Footage is served from data/ to this PC's browser, never copied."""
import argparse
import csv
import io
import os
import re
import tempfile
from pathlib import Path

import yaml
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
LINES_YAML = ROOT / "docs/e4/count_lines.yaml"
ARCHIVE_YAML = ROOT / "docs/e4/archive_cameras.yaml"
HTML = ROOT / "scripts/e4_ui.html"
CLIP_DIR = ROOT / "data/e4/handcount"
HAND_CSV = CLIP_DIR / "handcounts.csv"
EVENTS_DIR = CLIP_DIR / "events"
VIEWS_DIR = ROOT / "data/e4/views"
PEEK_DIR = ROOT / "data/bma_archive/peek"
NET_PATH = Path(__file__).resolve().parents[2] / "planner" / "data" / "net" / "huachiew_wide_real.net.xml"

HAND_COLS = ["line", "window", "direction", "motorcycles", "other_vehicles", "counter_person", "notes"]
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
WIN_RE = re.compile(r"^\d\d:\d\d$")
W, H = 1920, 1080

app = FastAPI()
_net = None


def _cfg():
    return yaml.safe_load(LINES_YAML.read_text())


def _safe_file(directory: Path, name: str, suffix: str) -> Path:
    if not NAME_RE.match(name) or name.startswith("."):
        raise HTTPException(404)
    p = (directory / (name + suffix)).resolve()
    if p.parent != directory.resolve() or not p.is_file():
        raise HTTPException(404)
    return p


def _atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


@app.get("/")
def index():
    return FileResponse(HTML, media_type="text/html")


@app.get("/api/config")
def config():
    cfg = _cfg()
    cams = []
    for site, s in cfg["sites"].items():
        for ch in s["channels"]:
            clips = {}
            for w in cfg.get("hand_windows", []):
                hhmm = w.replace(":", "")
                if (CLIP_DIR / f"{site}_{ch}_{hhmm}.mp4").is_file():
                    clips[hhmm] = f"/clip/{site}_{ch}_{hhmm}.mp4"
            cams.append({"site": site, "channel": ch, "frame_url": f"/frame/{site}_{ch}.jpg", "clips": clips})
    cfg["cameras"] = cams
    peek = sorted(p.stem for p in PEEK_DIR.glob("*.jpg") if not p.name.startswith("sheet")) if PEEK_DIR.is_dir() else []
    cfg["peek"] = [{"name": n, "url": f"/peek/{n}.jpg"} for n in peek]
    cfg["archive_cameras"] = (yaml.safe_load(ARCHIVE_YAML.read_text()) or {}) if ARCHIVE_YAML.is_file() else {}
    return JSONResponse(cfg)


@app.get("/frame/{name}.jpg")
def frame(name: str):
    if not NAME_RE.match(name) or name.startswith("."):
        raise HTTPException(404)
    return FileResponse(_safe_file(VIEWS_DIR / name, "00001", ".jpg"), media_type="image/jpeg")


@app.get("/clip/{name}.mp4")
def clip(name: str):
    return FileResponse(_safe_file(CLIP_DIR, name, ".mp4"), media_type="video/mp4")


@app.get("/peek/{name}.jpg")
def peek(name: str):
    return FileResponse(_safe_file(PEEK_DIR, name, ".jpg"), media_type="image/jpeg")


def _load_net():
    global _net
    if _net is None:
        import sumolib
        _net = sumolib.net.readNet(str(NET_PATH))
    return _net


@app.get("/api/edges")
def edges(site: str, r: float = 250):
    cfg = _cfg()
    if site not in cfg["sites"]:
        raise HTTPException(404, "unknown site")
    net = _load_net()
    s = cfg["sites"][site]
    x, y = net.convertLonLat2XY(s["lon"], s["lat"])
    feats = []
    for e, _d in net.getNeighboringEdges(x, y, r):
        if e.getID().startswith(":") or e.getFunction() == "internal":
            continue
        coords = [list(net.convertXY2LonLat(px, py)) for px, py in e.getShape()]
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                      "properties": {"id": e.getID(), "name": e.getName(), "lanes": e.getLaneNumber(),
                                     "speed_kmh": round(e.getSpeed() * 3.6, 1),
                                     "from": e.getFromNode().getID(), "to": e.getToNode().getID()}})
    return {"type": "FeatureCollection", "features": feats}


@app.get("/api/netbox")
def netbox():
    net = _load_net()
    x0, y0, x1, y1 = net.getBoundary()
    lo = net.convertXY2LonLat(x0, y0)
    hi = net.convertXY2LonLat(x1, y1)
    return {"south": lo[1], "west": lo[0], "north": hi[1], "east": hi[0]}


def _validate_lines(lines, sites):
    if not isinstance(lines, dict):
        raise HTTPException(422, "lines must be a mapping")
    for lid, ln in lines.items():
        def bad(msg):
            raise HTTPException(422, f"{lid}: {msg}")
        if not NAME_RE.match(str(lid)):
            bad("bad id")
        if not isinstance(ln, dict):
            bad("not a mapping")
        site = ln.get("site")
        if site not in sites:
            bad(f"unknown site {site!r}")
        if ln.get("channel") not in sites[site]["channels"]:
            bad(f"channel {ln.get('channel')!r} not in site {site}")
        pts = ln.get("line")
        if not (isinstance(pts, list) and len(pts) == 2 and all(isinstance(p, list) and len(p) == 2 for p in pts)):
            bad("line must be 2 points [x, y]")
        for px, py in pts:
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (px, py)):
                bad("point not numeric")
            if not (0 <= px <= W and 0 <= py <= H):
                bad(f"point ({px}, {py}) outside 0..{W} x 0..{H}")
        d = ln.get("directions")
        if not isinstance(d, dict) or not d:
            bad("directions empty")
        for k, v in d.items():
            if str(k) not in ("-1", "1"):
                bad(f"direction key {k!r} not -1 or 1")
            if not isinstance(v, dict) or not (v.get("sumo_edge") is None or isinstance(v.get("sumo_edge"), str)):
                bad("sumo_edge must be null or a string")


@app.put("/api/lines")
def put_lines(body: dict = Body(...)):
    lines = body.get("lines")
    text = LINES_YAML.read_text()
    data = yaml.safe_load(text)
    _validate_lines(lines, data["sites"])
    norm = {}
    for lid, ln in lines.items():
        ln = dict(ln)
        ln["directions"] = {int(k): {"sumo_edge": v.get("sumo_edge"), "note": v.get("note", "")}
                            for k, v in sorted(ln["directions"].items(), key=lambda kv: int(kv[0]))}
        ln["line"] = [[p[0], p[1]] for p in ln["line"]]
        norm[lid] = ln
    data["lines"] = norm
    head = []
    for ln in text.splitlines(keepends=True):
        if ln.strip() and not ln.lstrip().startswith("#"):
            break
        head.append(ln)
    _atomic_write(LINES_YAML, "".join(head) + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return {"ok": True, "lines": len(norm)}


def _events_path(line, window):
    if not isinstance(line, str) or not isinstance(window, str) or not NAME_RE.match(line) or not WIN_RE.match(window):
        raise HTTPException(422, "bad line or window")
    return EVENTS_DIR / f"{line}_{window.replace(':', '')}.csv"


def _read_hand_rows():
    if not HAND_CSV.is_file():
        return []
    with open(HAND_CSV, newline="") as f:
        return list(csv.DictReader(f))


@app.get("/api/hand")
def get_hand(line: str, window: str):
    p = _events_path(line, window)
    events, person = [], ""
    if p.is_file():
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                events.append({"direction": int(r["direction"]), "cls": r["cls"], "video_s": float(r["video_s"])})
                person = r.get("person", person)
    notes = ""
    for r in _read_hand_rows():
        if r["line"] == line and r["window"] == window:
            person = person or r.get("counter_person", "")
            notes = r.get("notes", "") or notes
    return {"line": line, "window": window, "person": person, "events": events, "notes": notes}


@app.put("/api/hand")
def put_hand(body: dict = Body(...)):
    line, window = body.get("line"), body.get("window")
    cfg = _cfg()
    if line not in (cfg.get("lines") or {}):
        raise HTTPException(422, "unknown line")
    p = _events_path(line, window)
    person, notes = str(body.get("person", "")), str(body.get("notes", ""))
    events = body.get("events", [])
    dirs = [int(k) for k in cfg["lines"][line]["directions"]]
    for e in events:
        if e.get("direction") not in dirs or e.get("cls") not in ("motorcycle", "other") \
                or not isinstance(e.get("video_s"), (int, float)):
            raise HTTPException(422, f"bad event {e!r}")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["direction", "cls", "video_s", "person"])
    for e in events:
        w.writerow([e["direction"], e["cls"], round(float(e["video_s"]), 3), person])
    _atomic_write(p, buf.getvalue())
    rows = _read_hand_rows()
    for d in dirs:
        mc = sum(1 for e in events if e["direction"] == d and e["cls"] == "motorcycle")
        ot = sum(1 for e in events if e["direction"] == d and e["cls"] == "other")
        new = {"line": line, "window": window, "direction": str(d), "motorcycles": str(mc),
               "other_vehicles": str(ot), "counter_person": person, "notes": notes}
        for r in rows:
            if r["line"] == line and r["window"] == window and r["direction"] == str(d):
                r.update(new)
                break
        else:
            rows.append(new)
    buf = io.StringIO()
    w = csv.DictWriter(buf, HAND_COLS, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    _atomic_write(HAND_CSV, buf.getvalue())
    return {"ok": True, "events": len(events)}


@app.put("/api/archive_cameras")
def put_archive(body: dict = Body(...)):
    names = {p.stem for p in PEEK_DIR.glob("*.jpg")} if PEEK_DIR.is_dir() else set()
    for n, v in body.items():
        if not NAME_RE.match(n) or not isinstance(v, dict):
            raise HTTPException(422, f"bad entry {n!r}")
        if n not in names:
            raise HTTPException(422, f"unknown peek frame {n!r}")
        if not all(isinstance(v.get(k), (int, float)) for k in ("lat", "lon")):
            raise HTTPException(422, f"{n}: lat/lon must be numbers")
        if v.get("in_net") not in (True, False, None):
            raise HTTPException(422, f"{n}: in_net must be true, false or null")
    out = {n: {"lat": v["lat"], "lon": v["lon"], "in_net": v.get("in_net"), "note": v.get("note", "")}
           for n, v in body.items()}
    _atomic_write(ARCHIVE_YAML, "# Archive camera positions placed in the E4 UI (coordinates only, no footage).\n"
                  + yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    return {"ok": True, "cameras": len(out)}


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8096)
    a = ap.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()

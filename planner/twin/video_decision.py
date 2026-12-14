"""Shot list of the decision video: the dense twin, one planned trip, the junctions behind the choice, the drive, and
the paired run of the rejected route.

    python -m planner.twin_demo --case CASE.json --manual --lead 60 --port 8097 &
    python -m twin.video_decision --part main --case CASE.json --out data/video/v2/frames
    (stop the twin, then the same traffic again with the ambulance on the usual route:)
    python -m planner.twin_demo --case CASE.json --manual --lead 5 --drive-candidate K --port 8097 &
    python -m twin.video_decision --part paired --case CASE.json --out data/video/v2/frames
    (twin/video_decision.sh CASE.json does all of this, then the cards and the ffmpeg montage)

K is the usual route's index in the /plan list, printed by the main part. Everything on screen comes from the twin:
the captions are built from the /plan document (the planner's own per-junction rows), never typed in advance. The
traffic is held still while the plan is explained (speed 0); the drives are timelapses. Each part writes
<out>/<part>.json (captions and numbers) for the result card.
"""
import argparse
import json
import math
import urllib.request
from pathlib import Path

from twin.record import Stage, chase, fly

CLOSE_SPEED, DRIVE_SPEED, PAIRED_SPEED, PAIRED_S = 2, 10, 10, 24


def get(base, path):
    return json.loads(urllib.request.urlopen(base + path, timeout=30).read())


def bbox_view(routes, pitch=40, bearing=0):
    """A view holding every route in the left three quarters of the frame (the plan card covers the right). At zoom
    15 and this pitch a 1280 x 720 frame holds about 0.0275 deg of longitude and 0.0224 deg of latitude here."""
    pts = [p for r in routes for p in r["path"]]
    w, e = min(p[0] for p in pts), max(p[0] for p in pts)
    s, n = min(p[1] for p in pts), max(p[1] for p in pts)
    zoom = 15 - math.log2(max((e - w) / 0.58 / 0.0275, (n - s) / 0.68 / 0.0224))
    width = 0.0275 * 2 ** (15 - zoom)
    return {"lon": (w + e) / 2 + 0.13 * width, "lat": (s + n) / 2, "zoom": zoom, "pitch": pitch, "bearing": bearing}


def at(row, zoom=18.4, pitch=58, bearing=0):
    return {"lon": row["lon"], "lat": row["lat"], "zoom": zoom, "pitch": pitch, "bearing": bearing}


def n(x, unit):
    return f"{x:.0f} {unit}{'' if round(x) == 1 else 's'}"


def busiest(route):
    """The route's signal with the most queued vehicles per lane the ambulance can use."""
    return max(route["why"], key=lambda w: w["queue_veh"] / w["lanes"])


def describe(row, total):
    text = (f"signal {row['cp'] + 1} of {total}: {n(row['queue_veh'], 'vehicle')} queued in "
            f"{n(row['lanes'], 'lane')}, {row['clear_s']:.0f} s of green to flush")
    if row["exit_free_veh"] is not None:
        text += f", room for {row['exit_free_veh']:.0f} more beyond the junction"
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8097/")
    ap.add_argument("--part", choices=("main", "paired"), required=True)
    ap.add_argument("--case", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    case = json.loads(a.case.read_text())
    s = Stage(a.base, a.out)
    notes = {"case": a.case.name, "level": case["level"], "seed": case["seed"], "captions": {}}

    def shot(name, seconds, text, **kw):
        notes["captions"][name] = text
        s.caption(text)
        s.shot(name, seconds, **kw)

    try:
        st = s.step(1)
        if a.part == "main":
            while st["t"] < case["t"] - 19:  # the two opening shots take 18 s of traffic before the call
                st = s.step(1)
            notes["vehicles"] = st["vehicles"]
            wide0 = {"lon": 100.5065, "lat": 13.7545, "zoom": 15.3, "pitch": 50, "bearing": -25}
            shot("01_city", 9, f"Bangkok old town in the twin: {st['vehicles']} simulated vehicles, signal timings "
                 "measured from CCTV. SUMO cannot carry real volumes, so this is below the real counts.",
                 cam=fly(wide0, {**wide0, "zoom": 16.4, "lon": 100.5085, "lat": 13.7560, "bearing": 10}))
            lon, lat = st["hot"]
            street = {"lon": lon, "lat": lat, "zoom": 19.1, "pitch": 58, "bearing": 60}
            shot("02_street", 9, "Street level: motorcycles filter between cars, and queues stand at the red lights "
                 "(red block = stopped).", cam=fly(street, {**street, "bearing": 105, "zoom": 19.6}))
        while st["planned_t"] is None:
            st = s.step(1)
        plan = get(a.base, "plan")
        routes = plan["routes"]
        chosen, usual = routes[0], next(r for r in routes if r["usual"])
        ru = routes.index(usual)
        bad, good = busiest(usual), busiest(chosen)
        wide = bbox_view(routes)
        notes.update(usual_index=ru, routes=len(routes), chosen_eta_s=chosen["eta_s"], usual_eta_s=usual["eta_s"],
                     chosen_km=chosen["distance_m"] / 1000, usual_km=usual["distance_m"] / 1000, bad=bad, good=good,
                     usual_signals=len(usual["why"]), chosen_signals=len(chosen["why"]))
        if a.part == "main":
            s.js(f"__twin.cam({json.dumps(wide)}); return 1")
            shot("03_plan", 9, f"A call comes in. The planner searches outward from the hospital over live travel times "
                 f"and scores {len(routes)} routes with early greens.", speed=0)
            s.js(f"__twin.focus({ru}, {usual['why'].index(bad)}); return 1")
            shot("04_usual", 10, "Usual route (the shortest), its busiest " + describe(bad, len(usual["why"])) + ".",
                 speed=0, cam=fly(wide, at(bad, bearing=35)))
            s.js(f"__twin.focus(0, {chosen['why'].index(good)}); return 1")
            shot("05_chosen", 9, "Chosen route, its busiest " + describe(good, len(chosen["why"])) + ".",
                 speed=0, cam=fly(at(bad, bearing=35), at(good, bearing=-20)))
            s.js("__twin.focus(null); return 1")
            shot("06_decision", 7, f"The planner's estimate with early greens: {chosen['eta_s']} s on the chosen route "
                 f"({chosen['distance_m'] / 1000:.1f} km), {usual['eta_s']} s on the usual one "
                 f"({usual['distance_m'] / 1000:.1f} km).", speed=0, cam=fly(at(good, bearing=-20), wide))
            s.js('__twin.style({routeAlpha: 0, labels: false, markers: false, wave: false, ring: false, '
                 'card: false, buildings: 0.22}); return 1')
            while not s.js("return __twin.amb"):  # the viewer draws one frame behind the feed, and a new vehicle
                s.step(1)                          # stands still for its first second while it fades in
            s.step(1)
            s.sim = 0.0
            shot("07a_drive", 11, f"The ambulance sets off on the chosen route ({CLOSE_SPEED}x speed).", speed=CLOSE_SPEED,
                 cam=chase(zoom=20.8, pitch=66, ahead_m=2, follow=4, turn=2.5, side=50),
                 until=lambda state: state["arrived_t"] is not None)
            s.js('__twin.style({routeAlpha: 0.3, routeWidth: 0.35, buildings: 0.5}); return 1')
            shot("07b_drive", 90, f"Signals ahead turn green before it arrives ({DRIVE_SPEED}x speed).",
                 speed=DRIVE_SPEED, cam=chase(zoom=18.9, pitch=60),
                 until=lambda state: state["arrived_t"] is not None)
            st = s.post("demo/step?n=1")
            notes["trip_s"] = st["arrived_t"] - st["planned_t"] if st["arrived_t"] else None
        else:
            s.js('__twin.style({routeAlpha: 0.5, routeWidth: 0.6, labels: false, markers: false, wave: false, '
                 'card: false}); return 1')
            s.js(f"__twin.cam({json.dumps(at(bad, zoom=18.3, bearing=35))}); return 1")
            s.sim = 0.0
            shot("09_paired", PAIRED_S, f"Paired run, same traffic and moment: the ambulance takes the usual route with "
                 f"early greens. Its signal {bad['cp'] + 1} ({PAIRED_SPEED}x speed).", speed=PAIRED_SPEED)
            while st["arrived_t"] is None and st["t"] - st["planned_t"] < 1500:  # the rest of the trip, not filmed
                st = s.post("demo/step?n=20")
            notes["trip_s"] = st["arrived_t"] - st["planned_t"] if st["arrived_t"] else None
            notes["events"] = st.get("events", [])
    finally:
        s.close()
    (a.out / f"{a.part}.json").write_text(json.dumps(notes, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in notes.items() if k not in ("captions", "bad", "good", "events")}))


if __name__ == "__main__":
    main()

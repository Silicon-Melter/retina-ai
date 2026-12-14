"""Replay mapped camera detections (run.py GeoJSON) as parked vehicles on the SUMO net, one sim step per frame.

Each frame is independent (no tracking): the previous frame's vehicles are removed, and every point is put on the
nearest ground-level lane within --radius m, with speed 0. Elevated motorway/trunk edges (the expressway deck,
which overlaps the ground roads in 2D) are never used.
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import sumo
import sumolib
import traci

ap = argparse.ArgumentParser()
ap.add_argument("--geojson-dir", required=True)
ap.add_argument("--net", default="sumo/1654.net.xml")
ap.add_argument("--radius", type=float, default=6.0, help="max point-to-lane distance in metres")
ap.add_argument("--approach", default="1427233544#1", help="edge whose per-lane counts are printed (Rama VI northbound)")
ap.add_argument("--gui", action="store_true")
ap.add_argument("--delay", type=int, default=0, help="sumo-gui delay per step in ms (e.g. 200 to watch)")
ap.add_argument("--shots", help="directory for one sumo-gui screenshot per frame")
ap.add_argument("--keep-open", action="store_true", help="leave sumo-gui open at the end")
a = ap.parse_args()

# length, width, colour (RGBA), SUMO vClass / GUI shape
VTYPES = {"car": (4.5, 1.8, (255, 220, 0, 255), "passenger"),
          "motorcycle": (2.0, 0.8, (0, 220, 255, 255), "motorcycle"),
          "bus": (11.0, 2.5, (255, 60, 60, 255), "bus"),
          "truck": (7.5, 2.4, (255, 140, 0, 255), "truck")}
JUNCTION = (13.7918271, 100.5377743)  # calib/1654.yaml origin
CAM_HEADING = 200  # the camera looks SSW; the view is rotated so this direction points up

net = sumolib.net.readNet(a.net, withInternal=False)


def ground(lane):
    e = lane.getEdge()
    hw = e.getType().removeprefix("highway.")
    elevated = e.getParam("bridge", "no") != "no" or int(e.getParam("layer", "0")) > 0
    return lane.allows("passenger") and not (hw.startswith(("motorway", "trunk")) and elevated)


def snap(lon, lat):
    x, y = net.convertLonLat2XY(lon, lat)
    lanes = [(ln, d) for ln, d in net.getNeighboringLanes(x, y, a.radius) if ground(ln)]
    if not lanes:
        return None
    ln = min(lanes, key=lambda t: t[1])[0]
    return ln, ln.getClosestLanePosAndDist((x, y))[0]


files = sorted(Path(a.geojson_dir).glob("*.geojson"))
if not files:
    sys.exit(f"no geojson in {a.geojson_dir}")
binary = os.path.join(sumo.SUMO_HOME, "bin", "sumo-gui" if a.gui else "sumo")
cmd = [binary, "-n", a.net, "--step-length", "1", "--begin", "0", "--no-step-log", "--no-warnings",
       "--collision.action", "none", "--time-to-teleport", "-1", "--delay", str(a.delay)]
if a.gui:
    cmd += ["--start", "--window-size", "1100,900"] + ([] if a.keep_open else ["--quit-on-end"])
traci.start(cmd)
for cls, (length, width, rgba, vclass) in VTYPES.items():
    traci.vehicletype.copy("DEFAULT_VEHTYPE", cls)
    traci.vehicletype.setLength(cls, length)
    traci.vehicletype.setWidth(cls, width)
    traci.vehicletype.setMinGap(cls, 0.5)
    traci.vehicletype.setColor(cls, rgba)
    traci.vehicletype.setVehicleClass(cls, vclass)
    traci.vehicletype.setShapeClass(cls, vclass)
if a.gui:
    v = "View #0"
    traci.gui.setSchema(v, "real world")
    traci.gui.setOffset(v, *net.convertLonLat2XY(JUNCTION[1], JUNCTION[0] - 0.00027))  # ~30 m down the approach
    traci.gui.setZoom(v, 2400)
    traci.gui.setAngle(v, CAM_HEADING)
if a.shots:
    Path(a.shots).mkdir(parents=True, exist_ok=True)

routes, prev = set(), []
n_pts = n_ok = 0
used = collections.Counter()
for f in files:
    feats = json.load(open(f))["features"]
    live = set(traci.vehicle.getIDList())
    for vid in prev:
        if vid in live:
            traci.vehicle.remove(vid)
    prev, unmatched, per_lane = [], 0, collections.Counter()
    for ft in feats:
        p = ft["properties"]
        m = snap(*ft["geometry"]["coordinates"])
        if m is None:
            unmatched += 1
            continue
        lane, pos = m
        edge = lane.getEdge().getID()
        if edge not in routes:
            traci.route.add(f"r_{edge}", [edge])
            routes.add(edge)
        vid = f"{f.stem}_{p['id']}"
        cls = p["cls"] if p["cls"] in VTYPES else "car"
        traci.vehicle.add(vid, f"r_{edge}", cls, departSpeed="0")
        # Front at most 0.1 m before the lane end, or it arrives and vanishes. The ground point is the box bottom-centre, i.e. the front bumper of an oncoming vehicle = SUMO's position.
        traci.vehicle.moveTo(vid, lane.getID(), min(max(pos, VTYPES[cls][0]), lane.getLength() - 0.1))
        traci.vehicle.setSpeed(vid, 0)
        traci.vehicle.setLaneChangeMode(vid, 0)
        prev.append(vid)
        used[(edge, lane.getEdge().getName())] += 1
        if edge == a.approach:
            per_lane[lane.getIndex()] += 1
    if a.shots:
        traci.gui.screenshot("View #0", str(Path(a.shots) / f"{f.stem}.png"))
    traci.simulationStep()  # inserts this frame's vehicles (and takes the screenshot)
    n_pts += len(feats)
    n_ok += len(feats) - unmatched
    ts = feats[0]["properties"].get("ts", f.stem) if feats else f.stem
    lanes = " ".join(f"{i}:{per_lane[i]}" for i in range(net.getEdge(a.approach).getLaneNumber()))
    print(f"{ts}  matched {len(feats) - unmatched:2d}  unmatched {unmatched:2d}  approach lanes [{lanes}]")
traci.simulationStep()  # flush the last screenshot
if a.keep_open:
    input("sumo-gui left open; press Enter to close ")
traci.close()

print(f"\n{len(files)} frames, {n_pts} points, {n_ok} matched ({100 * n_ok / max(n_pts, 1):.1f}%)")
for (edge, name), k in used.most_common():
    e = net.getEdge(edge)
    print(f"{k:5d}  {edge:20s} {name}  {e.getType()} lanes={e.getLaneNumber()} bridge={e.getParam('bridge', 'no')}")

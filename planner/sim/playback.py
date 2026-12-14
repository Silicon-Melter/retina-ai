"""On-screen integration check: sumo-gui running planner_fixed beside the Hua Chiew cameras replayed in sync.

    python -m sim.playback [--day 2026-10-19 --at 09:00] [--level mid --seed 0] [--speed 4]

Left: the SUMO map with the route, cameras, start and hospital (huachiew.poi.xml); the ambulance is the red car
with a red ring. Right: the 8 recorded cameras (sim 600 s = --at, so the ambulance leaves 5 min later), the camera
nearest the ambulance framed in red, and the planner's view of each control point. The cameras don't feed the
planner yet (M6); it reads SUMO's state. Frames come from perception's data/raw and are only shown, never
written.
"""
import argparse
import bisect
import time
from datetime import datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import pyarrow.parquet as pq
import sumolib
import traci
import yaml

from cams.sync import SUMO_ARGS, CameraSync
from planner.corridor import build, route_from_shape, route_shape
from planner.state import RouteView
from sim.controllers import PlannerFixed
from sim.demand import cross_routes
from sim.run import AMB_DEPART, amb_position

ROOT = Path(__file__).resolve().parents[1]
# camera id -> short English name, in route order (perception docs/camera_groups.yaml, group huachiew)
CAMS = {1768: "Phan Phiphop jn", 1506: "Khok Wua jn", 1650: "Mahakan Fort", 1159: "Phan Fa jn",
        1782: "Lan Luang jn", 1039: "Naris Damrat br", 1589: "Maen Si jn", 1439: "Soi Maen Si 2"}
TILE = (280, 205)  # w, h of one camera tile
VIDEO_ZERO = 600   # sim second shown with the frame at --at
GUI_SETTINGS = """<viewsettings>
  <scheme name="playback">
    <background backgroundColor="white" showGrid="0"/>
    <vehicles vehicleQuality="2" vehicleSize.exaggeration="2"/>
    <pois poiSize.exaggeration="6" poiName_show="1" poiName_size="80" poiName_color="black"/>
    <polys polySize.exaggeration="1"/>
  </scheme>
</viewsettings>
"""


def load_frames(raw, cam, day, at, minutes):
    """(seconds after `at`, jpeg bytes) for one camera, sorted."""
    t0 = datetime.fromisoformat(f"{day}T{at}:00+07:00")
    t1 = t0 + timedelta(minutes=minutes)
    tab = pq.read_table(raw / str(cam) / f"{day}.parquet", columns=["ts", "jpeg"],
                        filters=[("ts", ">=", t0.isoformat()[:19]), ("ts", "<", t1.isoformat()[:19])])
    out = [((datetime.fromisoformat(ts) - t0).total_seconds(), jpg)
           for ts, jpg in zip(tab.column("ts").to_pylist(), tab.column("jpeg").to_pylist())]
    return sorted(out, key=lambda x: x[0])


def frame_at(frames, sec):
    i = bisect.bisect_right([s for s, _ in frames], sec) - 1
    if i < 0:
        return None
    img = cv2.imdecode(np.frombuffer(frames[i][1], np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, TILE)


def text(img, s, xy, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config/huachiew.yaml")
    ap.add_argument("--raw", type=Path, default=ROOT / "../perception/data/raw")
    ap.add_argument("--day", default="2026-10-19")
    ap.add_argument("--at", default="09:00")
    ap.add_argument("--level", default="mid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=4, help="sim seconds per real second once the ambulance is near")
    ap.add_argument("--det", type=Path, default=ROOT / "data/det/2026-10-19_0900", help="boxes from cams.detect")
    ap.add_argument("--no-cams", action="store_true", help="don't put the camera detections into SUMO")
    ap.add_argument("--record", type=Path, help="also write the map + cameras side by side to this .mp4 (keep it under data/)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    net_path = (ROOT / cfg["net"]).resolve()
    poi = net_path.parent / "huachiew.poi.xml"
    net = sumolib.net.readNet(str(net_path), withPrograms=True, withConnections=True)
    edges = route_from_shape(net, route_shape(poi))
    cps, links = build(net, edges)
    view = RouteView(edges, cps)
    ids = [e.getID() for e in edges]
    stop_m = [[view.cum[ids.index(light.from_edge) + 1] for light in cp.lights] for cp in cps]
    cam_xy = {int(p.get("id")[4:]): (float(p.get("x")), float(p.get("y")))
              for p in ElementTree.parse(poi).getroot().iter("poi") if p.get("id").startswith("cam_")}
    # each CP is named after the camera nearest its first stop line
    cp_xy = [net.getEdge(cp.lights[0].from_edge).getShape()[-1] for cp in cps]
    cp_cam = [min(cam_xy, key=lambda c: np.hypot(cam_xy[c][0] - x, cam_xy[c][1] - y)) for x, y in cp_xy]
    goal_m = view.cum[-1]

    print("loading camera frames ...", flush=True)
    frames = {c: load_frames(args.raw, c, args.day, args.at, 30) for c in CAMS}
    print({c: len(f) for c, f in frames.items()}, flush=True)

    out = ROOT / "data/playback"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gui.xml").write_text(GUI_SETTINGS)
    traci.start([sumolib.checkBinary("sumo-gui"), "-n", str(net_path), "-r", str(ROOT / f"data/demand/{args.level}.rou.xml"),
                 "-a", str(poi), "--gui-settings-file", str(out / "gui.xml"), "--seed", str(args.seed),
                 "--time-to-teleport", "120", "--no-step-log", "true", "--no-warnings", "true", "--start", "true",
                 "--window-size", "1240,1040", "--window-pos", "60,30", "--delay", "0"]
                + ([] if args.no_cams else SUMO_ARGS))
    xs = [p[0] for e in edges for p in e.getShape()] + [cam_xy[c][0] for c in cam_xy]
    ys = [p[1] for e in edges for p in e.getShape()] + [cam_xy[c][1] for c in cam_xy]
    traci.gui.setBoundary("View #0", min(xs) - 60, min(ys) - 60, max(xs) + 60, max(ys) + 60)
    traci.vehicletype.copy("DEFAULT_VEHTYPE", "amb")
    traci.vehicletype.setVehicleClass("amb", "emergency")
    traci.vehicletype.setColor("amb", (255, 0, 0, 255))
    traci.vehicle.add("amb", "main", typeID="amb", depart=AMB_DEPART, departLane="best", departSpeed="max")
    ctrl = PlannerFixed(cps, stop_m, view)
    routes = [ids] + [r for _, r, _ in cross_routes(net, edges, cps)]
    sync = None if args.no_cams else CameraSync(net, args.det, routes)
    if sync:
        print(f"camera sync: {sorted(sync.cams)} calibrated", flush=True)
    cv2.namedWindow("Hua Chiew cameras", cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow("Hua Chiew cameras", 1305, 30)

    t0 = datetime.fromisoformat(f"{args.day}T{args.at}:00")
    arrived = None
    highlighted = False
    writer = None
    while traci.simulation.getTime() < (arrived + 60 if arrived else 2400):
        traci.simulationStep()
        t = traci.simulation.getTime()
        if t >= AMB_DEPART - 60:
            time.sleep(1 / args.speed)  # watchable pace once the ambulance is about to leave
        pos = amb_position(view.cum)
        in_net = pos is not None
        if not in_net and t >= AMB_DEPART and arrived is None:
            pos = 0.0
        if in_net and not highlighted:
            traci.vehicle.highlight("amb", (255, 0, 0, 255), size=60)
            highlighted = True
        if arrived is None and "amb" in traci.simulation.getArrivedIDList():
            arrived = t
        if sync and t >= VIDEO_ZERO:
            sync.step(t - VIDEO_ZERO)  # before the planner reads the state
        ctrl.step(t, None if arrived else pos)
        if t < AMB_DEPART - 60 and int(t) % 10:
            continue  # warm-up: refresh the cameras every 10 sim seconds only

        # camera mosaic: 2 columns x 4 rows, route order
        near = None
        if in_net:
            ax, ay = traci.vehicle.getPosition("amb")
            near = min(cam_xy, key=lambda c: np.hypot(cam_xy[c][0] - ax, cam_xy[c][1] - ay))
        sec = t - VIDEO_ZERO
        tiles = []
        live = set(traci.vehicle.getIDList())
        cam_vehs = [(v, *sync.links[v]) for v in sync.links if v in live] if sync else []
        selected = [v for v, *_ in cam_vehs if traci.gui.isSelected(v)]
        for c, name in CAMS.items():
            img = frame_at(frames[c], sec)
            if img is None:
                img = np.zeros((TILE[1], TILE[0], 3), np.uint8)
            sx, sy = TILE[0] / 352, TILE[1] / 288
            for v, cam, _, (x1, y1, x2, y2), _ in cam_vehs:
                if cam == c:  # every box that is a SUMO vehicle now: thin blue; the one selected in SUMO: yellow
                    sel = v in selected
                    cv2.rectangle(img, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)),
                                  (0, 255, 255) if sel else (255, 160, 0), 3 if sel else 1)
                    if sel:
                        text(img, v, (int(x1 * sx), max(12, int(y1 * sy) - 4)), 0.4, (0, 255, 255))
            text(img, f"{c} {name}", (6, 18))
            if c == near:
                cv2.rectangle(img, (0, 0), (TILE[0] - 1, TILE[1] - 1), (0, 0, 255), 6)
                text(img, "AMBULANCE NEAR", (6, TILE[1] - 10), 0.6, (0, 0, 255), 2)
            tiles.append(img)
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 8, 2)])

        # status panel
        panel = np.full((86 + 20 * len(cps), grid.shape[1], 3), 32, np.uint8)
        clock = (t0 + timedelta(seconds=sec)).strftime("%H:%M:%S")
        if arrived:
            amb = f"ARRIVED at Hua Chiew Hospital, trip {arrived - AMB_DEPART:.0f} s"
        elif t < AMB_DEPART:
            amb = f"ambulance departs in {AMB_DEPART - t:.0f} s (warm-up)"
        else:
            last = ctrl.plan.get(len(cps) - 1)
            eta = (last.arrive_s - t + view.time_between(view.stop_m[-1], goal_m)) if last else None
            amb = (f"ambulance {pos:.0f} / {goal_m:.0f} m, {traci.vehicle.getSpeed('amb') * 3.6 if in_net else 0:.0f} km/h"
                   + (f", ETA {eta:.0f} s" if eta is not None else ""))
        text(panel, f"cameras {args.day} {clock}   sim {t:.0f} s   planner_fixed", (8, 20), 0.45, (200, 200, 200))
        text(panel, amb, (8, 44), 0.5, (80, 200, 255), 1)
        if sync:
            sel_txt = f", selected: {', '.join(selected)}" if selected else ", select a blue car in SUMO to see its box"
            text(panel, f"{len(cam_vehs)} SUMO cars placed from cameras{sel_txt}", (8, 64), 0.4, (255, 200, 120))
        for i, cp in enumerate(cps):
            st = ctrl.state[i]
            c, p = ctrl.inputs.get(i), ctrl.plan.get(i)
            line = f"CP{i} @{CAMS[cp_cam[i]]}: "
            if st == "done":
                line += "passed, back to program"
                color = (150, 150, 150)
            elif p and c:
                line += (f"{'GREEN held' if st == 'serving' else 'normal'}, {c.queue_veh:.0f} cars ahead, "
                         f"green at {p.green_s - t:+.0f} s, amb in {p.arrive_s - t:.0f} s")
                color = (80, 255, 80) if st == "serving" else (255, 255, 255)
            else:
                line += "normal"
                color = (255, 255, 255)
            text(panel, line, (8, 86 + 20 * i), 0.4, color)
        right = np.vstack([grid, panel])
        cv2.imshow("Hua Chiew cameras", right)
        if args.record and t >= AMB_DEPART - 60:
            shot = out / "map.png"
            traci.gui.screenshot("View #0", str(shot))  # written when the next step is drawn
            if shot.exists():
                m = cv2.imread(str(shot))
                if m is not None:
                    m = cv2.resize(m, (int(m.shape[1] * right.shape[0] / m.shape[0]), right.shape[0]))
                    both = np.hstack([m, right])
                    if writer is None:
                        writer = cv2.VideoWriter(str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), args.speed,
                                                 (both.shape[1] // 2 * 2, both.shape[0] // 2 * 2))
                    writer.write(both[:both.shape[0] // 2 * 2, :both.shape[1] // 2 * 2])
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    print(f"ambulance trip {arrived - AMB_DEPART:.0f} s" if arrived else "ambulance did not arrive", flush=True)
    traci.close()
    if writer is not None:
        writer.release()
        print(f"recorded {args.record}", flush=True)
    print("done; press any key in the camera window to close it", flush=True)
    cv2.waitKey(0)


if __name__ == "__main__":
    main()

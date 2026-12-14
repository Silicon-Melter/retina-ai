"""Camera -> SUMO: inside each camera's view, make SUMO's vehicles match that camera's detections.

On every new frame of a camera (1 fps):
- each box's ground point (bottom centre) goes through the camera's homography to lat/lon, then to SUMO x, y, and
  snaps to the nearest lane of the camera's zone (<= SNAP_M);
- detections and the SUMO vehicles in the zone are matched by distance (Hungarian, gate MATCH_M);
- a matched vehicle moves to the detected lane position (if that lane is on its route; else it is replaced);
- an unmatched detection becomes a new vehicle that continues along the ambulance route, the cross-street route
  through that edge, or straight on;
- an unmatched SUMO vehicle in the zone is removed (the camera doesn't see it).
The zone is the set of lane stretches that project inside the frame, below the top quarter and within RANGE_M of
the camera. Outside the zones the generated demand drives the network. `links` maps each vehicle placed from a
camera to (cam, box) of the latest frame, so the GUI can show its box.

Run SUMO with SUMO_ARGS: moving a vehicle to its detected spot doesn't check gaps, so SUMO would count overlaps
as collisions and teleport the vehicles (163 of 164 teleports in a 300 s test).
"""
import numpy as np
import pandas as pd
import traci
from scipy.optimize import linear_sum_assignment

from cams.geo import CAMS, homography, image_to_latlon, latlon_to_image, load, ROOT
from sim.demand import straight

SNAP_M, MATCH_M, RANGE_M, STEP_M, GAP_M = 3.5, 12.0, 100.0, 2.0, 6.0
W, H_PX = 352, 288
SUMO_ARGS = ["--collision.action", "none"]
VTYPES = {"car": ("passenger", 4.5), "motorcycle": ("motorcycle", 2.2), "bus": ("bus", 12.0), "truck": ("truck", 8.0)}


class CameraSync:
    def __init__(self, net, det_dir, routes, cams=CAMS):
        """routes: lists of edge ids (the ambulance route, the cross-street routes) a new vehicle may continue on."""
        self.net, self.routes = net, routes
        self.cams = {}
        for cam in cams:
            try:
                calib = load(cam)
            except FileNotFoundError:
                continue
            if not calib.get("pose") and not calib.get("lines") and len(calib["points"]) < 4:
                continue
            Hm = homography(calib)
            boxes = pd.read_parquet(det_dir / f"{cam}.parquet")
            frames = pd.read_parquet(det_dir / "frames.parquet").query("cam == @cam").sec.sort_values().to_numpy()
            zone = self.zone(calib, Hm)
            self.cams[cam] = {"calib": calib, "H": Hm, "zone": zone, "lanes": [net.getLane(lid) for lid in zone],
                              "frames": frames,
                              "boxes": {s: g for s, g in boxes.groupby("sec")}, "last": None}
        self.links = {}  # vehicle id -> (cam, sec, (x1, y1, x2, y2), cls)
        self.n_added = 0
        self.pending = set()
        for cls, (vclass, length) in VTYPES.items():
            traci.vehicletype.copy("DEFAULT_VEHTYPE", f"cam_{cls}")
            traci.vehicletype.setVehicleClass(f"cam_{cls}", vclass)
            traci.vehicletype.setLength(f"cam_{cls}", length)
            traci.vehicletype.setColor(f"cam_{cls}", (0, 160, 255, 255))  # camera-placed vehicles are blue

    def to_xy(self, calib, Hm, u, v):
        lat, lon = image_to_latlon(calib, Hm, u, v)
        return self.net.convertLonLat2XY(float(lon), float(lat))

    def zone(self, calib, Hm):
        """{lane id: (pos_from, pos_to)}: the stretch of each lane the camera sees."""
        ox, oy = self.net.convertLonLat2XY(calib["origin"][1], calib["origin"][0])
        seen = {}
        for lane in (ln for e in self.net.getEdges() for ln in e.getLanes()):
            shape = np.array(lane.getShape())
            if np.hypot(*(shape - (ox, oy)).T).min() > RANGE_M + 50 or not lane.allows("passenger"):
                continue
            seg = np.hypot(*np.diff(shape, axis=0).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            pos = np.arange(0, cum[-1], STEP_M)
            xs, ys = np.interp(pos, cum, shape[:, 0]), np.interp(pos, cum, shape[:, 1])
            ll = [self.net.convertXY2LonLat(x, y) for x, y in zip(xs, ys)]
            u, v = latlon_to_image(calib, Hm, [p[1] for p in ll], [p[0] for p in ll])
            ok = (u >= 4) & (u < W - 4) & (v >= H_PX / 4) & (v < H_PX - 4) & (np.hypot(xs - ox, ys - oy) <= RANGE_M)
            if ok.any():
                seen[lane.getID()] = (float(pos[ok].min()), float(pos[ok].max()))
        return seen

    def route_from(self, edge):
        """Edges a new vehicle on `edge` drives: the rest of a known route through it, else straight on."""
        for r in self.routes:
            if edge in r:
                return r[r.index(edge):]
        return [edge] + [e.getID() for e in straight(self.net.getEdge(edge), True, 300)]

    def detections(self, cam, c, sec):
        """[(lane id, pos, x, y, cls, box)] of the frame at sec, snapped to the zone."""
        out = []
        g = c["boxes"].get(sec)
        if g is None:
            return out
        for b in g.itertuples():
            x, y = self.to_xy(c["calib"], c["H"], (b.x1 + b.x2) / 2, b.y2)
            best = None  # nearest zone lane (the zone has tens of lanes; no net-wide search)
            for lane in c["lanes"]:
                pos, d = lane.getClosestLanePosAndDist((x, y))
                if d <= SNAP_M and (best is None or d < best[2]):
                    best = (lane.getID(), pos, d)
            if best is None:
                continue
            lo, hi = c["zone"][best[0]]
            if lo - 5 <= best[1] <= hi + 5:
                pos = min(max(best[1], 0.1), self.net.getLane(best[0]).getLength() - 0.1)
                out.append((best[0], pos, x, y, b.cls, (b.x1, b.y1, b.x2, b.y2)))
        # one vehicle per car length on a lane: side-by-side motorcycles can't share a SUMO lane
        out.sort(key=lambda d: (d[0], d[1]))
        kept = []
        for d in out:
            if kept and kept[-1][0] == d[0] and d[1] - kept[-1][1] < GAP_M:
                continue
            kept.append(d)
        return kept

    def in_zone(self, c):
        """[(vehicle id, x, y)] of SUMO vehicles inside the camera's zone (never the ambulance)."""
        out = []
        for lid, (lo, hi) in c["zone"].items():
            for v in traci.lane.getLastStepVehicleIDs(lid):
                if v != "amb" and lo - 5 <= traci.vehicle.getLanePosition(v) <= hi + 5:
                    out.append((v, *traci.vehicle.getPosition(v)))
        return out

    def step(self, sec):
        """Call every simulation step with the video second (sim time - video zero)."""
        for v in list(self.pending):  # added last frame but never inserted: drop, the next frame re-adds
            if v not in traci.vehicle.getIDList():
                try:
                    traci.vehicle.remove(v)
                except traci.TraCIException:
                    pass
                self.links.pop(v, None)
        self.pending.clear()
        for cam, c in self.cams.items():
            i = np.searchsorted(c["frames"], sec, side="right") - 1
            if i < 0 or c["frames"][i] == c["last"]:
                continue
            c["last"] = fsec = c["frames"][i]
            dets = self.detections(cam, c, fsec)
            vehs = self.in_zone(c)
            rows, cols = [], []
            if dets and vehs:
                cost = np.array([[np.hypot(d[2] - v[1], d[3] - v[2]) for v in vehs] for d in dets])
                rows, cols = linear_sum_assignment(cost)
                keep = cost[rows, cols] <= MATCH_M
                rows, cols = rows[keep], cols[keep]
            matched_d, matched_v = set(rows), set(cols)
            for r, k in zip(rows, cols):
                lid, pos, _, _, cls, box = dets[r]
                vid = vehs[k][0]
                if lid.rsplit("_", 1)[0] in traci.vehicle.getRoute(vid)[traci.vehicle.getRouteIndex(vid):]:
                    traci.vehicle.moveTo(vid, lid, pos)
                    self.links[vid] = (cam, fsec, box, cls)
                else:
                    traci.vehicle.remove(vid)
                    self.links.pop(vid, None)
                    matched_d.discard(r)
            for k, (vid, _, _) in enumerate(vehs):
                if k not in matched_v:
                    traci.vehicle.remove(vid)
                    self.links.pop(vid, None)
            for r, (lid, pos, _, _, cls, box) in enumerate(dets):
                if r in matched_d:
                    continue
                edge, idx = lid.rsplit("_", 1)
                vid = f"cam{cam}_{self.n_added}"
                self.n_added += 1
                rid = f"r_{vid}"
                traci.route.add(rid, self.route_from(edge))
                vtype = f"cam_{cls}" if self.net.getLane(lid).allows(VTYPES[cls][0]) else "cam_car"
                traci.vehicle.add(vid, rid, typeID=vtype, depart="now", departLane=idx, departPos=f"{pos:.1f}",
                                  departSpeed="max")  # the highest safe speed behind its leader
                self.links[vid] = (cam, fsec, box, cls)
                self.pending.add(vid)

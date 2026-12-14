"""Per-lane count, queue length and blocked flag from one frame's detections."""
import numpy as np
from pydantic import BaseModel

from perception.lanes import drop_masked, inside, to_m
from perception.view import unshift

LENGTH_M = {"car": 4.5, "motorcycle": 2.0, "bus": 12.0, "truck": 8.0}


class LaneState(BaseModel):
    lane_id: str
    count: int
    queue_len: int
    motorcycles: int
    blocked: bool
    ts: str


def lane_states(dets, cfg, ts):
    """One LaneState per lane from [(cls, score, x1, y1, x2, y2), ...] (already thresholded and masked).

    A box's bottom-centre is the vehicle's front (approach lanes face the camera). It is placed in metres along
    the lane, 0 at the stop line (vehicles past it, in the motorcycle box, are also 0). Walking back from the
    stop line, the queue ends at the first gap longer than gap_m between the queue's rear and the next front.
    """
    H, gap = cfg["H"], cfg["gap_m"]
    out = []
    for lane in cfg["lanes"]:
        mid = (to_m(H, *lane.stop_line[0]) + to_m(H, *lane.stop_line[1])) / 2
        far_px = lane.polygon[np.argsort(lane.polygon[:, 1])[:2]].mean(0)  # middle of the far edge
        axis = to_m(H, *far_px) - mid
        length = float(np.linalg.norm(axis))
        axis /= length
        vehicles = []
        for cls, _, x1, _, x2, y2 in dets:
            u, v = (x1 + x2) / 2, y2
            if inside(lane.polygon, u, v):
                vehicles.append((max(0.0, float((to_m(H, u, v) - mid) @ axis)), cls))
        vehicles.sort()
        queue, rear = [], 0.0
        for d, cls in vehicles:
            if d - rear > gap:
                break
            queue.append(cls)
            rear = max(rear, d + LENGTH_M[cls])
        out.append(LaneState(lane_id=lane.id, count=len(vehicles), queue_len=len(queue),
                             motorcycles=queue.count("motorcycle"),
                             blocked=bool(queue) and rear >= length - gap, ts=ts))
    return out


def frame_states(dets, cfg, off, ts):
    """LaneStates for one frame: boxes moved back to the reference view by the frame's offset, then masked."""
    return lane_states(drop_masked(unshift(dets, off), cfg["masks"]), cfg, ts)

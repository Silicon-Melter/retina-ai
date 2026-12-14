import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e4_automap as m  # noqa: E402


def test_pose_homography_round_trips_a_ground_point():
    q = m.q_of(5, -10, 8, 75, 22, 55)
    from cams.geo import project3d
    pose = dict(zip(("x", "y", "h", "yaw", "pitch", "f"), q), roll=0.0, aspect=1.0)
    u, v = project3d(pose, [[30.0, 0.0, 0.0]], m.FRAME)
    g = m.to_ground(m.pose_h(q), np.array([[u[0], v[0]]]))
    assert np.allclose(g, [[30.0, 0.0]], atol=1e-6)


def test_lane_field_gives_distance_and_heading_of_the_nearest_lane():
    lanes = [("north", np.array([[0.0, -50.0], [0.0, 50.0]])), ("east", np.array([[-50.0, 20.0], [50.0, 20.0]]))]
    dist, heading, edge = m.lane_field(lanes)
    i, j = int(-10 + m.RADIUS_M), int(3 + m.RADIUS_M)          # 3 m east of the north-bound lane, at y = -10
    assert abs(dist[i, j] - 3) <= 1 and lanes[edge[i, j]][0] == "north" and abs(math.degrees(heading[i, j])) < 1
    i, j = int(21 + m.RADIUS_M), int(40 + m.RADIUS_M)          # 1 m north of the east-bound lane
    assert lanes[edge[i, j]][0] == "east" and abs(math.degrees(heading[i, j]) - 90) < 1

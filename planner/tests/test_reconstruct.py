"""twin.reconstruct's tracker on synthetic detections: two cars, a miss, a second box, a short flicker."""
import math

import twin.reconstruct as R


class FlatNet:  # lon/lat taken as metres, so the test needs no SUMO net
    @staticmethod
    def convertLonLat2XY(lon, lat):
        return lon, lat


def frames():
    out = []
    for k in range(60):                                  # 6 s at 10 Hz
        t = k / 10
        objs = [(10 * t, 0.0, "car"), (40 - 8 * t, 4.0, "truck")]  # east at 10 m/s; west at 8 m/s, 4 m apart
        if 20 <= k < 32:                                 # the detector loses the first car for 1.2 s
            objs = objs[1:]
        if k == 40:
            objs.append((10 * t + 0.8, 0.3, "car"))      # a second box on the first car, once
        if 50 <= k < 52:
            objs.append((0.0, 30.0, "car"))              # 0.1 s of flicker far away
        out.append((t, objs))
    return out


def test_two_cars_two_tracks():
    trs = R.track(frames(), FlatNet())
    assert len(trs) == 2                                 # the miss is bridged, the second box and the flicker add nothing
    east = max(trs, key=lambda tr: tr.obs[-1][1][0] - tr.obs[0][1][0])
    assert east.cls.most_common(1)[0][0] == "car" and east.obs[0][0] == 0.0 and east.obs[-1][0] == 5.9
    for tr in trs:                                       # no step in a track is impossible
        for (ta, a), (tb, b) in zip(tr.obs, tr.obs[1:]):
            assert math.dist(a, b) / (tb - ta) < 15

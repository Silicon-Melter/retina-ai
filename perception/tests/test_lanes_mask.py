import numpy as np

from perception.lanes import Lane, lane_mask


def cfg():
    sq = np.array([[100, 100], [140, 100], [140, 140], [100, 140]], np.float32)
    return {"lanes": [Lane("L", sq, np.zeros((2, 2)))]}


def kept(out):
    return (out[:, :, 0] != 114).nonzero()


def test_inside_stays_outside_grey():
    img = np.full((288, 352, 3), 200, np.uint8)
    out = lane_mask(img, cfg())
    assert (out[120, 120] == 200).all()
    assert (out[10, 10] == 114).all() and (out[250, 300] == 114).all()
    assert (img == 200).all()  # input untouched


def test_margin_grows_region():
    img = np.full((288, 352, 3), 200, np.uint8)
    assert (lane_mask(img, cfg(), margin=12)[120, 95] == 200).all()  # 5 px left of the polygon
    assert (lane_mask(img, cfg(), margin=0)[120, 95] == 114).all()


def test_offset_moves_region_with_frame_content():
    img = np.full((288, 352, 3), 200, np.uint8)
    out = lane_mask(img, cfg(), off=(30, -20), margin=0)  # content at reference + (dx, dy)
    ys, xs = kept(out)
    assert xs.min() == 130 and xs.max() == 170 and ys.min() == 80 and ys.max() == 120

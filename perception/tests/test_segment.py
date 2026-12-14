import numpy as np

from perception.segment import mask_box, mask_dedupe


def rect(x1, y1, x2, y2, shape=(40, 40)):
    m = np.zeros(shape, bool)
    m[y1:y2, x1:x2] = True
    return m


def test_mask_box_is_tight_and_bottom_is_lowest_pixel():
    m = rect(5, 7, 12, 20)
    m[3, 30] = True  # a stray pixel moves the box
    assert mask_box(m) == (5.0, 3.0, 31.0, 20.0)
    assert mask_box(rect(5, 7, 12, 20)) == (5.0, 7.0, 12.0, 20.0)
    assert mask_box(np.zeros((9, 9), bool)) is None


def test_mask_dedupe_drops_same_vehicle_across_classes_keeps_best():
    car, truck = ("car", 0.9, 0, 0, 0, 0), ("truck", 0.5, 0, 0, 0, 0)
    d, m = mask_dedupe([truck, car], [rect(0, 0, 20, 20), rect(1, 0, 20, 20)])  # IoU 0.95
    assert d == [car] and len(m) == 1


def test_mask_dedupe_drops_mask_mostly_inside_better_one_but_keeps_touching_neighbours():
    big, part, side = ("car", 0.9, 0, 0, 0, 0), ("car", 0.5, 0, 0, 0, 0), ("motorcycle", 0.6, 0, 0, 0, 0)
    masks = [rect(0, 0, 20, 20), rect(2, 2, 10, 10), rect(20, 0, 30, 10)]  # part: IoU 0.16, all inside; side: touches
    d, m = mask_dedupe([big, part, side], masks)
    assert d == [big, side] and len(m) == 2


def test_mask_dedupe_handles_empty_input_and_empty_mask():
    assert mask_dedupe([], []) == ([], [])
    a, b = ("car", 0.9, 0, 0, 0, 0), ("car", 0.4, 0, 0, 0, 0)
    assert mask_dedupe([a, b], [rect(0, 0, 5, 5), np.zeros((40, 40), bool)])[0] == [a, b]

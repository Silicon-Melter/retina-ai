from perception.detect import dedupe


def test_dedupe_keeps_best_of_overlapping_boxes_across_classes():
    car, truck = ("car", 0.9, 0, 0, 10, 10), ("truck", 0.5, 0, 0, 10, 11)  # IoU 0.91
    other = ("motorcycle", 0.4, 20, 20, 24, 30)
    assert dedupe([truck, car, other]) == [car, other]


def test_dedupe_keeps_boxes_overlapping_below_iou():
    a, b = ("car", 0.9, 0, 0, 10, 10), ("car", 0.8, 0, 3, 10, 13)  # IoU 0.54
    assert dedupe([a, b]) == [a, b]
    assert dedupe([]) == []


def test_dedupe_drops_box_mostly_inside_a_better_one():
    car = ("car", 0.9, 0, 0, 20, 20)
    part = ("car", 0.5, 2, 2, 10, 10)  # IoU 0.16, but all of it inside car
    edge = ("motorcycle", 0.6, 15, 0, 25, 10)  # half inside car
    assert dedupe([car, part, edge]) == [car, edge]
    assert dedupe([part, ("car", 0.95, 0, 0, 20, 20)]) == [("car", 0.95, 0, 0, 20, 20)]

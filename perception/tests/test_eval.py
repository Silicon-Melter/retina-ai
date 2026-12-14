import math

from perception.metrics import ap50, iou, match

G = {"a": [(0, 0, 10, 10), (20, 20, 30, 30)]}


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == 50 / 150


def test_perfect_detections():
    assert ap50([("a", 0.9, (0, 0, 10, 10)), ("a", 0.8, (20, 20, 30, 30))], G) == 1


def test_one_miss_halves_ap():
    assert ap50([("a", 0.9, (0, 0, 10, 10))], G) == 0.5


def test_false_positive_ranked_first():
    # FP at the top: precision 0, 1/2, 2/3 by rank; VOC takes the best precision at that recall or later -> 2/3
    preds = [("a", 0.95, (50, 50, 60, 60)), ("a", 0.9, (0, 0, 10, 10)), ("a", 0.8, (20, 20, 30, 30))]
    assert math.isclose(ap50(preds, G), 2 / 3)


def test_each_gt_matched_once():
    tp, _ = match([("a", 0.9, (0, 0, 10, 10)), ("a", 0.8, (0, 0, 10, 10))], G)
    assert tp.tolist() == [True, False]


def test_no_gt_is_nan():
    assert math.isnan(ap50([], {}))

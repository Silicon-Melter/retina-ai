from perception.sam3 import COLS, box_inside, box_iou, frame, rows_of, union


def test_box_iou_and_inside():
    assert abs(box_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-6
    assert box_iou((0, 0, 1, 1), (5, 5, 6, 6)) == 0
    assert box_inside((2, 2, 4, 4), (0, 0, 10, 10)) == 1
    assert box_inside((0, 0, 10, 10), (2, 2, 4, 4)) == 0.04


def test_union_adds_only_new_vehicles():
    base = [("car", 0.9, 0, 0, 20, 20)]
    same = ("truck", 0.5, 1, 0, 20, 20)  # IoU 0.95
    part = ("car", 0.4, 2, 2, 10, 10)  # IoU 0.16 but inside
    new = ("motorcycle", 0.3, 30, 0, 40, 10)
    touching_half = ("car", 0.6, 10, 0, 30, 20)  # IoU 0.33, 50% inside: kept
    assert union(base, [same, part, new, touching_half]) == base + [new, touching_half]


def test_union_empty_base_keeps_all():
    e = [("car", 0.3, 0, 0, 5, 5)]
    assert union([], e) == e


def test_rows_schema_matches_det_parquet():
    df = frame(rows_of("a.jpg", "2026-10-18T06:02:55.558+07:00", [("car", 0.91234, 1.04, 2.0, 3.0, 4.0)]))
    assert list(df.columns) == COLS == ["image", "ts", "cls", "score", "x1", "y1", "x2", "y2"]
    assert df.iloc[0].tolist() == ["a.jpg", "2026-10-18T06:02:55.558+07:00", "car", 0.912, 1.0, 2.0, 3.0, 4.0]
    assert list(frame([]).columns) == COLS

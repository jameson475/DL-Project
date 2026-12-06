import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.boxes import group_suppress_mask, iou_matrix, nms, xywh_to_xyxy, xyxy_to_xywh  # noqa: E402
from src.common.io import read_coco, read_pred, write_coco, write_pred  # noqa: E402
from src.common.postprocess import filter_boxes  # noqa: E402


def test_iou():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0], rtol=1e-6)
    assert iou_matrix([], b).shape == (0, 3)


def test_nms():
    boxes = [[0, 0, 10, 10], [1, 0, 11, 10], [20, 20, 30, 30]]
    keep = nms(boxes, [0.9, 0.8, 0.7], 0.5)
    assert keep.tolist() == [0, 2]


def test_group_suppress():
    # one child inside a higher-scoring box -> drop the child (printed picture on a package)
    assert group_suppress_mask([[0, 0, 100, 100], [10, 10, 30, 30], [90, 90, 120, 120]],
                               [0.5, 0.4, 0.5]).tolist() == [False, True, False]
    # child scores higher than its single parent -> keep both
    assert group_suppress_mask([[0, 0, 100, 100], [10, 10, 30, 30]], [0.3, 0.6]).tolist() == [False, False]
    # a group box around >= 2 products -> drop the group box, keep the products
    assert group_suppress_mask([[0, 0, 100, 100], [5, 5, 40, 90], [50, 5, 95, 90]],
                               [0.9, 0.3, 0.3]).tolist() == [True, False, False]


def test_xywh_roundtrip():
    b = np.array([[1, 2, 5, 9]], np.float32)
    np.testing.assert_allclose(xywh_to_xyxy(xyxy_to_xywh(b)), b)


def test_filter_boxes_monotonic_in_threshold():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 900, (300, 2)); wh = rng.uniform(10, 300, (300, 2))
    boxes = np.concatenate([xy, xy + wh], 1); scores = rng.uniform(0.05, 0.6, 300)
    counts = [len(filter_boxes(boxes, scores, 1000, 1000, {"box_thr": t})[0]) for t in (0.1, 0.15, 0.2, 0.3)]
    assert counts == sorted(counts, reverse=True), counts


def test_filter_boxes():
    W = H = 1000
    boxes = [[0, 0, 100, 100],      # ok
             [2, 2, 102, 102],      # NMS duplicate
             [0, 0, 5, 5],          # too small
             [0, 0, 900, 900],      # too large
             [0, 0, 900, 50],       # aspect 18
             [10, 10, 40, 40],      # inside box 0 -> contained
             [500, 500, 600, 600]]  # low score
    scores = [0.9, 0.8, 0.9, 0.9, 0.9, 0.5, 0.1]   # contained box scores below its parent -> dropped
    b, s, idx = filter_boxes(boxes, scores, W, H, {"box_thr": 0.15})
    assert sorted(idx.tolist()) == [0]


def test_pred_and_coco_io(tmp_path):
    write_pred(tmp_path / "a.json", "a", 100, 50, [[1, 2, 3, 4]], [0.5], 0.1, source=["tile"])
    r = read_pred(tmp_path / "a.json")
    assert r["boxes"].shape == (1, 4) and r["source"] == ["tile"]
    write_coco(tmp_path / "gt.json", [{"stem": "a", "width": 100, "height": 50, "boxes": [[1, 2, 3, 4]]},
                                      {"stem": "b", "width": 10, "height": 10, "boxes": np.zeros((0, 4))}])
    gt = read_coco(tmp_path / "gt.json")
    np.testing.assert_allclose(gt["a"]["boxes"], [[1, 2, 3, 4]])
    assert gt["b"]["boxes"].shape == (0, 4)

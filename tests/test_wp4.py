import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval_det import coco_map, match_image, prf  # noqa: E402


def _gt():
    return {"a": {"width": 1000, "height": 800, "boxes": np.array([[0, 0, 100, 100], [200, 200, 300, 300]], np.float32)}}


def test_perfect_predictions():
    gt = _gt()
    pr = {"a": (gt["a"]["boxes"].copy(), np.array([0.9, 0.8]))}
    r = prf(gt, pr)
    assert r["precision"] == r["recall"] == 1.0
    m, ap50 = coco_map(gt, pr)
    assert abs(m - 1) < 1e-6 and abs(ap50 - 1) < 1e-6


def test_duplicate_and_miss():
    gt = _gt()
    b = np.array([[0, 0, 100, 100], [2, 2, 100, 100], [500, 500, 600, 600]], np.float32)   # dup + FP, 2nd GT missed
    tp, _, used = match_image(gt["a"]["boxes"], b, np.array([0.9, 0.8, 0.7]))
    assert tp.tolist() == [True, False, False] and used.tolist() == [True, False]
    r = prf(gt, {"a": (b, np.array([0.9, 0.8, 0.7]))})
    assert abs(r["precision"] - 1 / 3) < 1e-6 and r["recall"] == 0.5

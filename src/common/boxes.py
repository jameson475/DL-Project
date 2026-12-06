"""Box utilities. All boxes are xyxy in original-image pixels unless stated otherwise."""
import numpy as np


def as_array(boxes):
    a = np.asarray(boxes, dtype=np.float32)
    return a.reshape(-1, 4)


def area(b):
    b = as_array(b)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def iou_matrix(a, b):
    """Pairwise IoU between N boxes a and M boxes b -> (N, M)."""
    a, b = as_array(a), as_array(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def nms(boxes, scores, iou_thr=0.5):
    """Class-agnostic greedy NMS. Returns kept indices sorted by descending score."""
    boxes, scores = as_array(boxes), np.asarray(scores, dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=np.int64)


def group_suppress_mask(boxes, scores, contain=0.85, area_ratio=0.5, min_children=2):
    """True for boxes to drop.
    - a 'group' box that contains >= min_children smaller boxes (a whole shelf bay / row) is dropped;
    - a box containing exactly one smaller box keeps itself and drops the inner one if it scores at least as
      high (e.g. the food photo printed on a package).
    v1 (score-agnostic, dropped the inner boxes) removed ~31% of real products at thr 0.2 because large
    low-score group boxes deleted everything inside them, and made box counts non-monotonic in the threshold."""
    b, s = as_array(boxes), np.asarray(scores, dtype=np.float32)
    if len(b) < 2:
        return np.zeros(len(b), dtype=bool)
    ar = area(b)
    lt = np.maximum(b[:, None, :2], b[None, :, :2])
    rb = np.minimum(b[:, None, 2:], b[None, :, 2:])
    frac_in = np.clip(rb - lt, 0, None).prod(-1) / np.maximum(ar[:, None], 1e-9)   # share of i inside j
    np.fill_diagonal(frac_in, 0)
    inside = (frac_in > contain) & (ar[:, None] < area_ratio * ar[None, :])          # inside[i, j]: i in j
    n_child = inside.sum(0)
    drop = n_child >= min_children
    single = inside & (n_child[None, :] == 1) & ~drop[None, :] & (s[None, :] >= s[:, None])
    return drop | single.any(1)


def xyxy_to_xywh(b):
    b = as_array(b).copy()
    b[:, 2:] -= b[:, :2]
    return b


def xywh_to_xyxy(b):
    b = as_array(b).copy()
    b[:, 2:] += b[:, :2]
    return b


def scale(b, sx, sy=None):
    sy = sx if sy is None else sy
    return as_array(b) * np.array([sx, sy, sx, sy], dtype=np.float32)

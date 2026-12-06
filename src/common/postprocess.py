"""Shared detection post-processing (TRAINING_PLAN §3 B2 + box-in-box suppression from the pilot)."""
import numpy as np

from .boxes import area, as_array, group_suppress_mask, nms

DEFAULT = {
    "box_thr": 0.15,
    "min_area_frac": 0.0005,   # < 0.05% of image area
    "max_area_frac": 0.30,     # whole shelf / cabinet
    "max_aspect": 8.0,         # price strips, shelf edges
    "nms_iou": 0.5,
    "contain_thr": 0.85,       # group-box / box-in-box suppression; set None to disable
    "contain_area_ratio": 0.5,
    "max_det": 500,
}


def filter_boxes(boxes, scores, width, height, cfg=None, sources=None):
    """Returns (boxes, scores, kept_idx). cfg overrides DEFAULT. sources optionally restricts e.g. {'tile'}."""
    c = {**DEFAULT, **(cfg or {})}
    b, s = as_array(boxes), np.asarray(scores, dtype=np.float32)
    idx = np.arange(len(b))
    if len(b) == 0:
        return b, s, idx
    img_area = float(width) * float(height)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    ar = area(b)
    aspect = np.maximum(w, 1e-6) / np.maximum(h, 1e-6)
    m = (s >= c["box_thr"]) & (ar >= c["min_area_frac"] * img_area) & (ar <= c["max_area_frac"] * img_area)
    m &= (aspect <= c["max_aspect"]) & (aspect >= 1.0 / c["max_aspect"])
    if sources is not None:  # e.g. cfg use_sources=["full"] for the no-tiling ablation
        m &= np.isin(np.asarray(sources), list(c.get("use_sources", ["tile", "full"])))
    b, s, idx = b[m], s[m], idx[m]
    k = nms(b, s, c["nms_iou"])
    b, s, idx = b[k], s[k], idx[k]
    if c["contain_thr"] is not None and len(b) > 1:
        bad = group_suppress_mask(b, s, c["contain_thr"], c["contain_area_ratio"])
        b, s, idx = b[~bad], s[~bad], idx[~bad]
    return b[: c["max_det"]], s[: c["max_det"]], idx[: c["max_det"]]

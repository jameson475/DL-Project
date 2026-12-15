"""WP4: detection metrics against a COCO GT file (TRAINING_PLAN §4 B5, reused by WP5 / WP9).

python -m src.eval_det --gt data/annotations/test_gt.json --pred-dir data/preds/gdino_raw --thr 0.2
python -m src.eval_det --gt data/annotations/test_gt.json --pred-dir data/preds/yolov8n --no-filter

- P / R / F1: COCO-style greedy matching at IoU 0.5 (predictions in score order, each takes the unmatched GT box
  with the highest IoU >= 0.5), summed over all images (micro).
- mAP@0.5 and mAP@0.5:0.95: pycocotools, single class, maxDets raised to 1000 (the default 100 would cut dense shelves).
- Predictions are read from data/preds/<detector>/ (§11). Raw GDINO output is passed through the shared B2 filter
  (src/common/postprocess.filter_boxes) with box_thr = --thr; already-filtered detectors (YOLO) use --no-filter.
"""
import argparse, contextlib, io, json
from pathlib import Path

import numpy as np

from src.common.boxes import iou_matrix, xyxy_to_xywh
from src.common.io import read_coco, read_pred
from src.common.postprocess import filter_boxes

MAX_DETS = 1000


def match_image(gt, boxes, scores, iou_thr=0.5):
    """-> (tp flags in score order, sorted score array, matched gt mask)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    b, s = np.asarray(boxes, np.float32).reshape(-1, 4)[order], np.asarray(scores, np.float32)[order]
    tp, used = np.zeros(len(b), bool), np.zeros(len(gt), bool)
    if len(b) and len(gt):
        m = iou_matrix(b, gt)
        for i in range(len(b)):
            cand = np.where(~used, m[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                tp[i], used[j] = True, True
    return tp, s, used


def prf(gt, preds, iou_thr=0.5):
    """gt: {stem: {boxes}}, preds: {stem: (boxes, scores)} -> dict with micro P/R/F1 and per-image rows."""
    n_tp = n_pred = n_gt = 0
    rows = []
    for stem, g in gt.items():
        b, s = preds.get(stem, (np.zeros((0, 4)), np.zeros(0)))
        tp, _, _ = match_image(g["boxes"], b, s, iou_thr)
        t, p, n = int(tp.sum()), len(tp), len(g["boxes"])
        n_tp, n_pred, n_gt = n_tp + t, n_pred + p, n_gt + n
        pi, ri = t / max(p, 1), t / max(n, 1)
        rows.append({"stem": stem, "gt": n, "pred": p, "tp": t, "precision": round(pi, 4), "recall": round(ri, 4),
                     "f1": round(2 * pi * ri / max(pi + ri, 1e-9), 4)})
    P, R = n_tp / max(n_pred, 1), n_tp / max(n_gt, 1)
    return {"tp": n_tp, "n_pred": n_pred, "n_gt": n_gt, "precision": P, "recall": R,
            "f1": 2 * P * R / max(P + R, 1e-9), "per_image": rows}


def coco_map(gt, preds):
    """-> (mAP@0.5:0.95, mAP@0.5) with pycocotools."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    stems = sorted(gt)
    G = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "product"}]}
    D = []
    aid = 1
    for iid, s in enumerate(stems, 1):
        G["images"].append({"id": iid, "file_name": f"{s}.jpg", "width": gt[s]["width"], "height": gt[s]["height"]})
        for x in xyxy_to_xywh(gt[s]["boxes"]).tolist():
            G["annotations"].append({"id": aid, "image_id": iid, "category_id": 1, "bbox": x, "area": x[2] * x[3], "iscrowd": 0})
            aid += 1
        b, sc = preds.get(s, (np.zeros((0, 4)), np.zeros(0)))
        for x, c in zip(xyxy_to_xywh(np.asarray(b, np.float32).reshape(-1, 4)).tolist(), np.asarray(sc).tolist()):
            D.append({"image_id": iid, "category_id": 1, "bbox": x, "score": float(c)})
    if not D:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(); cg.dataset = G; cg.createIndex()
        cd = cg.loadRes(D)
        e = COCOeval(cg, cd, "bbox")
        e.params.maxDets = [10, 100, MAX_DETS]
        e.params.areaRng, e.params.areaRngLbl = [[0, 1e10]], ["all"]
        e.evaluate(); e.accumulate()
    pr = e.eval["precision"][:, :, 0, 0, -1]          # [iou, recall]
    ap = lambda a: float(np.mean(a[a > -1])) if (a > -1).any() else 0.0
    return ap(pr), ap(pr[0])


def load_preds(pred_dir, gt, cfg=None, filt=True, use_sources=None):
    """Read data/preds/<detector>/<stem>.json for every GT image; apply the B2 filter unless filt=False."""
    out, times = {}, {}
    for stem, g in gt.items():
        p = read_pred(Path(pred_dir) / f"{stem}.json")
        if (p["width"], p["height"]) != (g["width"], g["height"]):
            raise SystemExit(f"{stem}: pred size {p['width']}x{p['height']} != GT {g['width']}x{g['height']}")
        times[stem] = p
        if filt:
            c = dict(cfg or {})
            src = p.get("source")
            if use_sources is not None:
                c["use_sources"] = list(use_sources)
            b, s, _ = filter_boxes(p["boxes"], p["scores"], p["width"], p["height"], c,
                                   sources=src if use_sources is not None else None)
        else:
            b, s = p["boxes"], p["scores"]
        out[stem] = (b, s)
    return out, times


def evaluate(gt, preds, with_map=True):
    r = prf(gt, preds)
    if with_map:
        r["map"], r["ap50"] = coco_map(gt, preds)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--thr", type=float, default=None, help="box_thr for the B2 filter (default: pseudo_thr from configs/gdino.yaml)")
    ap.add_argument("--max-area", type=float, default=None)
    ap.add_argument("--no-filter", action="store_true", help="predictions are already final (e.g. YOLO)")
    ap.add_argument("--sources", default=None, help="comma list, e.g. 'full' for the no-tiling ablation")
    ap.add_argument("--out", default=None, help="optional per-image json")
    a = ap.parse_args()
    import yaml
    cfg_file = yaml.safe_load(open("configs/gdino.yaml")) if Path("configs/gdino.yaml").exists() else {}
    cfg = {k: cfg_file[k] for k in ("max_area_frac", "contain_thr", "nms_iou") if cfg_file.get(k) is not None}
    thr = a.thr if a.thr is not None else cfg_file.get("pseudo_thr")
    if not a.no_filter:
        if thr is None:
            raise SystemExit("give --thr (pseudo_thr is not locked yet)")
        cfg["box_thr"] = thr
    if a.max_area is not None:
        cfg["max_area_frac"] = a.max_area
    gt = read_coco(a.gt)
    preds, _ = load_preds(a.pred_dir, gt, cfg, filt=not a.no_filter,
                          use_sources=a.sources.split(",") if a.sources else None)
    r = evaluate(gt, preds)
    print(f"[eval] {Path(a.pred_dir).name} on {Path(a.gt).name} ({len(gt)} imgs, {r['n_gt']} GT): "
          f"P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} | mAP@0.5 {r['ap50']:.3f} "
          f"mAP@0.5:0.95 {r['map']:.3f} | {r['n_pred'] / len(gt):.1f} boxes/img")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()

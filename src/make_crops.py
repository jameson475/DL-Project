"""WP7 / D1: cut product crops for SKU labeling and retrieval.

python -m src.make_crops [--src images_1600] [--max-side 384]

- GT crops: every box of data/annotations/test_gt.json      -> data/crops/gt/<stem>__gt__<idx>.jpg
- pseudo crops: every other photo of train/val/test (keep=1), Grounding DINO boxes after the B2 filter at the
  LOCKED pseudo_thr (configs/gdino.yaml)                       -> data/crops/pseudo/<stem>__pseudo__<idx>.jpg
  (pseudo crops are only query candidates; the 28 GT images get GT crops only)
- 5% margin on each side; crops whose short side is < --min-side px in the source image are skipped.
- Source pixels come from data/images_1600 (default; products are 100-300 px there, features use 224 px) or
  data/images (--src images). Boxes are stored in ORIGINAL-image pixels either way (x1..y2 in index.csv = the box
  before the margin), so detections and GT can be matched to crops later.

Writes data/crops/index.csv: crop_id,file,stem,split,source,x1,y1,x2,y2   (TRAINING_PLAN §11)
"""
import argparse
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from src.common.io import read_coco, read_csv, read_pred, write_csv
from src.common.postprocess import filter_boxes

FIELDS = ["crop_id", "file", "stem", "split", "source", "x1", "y1", "x2", "y2"]


def crop_boxes(im, boxes, W, H, margin=0.05, min_side=32, max_side=384):
    """boxes in original pixels (W x H); im may be a resized copy. -> list of (idx, PIL crop) for kept boxes."""
    sx, sy = im.width / W, im.height / H
    out = []
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, float).reshape(-1, 4)):
        mx, my = margin * (x2 - x1), margin * (y2 - y1)
        a = [max(0, (x1 - mx) * sx), max(0, (y1 - my) * sy), min(im.width, (x2 + mx) * sx), min(im.height, (y2 + my) * sy)]
        if min(a[2] - a[0], a[3] - a[1]) < min_side:
            continue
        c = im.crop([round(v) for v in a])
        if max(c.size) > max_side:
            c.thumbnail((max_side, max_side), Image.LANCZOS)
        out.append((i, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--pred-dir", default=None, help="default <data-root>/preds/gdino_raw")
    ap.add_argument("--src", default="images_1600", choices=["images_1600", "images"])
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--min-side", type=int, default=32)
    ap.add_argument("--max-side", type=int, default=384, help="crops are downscaled to this long side")
    ap.add_argument("--force", action="store_true", help="re-cut crops that already exist")
    a = ap.parse_args()
    root = Path(a.data_root)
    cfg = yaml.safe_load(open("configs/gdino.yaml"))
    if cfg.get("pseudo_thr") is None:
        raise SystemExit("pseudo_thr is not locked yet (run WP4 first)")
    pcfg = {"box_thr": cfg["pseudo_thr"], **{k: cfg[k] for k in ("max_area_frac", "contain_thr", "nms_iou") if cfg.get(k) is not None}}
    pred_dir = Path(a.pred_dir or root / "preds" / "gdino_raw")
    img_dir = root / a.src
    out = root / "crops"
    meta = {r["stem"]: r for r in read_csv(root / "meta.csv")}
    gt = read_coco(root / "annotations" / "test_gt.json")

    jobs = [(s, "gt", g["boxes"]) for s, g in sorted(gt.items())]
    for s, r in sorted(meta.items()):
        if r["keep"] == "1" and r["split"] in ("train", "val", "test") and s not in gt:
            jobs.append((s, "pseudo", None))

    rows, missing, n_small = [], [], 0
    for stem, src, boxes in tqdm(jobs, desc="crops"):
        r = meta[stem]
        W, H = int(r["width"]), int(r["height"])
        f = img_dir / f"{stem}.jpg"
        if not f.exists():
            missing.append(stem)
            continue
        if boxes is None:
            p = read_pred(pred_dir / f"{stem}.json")
            boxes, _, _ = filter_boxes(p["boxes"], p["scores"], W, H, pcfg)
        d = out / src
        d.mkdir(parents=True, exist_ok=True)
        with Image.open(f) as im:
            im = im.convert("RGB")
            kept = crop_boxes(im, boxes, W, H, a.margin, a.min_side, a.max_side)
        n_small += len(boxes) - len(kept)
        for i, c in kept:
            cid = f"{stem}__{src}__{i}"
            fp = d / f"{cid}.jpg"
            if a.force or not fp.exists():
                c.save(fp, quality=92)
            x1, y1, x2, y2 = [round(float(v), 1) for v in boxes[i]]
            rows.append({"crop_id": cid, "file": str(fp.relative_to(root)), "stem": stem, "split": r["split"],
                         "source": src, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    write_csv(out / "index.csv", rows, FIELDS)
    n = {k: sum(x["source"] == k for x in rows) for k in ("gt", "pseudo")}
    print(f"[crops] gt {n['gt']} (from {len(gt)} test GT images), pseudo {n['pseudo']} "
          f"(thr {pcfg['box_thr']}); skipped {n_small} boxes with short side < {a.min_side}px -> {out / 'index.csv'}")
    if missing:
        print(f"[crops] WARNING {len(missing)} images missing in {img_dir}: {missing[:5]}{' ...' if len(missing) > 5 else ''}")


if __name__ == "__main__":
    main()

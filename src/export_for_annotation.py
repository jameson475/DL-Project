"""WP3 / B3: pick val + test images for human correction and export Grounding DINO pre-labels for CVAT.

python -m src.export_for_annotation [--n-val 8] [--n-test 28] [--test-parts 3] [--thr 0.15]

Selection (does NOT look at detector output, so the GT subset is not biased toward easy images):
  - every session of the split gets >= 1 image; the rest is allocated by session size (largest remainder);
  - inside a session images are taken evenly spaced in time (no two neighbouring shots).
Test images are divided into --test-parts packs (one per annotator) with balanced pre-label counts.

Pre-labels: data/preds/gdino_raw + filter_boxes(box_thr=--thr), drawn on the images_1600 copies
(lighter in CVAT). merge_coco.py scales the corrected boxes back to original-image pixels.

Writes annotation_pack/
  selection.csv                         stem, split, part, session, store, datetime, n_prelabel
  <part>/images/<stem>.jpg              part in {val, test_A, test_B, ...}; images_1600 copies (no EXIF)
  <part>/prelabels_<part>.json          COCO 1.0, label "product", 1600-px coordinates -> CVAT "Upload annotations"
  <part>/preview/<stem>.jpg             pre-labels drawn on the image (optional sanity check)
"""
import argparse, csv, json, shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from src.common.io import read_csv, read_pred
from src.common.postprocess import filter_boxes

PACK = Path("annotation_pack")


def allocate(sizes, n):
    """sizes: {session: n_images}. >= 1 per session (if n allows), rest proportional, capped by size."""
    sess = sorted(sizes, key=lambda s: -sizes[s])
    if n <= len(sess):
        return {s: (1 if i < n else 0) for i, s in enumerate(sess)}
    alloc = {s: 1 for s in sess}
    rest, cap = n - len(sess), {s: sizes[s] - 1 for s in sess}
    tot = sum(cap.values())
    if rest >= tot:
        return {s: sizes[s] for s in sess}
    quota = {s: rest * cap[s] / tot for s in sess}
    for s in sess:
        alloc[s] += int(quota[s])
    left = n - sum(alloc.values())
    for s in sorted(sess, key=lambda s: -(quota[s] - int(quota[s]))):
        if left == 0:
            break
        if alloc[s] < sizes[s]:
            alloc[s] += 1
            left -= 1
    return alloc


def spaced(rows, k):
    """k evenly spaced (centred) rows of a time-sorted list."""
    m = len(rows)
    idx = sorted({min(m - 1, int((i + 0.5) * m / k)) for i in range(k)})
    return [rows[i] for i in idx]


def select(rows, n):
    by = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["datetime"], r["stem"])):
        by[r["session"]].append(r)
    alloc = allocate({s: len(v) for s, v in by.items()}, n)
    out = []
    for s, v in by.items():
        if alloc[s]:
            out += spaced(v, alloc[s])
    return sorted(out, key=lambda r: (r["datetime"], r["stem"]))


def split_parts(rows, counts, n_parts, per_image=20):
    """Greedy balance of annotation load (pre-label boxes + a fixed per-image overhead)."""
    names = [f"test_{chr(65 + i)}" for i in range(n_parts)]
    load = {p: 0 for p in names}
    part = {}
    for r in sorted(rows, key=lambda r: -counts[r["stem"]]):
        p = min(names, key=lambda p: (load[p], names.index(p)))
        part[r["stem"]] = p
        load[p] += counts[r["stem"]] + per_image
    return part


def small_size(w, h, long_side=1600):
    s = long_side / max(w, h)
    return (w, h) if s >= 1 else (round(w * s), round(h * s))


def coco_for_cvat(items):
    """items: [{stem, width, height, boxes (xyxy, in this image's pixels)}] -> COCO 1.0 dict CVAT can import."""
    coco = {"info": {"description": "Grounding DINO pre-labels"}, "licenses": [],
            "images": [], "annotations": [], "categories": [{"id": 1, "name": "product", "supercategory": ""}]}
    aid = 1
    for iid, it in enumerate(items, 1):
        coco["images"].append({"id": iid, "file_name": f"{it['stem']}.jpg", "width": it["width"], "height": it["height"]})
        for x1, y1, x2, y2 in np.asarray(it["boxes"], float).reshape(-1, 4):
            w, h = x2 - x1, y2 - y1
            coco["annotations"].append({"id": aid, "image_id": iid, "category_id": 1, "segmentation": [],
                                        "area": round(w * h, 2), "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                                        "iscrowd": 0, "attributes": {"occluded": False}})
            aid += 1
    return coco


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--pred-dir", default=None, help="default <data-root>/preds/gdino_raw")
    ap.add_argument("--n-val", type=int, default=8)
    ap.add_argument("--n-test", type=int, default=28)
    ap.add_argument("--test-parts", type=int, default=3)
    ap.add_argument("--thr", type=float, default=None, help="default configs/gdino.yaml annotation_prelabel_thr")
    ap.add_argument("--out", default=str(PACK))
    ap.add_argument("--no-images", action="store_true", help="only write selection + json (sizes from meta.csv)")
    a = ap.parse_args()
    root, out = Path(a.data_root), Path(a.out)
    cfg = yaml.safe_load(open("configs/gdino.yaml")) if Path("configs/gdino.yaml").exists() else {}
    thr = a.thr if a.thr is not None else cfg.get("annotation_prelabel_thr", 0.15)
    pcfg = {"box_thr": thr}
    for k in ("max_area_frac", "contain_thr", "nms_iou"):
        if k in cfg:
            pcfg[k] = cfg[k]
    pred_dir = Path(a.pred_dir or root / "preds" / "gdino_raw")
    img_dir = root / "images_1600"

    meta = [r for r in read_csv(root / "meta.csv") if r["keep"] == "1"]
    sel = {"val": select([r for r in meta if r["split"] == "val"], a.n_val),
           "test": select([r for r in meta if r["split"] == "test"], a.n_test)}

    items, counts = {}, {}
    for r in sel["val"] + sel["test"]:
        p = read_pred(pred_dir / f"{r['stem']}.json")
        W, H = int(r["width"]), int(r["height"])
        assert (p["width"], p["height"]) == (W, H), f"{r['stem']}: pred size {p['width']}x{p['height']} != meta {W}x{H}"
        b, s, _ = filter_boxes(p["boxes"], p["scores"], W, H, pcfg)
        if not a.no_images:
            with Image.open(img_dir / f"{r['stem']}.jpg") as im:
                w, h = im.size
        else:
            w, h = small_size(W, H)
        items[r["stem"]] = {"stem": r["stem"], "width": w, "height": h,
                            "boxes": b * np.array([w / W, h / H, w / W, h / H], np.float32)}
        counts[r["stem"]] = len(b)

    part = {r["stem"]: "val" for r in sel["val"]}
    part.update(split_parts(sel["test"], counts, a.test_parts))

    if out.exists():
        shutil.rmtree(out)
    rows = []
    for sp in ("val", "test"):
        for r in sel[sp]:
            rows.append({"stem": r["stem"], "split": sp, "part": part[r["stem"]], "session": r["session"],
                         "store": r["store"], "datetime": r["datetime"], "n_prelabel": counts[r["stem"]]})
    for pname in sorted(set(part.values()), key=lambda p: (p != "val", p)):
        stems = [x["stem"] for x in rows if x["part"] == pname]
        d = out / pname
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / f"prelabels_{pname}.json").write_text(json.dumps(coco_for_cvat([items[s] for s in stems])))
        if not a.no_images:
            (d / "preview").mkdir(exist_ok=True)
            for s in stems:
                shutil.copy2(img_dir / f"{s}.jpg", d / "images" / f"{s}.jpg")
                im = Image.open(img_dir / f"{s}.jpg").convert("RGB")
                dr = ImageDraw.Draw(im)
                for bb in items[s]["boxes"]:
                    dr.rectangle(bb.tolist(), outline=(0, 255, 0), width=2)
                im.save(d / "preview" / f"{s}.jpg", quality=85)
        n = sum(counts[s] for s in stems)
        print(f"[WP3] {pname:7s} {len(stems):2d} images, {n:5d} pre-label boxes ({n / max(len(stems), 1):.0f}/img)")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for sp in ("val", "test"):
        allsess = {r["session"] for r in meta if r["split"] == sp}
        got = {r["session"] for r in sel[sp]}
        print(f"[WP3] {sp}: {len(sel[sp])} images, sessions covered {len(got)}/{len(allsess)}")
    print(f"[WP3] pre-label thr {thr}; pack -> {out}/  (see docs/ANNOTATION_GUIDE.md)")


if __name__ == "__main__":
    main()

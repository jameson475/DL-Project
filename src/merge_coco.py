"""WP3: merge CVAT COCO exports into data/annotations/{val,test}_gt.json (TRAINING_PLAN §11 format).

python -m src.merge_coco --split val  annotation_exports/val.zip
python -m src.merge_coco --split test annotation_exports/test_A.zip annotation_exports/test_B.zip annotation_exports/test_C.zip

Inputs: CVAT "Export task dataset" -> COCO 1.0 zips (annotations/instances_default.json inside) or bare .json files.
- keeps only the "product" label (others are reported and dropped); rotated boxes are refused;
- scales boxes from the annotated image size (1600 px copies) to the original size in meta.csv, clips to the image;
- image ids / annotation ids are renumbered, so exports from several people never collide;
- refuses duplicate images across inputs and images that are not in the requested split;
- warns about images of annotation_pack/selection.csv that are missing.
"""
import argparse, json, zipfile
from pathlib import Path

import numpy as np

from src.common.boxes import xywh_to_xyxy
from src.common.io import read_csv, write_coco


def load_export(path):
    p = Path(path)
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            js = [n for n in z.namelist() if n.endswith(".json") and "annotations/" in n] or \
                 [n for n in z.namelist() if n.endswith(".json")]
            if len(js) != 1:
                raise SystemExit(f"{p}: expected one COCO json inside, found {js}")
            return json.loads(z.read(js[0]))
    return json.loads(p.read_text())


def convert(coco, meta, src="", label="product"):
    """-> ({stem: {stem,width,height,boxes(xyxy original px)}}, messages)."""
    msgs = []
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    keep_cat = {i for i, n in cats.items() if n.strip().lower() == label}
    if not keep_cat:
        raise SystemExit(f"{src}: no '{label}' category in {sorted(cats.values())}")
    other = sorted({cats[a["category_id"]] for a in coco["annotations"] if a["category_id"] not in keep_cat})
    if other:
        msgs.append(f"{src}: dropped labels {other}")
    imgs = {}
    for im in coco["images"]:
        stem = Path(im["file_name"]).stem.lower()
        if stem not in meta:
            raise SystemExit(f"{src}: image {im['file_name']} is not in meta.csv")
        W, H = int(meta[stem]["width"]), int(meta[stem]["height"])
        imgs[im["id"]] = {"stem": stem, "width": W, "height": H, "sx": W / im["width"], "sy": H / im["height"], "b": []}
        if abs(W / im["width"] - H / im["height"]) > 0.01 * W / im["width"]:
            raise SystemExit(f"{src}: {stem} annotated at {im['width']}x{im['height']}, original {W}x{H}: "
                             "aspect ratio differs (rotated image?)")
    for a in coco["annotations"]:
        if a["category_id"] not in keep_cat:
            continue
        if abs(float((a.get("attributes") or {}).get("rotation", 0) or 0)) > 0.5:
            raise SystemExit(f"{src}: annotation {a['id']} on {imgs[a['image_id']]['stem']} is rotated; un-rotate it in CVAT")
        imgs[a["image_id"]]["b"].append(a["bbox"])
    out = {}
    for v in imgs.values():
        b = xywh_to_xyxy(v["b"]) if v["b"] else np.zeros((0, 4), np.float32)
        b = b * np.array([v["sx"], v["sy"], v["sx"], v["sy"]], np.float32)
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, v["width"])
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, v["height"])
        ok = (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)
        if (~ok).any():
            msgs.append(f"{src}: {v['stem']}: dropped {int((~ok).sum())} degenerate boxes")
        out[v["stem"]] = {"stem": v["stem"], "width": v["width"], "height": v["height"], "boxes": b[ok]}
    return out, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--selection", default="annotation_pack/selection.csv")
    ap.add_argument("--out", default=None, help="default <data-root>/annotations/<split>_gt.json")
    a = ap.parse_args()
    root = Path(a.data_root)
    meta = {r["stem"]: r for r in read_csv(root / "meta.csv")}
    merged = {}
    for p in a.inputs:
        imgs, msgs = convert(load_export(p), meta, src=Path(p).name)
        for m in msgs:
            print("[merge] " + m)
        for stem, im in imgs.items():
            if meta[stem]["split"] != a.split:
                raise SystemExit(f"{p}: {stem} has split={meta[stem]['split']}, not {a.split}")
            if stem in merged:
                raise SystemExit(f"{p}: {stem} also appears in an earlier input")
            merged[stem] = im
        print(f"[merge] {Path(p).name}: {len(imgs)} images, {sum(len(v['boxes']) for v in imgs.values())} boxes")
    if Path(a.selection).exists():
        want = {r["stem"] for r in read_csv(a.selection) if r["split"] == a.split}
        miss, extra = sorted(want - set(merged)), sorted(set(merged) - want)
        if miss:
            print(f"[merge] WARNING {len(miss)} selected {a.split} images missing: {miss}")
        if extra:
            print(f"[merge] note: {len(extra)} images not in selection.csv: {extra}")
    out = Path(a.out or root / "annotations" / f"{a.split}_gt.json")
    images = [merged[s] for s in sorted(merged)]
    write_coco(out, images)
    n = sum(len(v["boxes"]) for v in images)
    print(f"[merge] -> {out}: {len(images)} images, {n} boxes ({n / max(len(images), 1):.1f}/img). "
          f"Next: python -m src.check_gt {out}")


if __name__ == "__main__":
    main()

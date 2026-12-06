"""WP3: sanity checks for data/annotations/{val,test}_gt.json.

python -m src.check_gt data/annotations/val_gt.json [data/annotations/test_gt.json ...]

Errors (exit code 1): wrong category, image not in meta.csv / wrong split / size mismatch, boxes outside the image,
duplicate image ids or annotation ids.
Warnings: images with 0 boxes, near-duplicate boxes (IoU > 0.9, usually a pre-label left under a redrawn box),
boxes the B2 filter can never produce (< 0.05% / > 30% of the image, aspect > 8), a val/test image in both files.
Also reports how much the annotators changed the Grounding DINO pre-labels (IoU >= 0.5 matching):
kept / deleted / added and how tight the kept ones were -> results/gt_check.md (useful for the report).
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from src.common.boxes import area, iou_matrix
from src.common.io import read_coco, read_csv, read_pred
from src.common.postprocess import DEFAULT, filter_boxes


def greedy_match(gt, pr, thr=0.5):
    """-> list of (gt_idx, pred_idx, iou), greedy on IoU."""
    if len(gt) == 0 or len(pr) == 0:
        return []
    m = iou_matrix(gt, pr)
    pairs, used_g, used_p = [], set(), set()
    for flat in np.argsort(-m, axis=None):
        g, p = divmod(int(flat), m.shape[1])
        if m[g, p] < thr:
            break
        if g in used_g or p in used_p:
            continue
        used_g.add(g); used_p.add(p); pairs.append((g, p, float(m[g, p])))
    return pairs


def check_file(path, meta, pred_dir, pre_cfg):
    errs, warns, rows = [], [], []
    c = json.loads(Path(path).read_text())
    cats = {x["id"]: x["name"] for x in c.get("categories", [])}
    if cats != {1: "product"}:
        errs.append(f"categories must be [{{id 1, product}}], got {cats}")
    for key in ("images", "annotations"):
        dup = [k for k, n in Counter(x["id"] for x in c[key]).items() if n > 1]
        if dup:
            errs.append(f"duplicate {key} ids: {dup[:5]}")
    gt = read_coco(path)
    split = Path(path).stem.replace("_gt", "")
    for stem, g in sorted(gt.items()):
        r = meta.get(stem)
        if r is None:
            errs.append(f"{stem}: not in meta.csv"); continue
        if split in ("val", "test") and r["split"] != split:
            errs.append(f"{stem}: split={r['split']} in {Path(path).name}")
        W, H = int(r["width"]), int(r["height"])
        if (g["width"], g["height"]) != (W, H):
            errs.append(f"{stem}: size {g['width']}x{g['height']} != original {W}x{H} (merge_coco scales to original)")
        b = g["boxes"]
        out = (b[:, 0] < -1) | (b[:, 1] < -1) | (b[:, 2] > W + 1) | (b[:, 3] > H + 1) | (b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])
        if out.any():
            errs.append(f"{stem}: {int(out.sum())} boxes outside the image or empty")
        if len(b) == 0:
            warns.append(f"{stem}: no boxes")
        frac = area(b) / (W * H)
        wh = np.maximum(b[:, 2:] - b[:, :2], 1e-6)
        asp = np.maximum(wh[:, 0] / wh[:, 1], wh[:, 1] / wh[:, 0])
        n_small, n_big, n_asp = int((frac < DEFAULT["min_area_frac"]).sum()), int((frac > DEFAULT["max_area_frac"]).sum()), int((asp > DEFAULT["max_aspect"]).sum())
        if len(b) > 1:
            m = iou_matrix(b, b); np.fill_diagonal(m, 0)
            n_dup = int((np.triu(m) > 0.9).sum())
            if n_dup:
                warns.append(f"{stem}: {n_dup} near-duplicate box pairs (IoU > 0.9)")
        row = {"stem": stem, "n_gt": len(b), "small": n_small, "big": n_big, "aspect": n_asp,
               "kept": "", "deleted": "", "added": "", "iou_kept": ""}
        pf = Path(pred_dir) / f"{stem}.json"
        if pf.exists():
            p = read_pred(pf)
            pb, _, _ = filter_boxes(p["boxes"], p["scores"], W, H, pre_cfg)
            pairs = greedy_match(b, pb)
            row.update(kept=len(pairs), deleted=len(pb) - len(pairs), added=len(b) - len(pairs),
                       iou_kept=round(float(np.mean([x[2] for x in pairs])), 3) if pairs else "")
        rows.append(row)
    return gt, errs, warns, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--pred-dir", default=None, help="default <data-root>/preds/gdino_raw")
    ap.add_argument("--report", default="results/gt_check.md")
    a = ap.parse_args()
    root = Path(a.data_root)
    meta = {r["stem"]: r for r in read_csv(root / "meta.csv")}
    cfg = yaml.safe_load(open("configs/gdino.yaml")) if Path("configs/gdino.yaml").exists() else {}
    pre_cfg = {"box_thr": cfg.get("annotation_prelabel_thr", 0.15),
               **{k: cfg[k] for k in ("max_area_frac", "contain_thr", "nms_iou") if k in cfg}}
    pred_dir = a.pred_dir or root / "preds" / "gdino_raw"
    lines, n_err, seen = ["# GT check", ""], 0, {}
    for f in a.files:
        gt, errs, warns, rows = check_file(f, meta, pred_dir, pre_cfg)
        for s in gt:
            if s in seen:
                errs.append(f"{s}: also in {seen[s]}")
            seen[s] = Path(f).name
        n_err += len(errs)
        tot = lambda k: sum(r[k] for r in rows if r[k] != "")
        n_gt = tot("n_gt")
        head = f"## {Path(f).name}: {len(gt)} images, {n_gt} boxes ({n_gt / max(len(gt), 1):.1f}/img)"
        print(head.replace("## ", "[check] "))
        for e in errs:
            print(f"  ERROR {e}")
        for w in warns:
            print(f"  warn  {w}")
        lines += [head, ""] + [f"- ERROR {e}" for e in errs] + [f"- warn {w}" for w in warns]
        if any(r["kept"] != "" for r in rows):
            k, d, ad = tot("kept"), tot("deleted"), tot("added")
            ious = [r["iou_kept"] for r in rows if r["iou_kept"] != ""]
            summ = (f"vs pre-labels (thr {pre_cfg['box_thr']}): kept {k}, deleted {d}, added {ad} -> "
                    f"pre-label precision {k / max(k + d, 1):.2f}, recall {k / max(k + ad, 1):.2f}; "
                    f"mean IoU of kept boxes {np.mean(ious):.3f}" if ious else "")
            print("  " + summ)
            lines += ["", summ]
        lines += ["", "| image | GT | kept | deleted | added | IoU kept | <0.05% | >30% | aspect>8 |", "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['stem']} | {r['n_gt']} | {r['kept']} | {r['deleted']} | {r['added']} | {r['iou_kept']} | "
                  f"{r['small']} | {r['big']} | {r['aspect']} |" for r in rows]
        lines.append("")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(lines) + "\n")
    print(f"[check] report -> {a.report}; {'OK' if n_err == 0 else f'{n_err} ERRORS'}")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()

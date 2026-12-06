"""WP4 / B4 + B5: choose the Grounding DINO threshold on val, lock it, then report E1 on test.

python -m src.run_e1                # sweep on val, lock pseudo_thr + max_area_frac in configs/gdino.yaml, report on test
python -m src.run_e1 --no-lock      # dry run: do not touch configs/gdino.yaml

B4 (val only): box_thr in configs sweep_box_thr x max_area_frac in --max-areas, tiled (+full) predictions.
   The setting with the highest val F1 is written to configs/gdino.yaml (pseudo_thr, max_area_frac) and is then
   LOCKED: a second run refuses to change it (use --force only if the GT itself changed).
   The no-tiling ablation (full-image boxes only) gets its own threshold chosen on val the same way.
B5 (test): every threshold of the sweep at the locked max_area_frac (P/R/F1/mAP), PR curve, tiled vs full-image,
   recall ceiling (GT boxes the B2 filter can never output), per-image table, 3 best + 3 worst images
   (TP green, FP red, FN yellow). The test set is never used to choose anything.

Writes results/e1/: E1_report.md, val_sweep.csv, test_thr.csv, test_ablation.csv, test_per_image.csv,
pr_curve.png, viz/{best,worst}_<stem>.jpg
"""
import argparse, re
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from src.common.boxes import area
from src.common.io import read_coco, write_csv
from src.common.postprocess import DEFAULT
from src.eval_det import evaluate, load_preds, match_image

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
SOURCES = {"tiled": None, "full": ["full"]}          # None = tile + full boxes (the B1 setting)


def run(gt, pred_dir, cfg, thr, max_area, sources, with_map=True):
    c = {**cfg, "box_thr": thr, "max_area_frac": max_area}
    preds, raw = load_preds(pred_dir, gt, c, use_sources=SOURCES[sources])
    r = evaluate(gt, preds, with_map)
    r["preds"], r["raw"] = preds, raw
    return r


def row(name, r, gt, **extra):
    return {**extra, "setting": name, "precision": round(r["precision"], 4), "recall": round(r["recall"], 4),
            "f1": round(r["f1"], 4), "ap50": round(r.get("ap50", float("nan")), 4),
            "map": round(r.get("map", float("nan")), 4), "boxes_per_img": round(r["n_pred"] / len(gt), 1),
            "tp": r["tp"], "n_pred": r["n_pred"], "n_gt": r["n_gt"]}


def best(rows):
    """Highest F1; ties -> higher threshold (fewer boxes)."""
    return max(rows, key=lambda x: (x["f1"], x["box_thr"]))


def lock_config(path, thr, max_area, force):
    txt = Path(path).read_text()
    cur = yaml.safe_load(txt).get("pseudo_thr")
    if cur is not None and not force:
        if abs(cur - thr) > 1e-9:
            raise SystemExit(f"pseudo_thr is already LOCKED at {cur} (this run picked {thr}); "
                             "re-run with --force only if val_gt changed")
        return False
    txt = re.sub(r"(?m)^pseudo_thr:.*$", f"pseudo_thr: {thr}          # LOCKED by src/run_e1.py (best F1 on val_gt)", txt)
    txt = re.sub(r"(?m)^max_area_frac:[^#\n]*", f"max_area_frac: {max_area}    ", txt)
    Path(path).write_text(txt)
    return True


def recall_ceiling(gt, cfg):
    """GT boxes the B2 geometry filters can never output (area / aspect)."""
    c = {**DEFAULT, **cfg}
    n = big = small = asp = 0
    for g in gt.values():
        b = g["boxes"]
        if not len(b):
            continue
        fr = area(b) / (g["width"] * g["height"])
        wh = np.maximum(b[:, 2:] - b[:, :2], 1e-6)
        a = np.maximum(wh[:, 0] / wh[:, 1], wh[:, 1] / wh[:, 0])
        n += len(b)
        big += int((fr > c["max_area_frac"]).sum())
        small += int((fr < c["min_area_frac"]).sum())
        asp += int((a > c["max_aspect"]).sum())
    return {"n_gt": n, "too_big": big, "too_small": small, "aspect": asp}


def pr_curve(gt, pred_dir, cfg, max_area, thr_grid):
    out = {}
    for name in SOURCES:
        pts = []
        for t in thr_grid:
            r = run(gt, pred_dir, cfg, float(t), max_area, name, with_map=False)
            pts.append((float(t), r["precision"], r["recall"], r["f1"]))
        out[name] = pts
    return out


def plot_pr(curves, marks, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=150)
    labels = {"tiled": "3x3 tiles + full image", "full": "full image only"}
    for (name, pts), col in zip(curves.items(), (BLUE, ORANGE)):
        p, r = [x[1] for x in pts], [x[2] for x in pts]
        ax.plot(r, p, color=col, lw=2, label=labels[name])
        t, mp, mr = marks[name]
        ax.plot([mr], [mp], "o", ms=8, color=col, mec="white", mew=2, zorder=3)
        ax.annotate(f"thr {t:g}", (mr, mp), xytext=(8, 6), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlabel("Recall (IoU 0.5)", color=INK2)
    ax.set_ylabel("Precision", color=INK2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_case(img_path, g, b, s, out, label):
    im = Image.open(img_path).convert("RGB")
    sx, sy = im.width / g["width"], im.height / g["height"]
    tp, ss, used = match_image(g["boxes"], b, s)
    order = np.argsort(-np.asarray(s), kind="stable")
    pb = np.asarray(b).reshape(-1, 4)[order]
    d = ImageDraw.Draw(im)
    sc = lambda x: [x[0] * sx, x[1] * sy, x[2] * sx, x[3] * sy]
    for x in g["boxes"][~used]:
        d.rectangle(sc(x), outline=(255, 210, 0), width=4)          # FN yellow
    for x, t in zip(pb, tp):
        d.rectangle(sc(x), outline=(0, 200, 0) if t else (230, 30, 30), width=3)
    d.rectangle([0, 0, 760, 34], fill=(0, 0, 0))
    d.text((8, 8), label, fill=(255, 255, 255))
    im.save(out, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--pred-dir", default=None, help="default <data-root>/preds/gdino_raw")
    ap.add_argument("--config", default="configs/gdino.yaml")
    ap.add_argument("--max-areas", default="0.15,0.30")
    ap.add_argument("--out", default="results/e1")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--force", action="store_true", help="overwrite an already locked pseudo_thr")
    a = ap.parse_args()
    root, out = Path(a.data_root), Path(a.out)
    (out / "viz").mkdir(parents=True, exist_ok=True)
    pred_dir = Path(a.pred_dir or root / "preds" / "gdino_raw")
    cfgf = yaml.safe_load(open(a.config))
    base = {k: cfgf[k] for k in ("contain_thr", "nms_iou") if cfgf.get(k) is not None}
    thrs = [float(t) for t in cfgf.get("sweep_box_thr", [0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30])]
    areas = [float(x) for x in a.max_areas.split(",")]
    val, test = read_coco(root / "annotations" / "val_gt.json"), read_coco(root / "annotations" / "test_gt.json")
    print(f"[E1] val {len(val)} imgs / {sum(len(g['boxes']) for g in val.values())} GT, "
          f"test {len(test)} imgs / {sum(len(g['boxes']) for g in test.values())} GT")

    # ---- B4: val sweep ----
    vrows = []
    for src in SOURCES:
        for ma in areas:
            for t in thrs:
                r = run(val, pred_dir, base, t, ma, src)
                vrows.append(row(f"{src}", r, val, sources=src, box_thr=t, max_area_frac=ma))
                print(f"[B4] val {src:5s} max_area {ma:.2f} thr {t:.3f}: P {r['precision']:.3f} R {r['recall']:.3f} "
                      f"F1 {r['f1']:.3f} AP50 {r['ap50']:.3f}")
    write_csv(out / "val_sweep.csv", vrows, list(vrows[0]))
    pick = {s: best([x for x in vrows if x["sources"] == s]) for s in SOURCES}
    thr, ma = pick["tiled"]["box_thr"], pick["tiled"]["max_area_frac"]
    print(f"[B4] best on val (tiled): thr {thr}, max_area_frac {ma}, F1 {pick['tiled']['f1']:.3f}")
    if not a.no_lock:
        changed = lock_config(a.config, thr, ma, a.force)
        print(f"[B4] {'LOCKED' if changed else 'already locked, unchanged:'} pseudo_thr {thr}, max_area_frac {ma} -> {a.config}")

    # ---- B5: test ----
    trows = []
    for t in thrs:
        r = run(test, pred_dir, base, t, ma, "tiled")
        trows.append(row("tiled", r, test, box_thr=t, max_area_frac=ma, locked=int(t == thr)))
    write_csv(out / "test_thr.csv", trows, list(trows[0]))

    abl, res = [], {}
    for src in SOURCES:
        p = pick[src]
        r = run(test, pred_dir, base, p["box_thr"], p["max_area_frac"], src)
        r_low = run(test, pred_dir, base, min(thrs), p["max_area_frac"], src)   # mAP with the full score range
        res[src] = r
        raw = r["raw"].values()
        t_full = np.mean([x.get("time_full_s", np.nan) for x in raw])
        t_tile = np.mean([x.get("time_tiles_s", np.nan) for x in raw])
        abl.append({**row(src, r, test, box_thr=p["box_thr"], max_area_frac=p["max_area_frac"]),
                    "val_f1": p["f1"], "map_at_min_thr": round(r_low["map"], 4), "ap50_at_min_thr": round(r_low["ap50"], 4),
                    "sec_per_img": round(t_full + (t_tile if src == "tiled" else 0), 2)})
    write_csv(out / "test_ablation.csv", abl, list(abl[0]))

    per = res["tiled"]["per_image"]
    write_csv(out / "test_per_image.csv", per, list(per[0]))
    ceil = recall_ceiling(test, {**base, "max_area_frac": ma})

    grid = np.round(np.arange(0.08, 0.61, 0.01), 3)
    curves = pr_curve(test, pred_dir, base, ma, grid)
    marks = {s: (pick[s]["box_thr"], res[s]["precision"], res[s]["recall"]) for s in SOURCES}
    plot_pr(curves, marks, out / "pr_curve.png", "Grounding DINO on test: precision vs recall over box_thr")
    write_csv(out / "pr_curve.csv", [{"sources": s, "box_thr": t, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
                                     for s, pts in curves.items() for t, p, r, f in pts],
              ["sources", "box_thr", "precision", "recall", "f1"])

    img_dir = root / "images_1600"
    ranked = sorted(per, key=lambda x: x["f1"])
    cases = [("worst", x) for x in ranked[:3]] + [("best", x) for x in ranked[::-1][:3]]
    for kind, x in cases:
        f = img_dir / f"{x['stem']}.jpg"
        if f.exists():
            b, s = res["tiled"]["preds"][x["stem"]]
            draw_case(f, test[x["stem"]], b, s, out / "viz" / f"{kind}_{x['stem']}.jpg",
                      f"{x['stem']}  F1 {x['f1']:.2f}  P {x['precision']:.2f}  R {x['recall']:.2f}  "
                      f"GT {x['gt']}  pred {x['pred']}   green TP / red FP / yellow FN")

    # ---- report ----
    fmt = lambda r: (f"| {r['box_thr']:g} | {r['max_area_frac']:g} | {r['precision']:.3f} | {r['recall']:.3f} | "
                     f"**{r['f1']:.3f}** | {r['ap50']:.3f} | {r['map']:.3f} | {r['boxes_per_img']} |")
    hdr = ["| box_thr | max_area | P | R | F1 | mAP@0.5 | mAP@.5:.95 | boxes/img |", "|---|---|---|---|---|---|---|---|"]
    L = ["# E1 — Grounding DINO (teacher) on the human-corrected GT", "",
         f"val {len(val)} images / {sum(len(g['boxes']) for g in val.values())} boxes (threshold selection only); "
         f"test {len(test)} images / {ceil['n_gt']} boxes (reported). Matching: IoU 0.5, greedy in score order; "
         "mAP with pycocotools (maxDets 1000). Predictions: `data/preds/gdino_raw` + B2 filter.", "",
         "## B4 — threshold chosen on val", "",
         f"**Locked: pseudo_thr = {thr}, max_area_frac = {ma}** (best val F1 = {pick['tiled']['f1']:.3f}, tiled). "
         f"No-tiling ablation: best val thr {pick['full']['box_thr']}, max_area {pick['full']['max_area_frac']}.", "",
         "Val sweep (3x3 tiles + full image):", ""] + hdr + \
        [fmt(r) for r in vrows if r["sources"] == "tiled"] + ["",
         "## B5 — test, every threshold (max_area_frac locked)", ""] + hdr + \
        [fmt(r) + (" ← locked" if r["locked"] else "") for r in trows] + ["",
         "Note: mAP is computed on the boxes left after the threshold, so it is truncated at high thresholds; "
         "the comparable teacher mAP is the one at the lowest threshold (ablation table, `mAP @ min thr`).", "",
         "## Tiled vs full image (each with its own val-chosen threshold)", "",
         "| setting | thr | P | R | F1 | mAP@0.5 | mAP@.5:.95 | mAP@0.5 @ min thr | mAP@.5:.95 @ min thr | boxes/img | s/img (Mac MPS, WP2 run) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"] + \
        [f"| {r['setting']} | {r['box_thr']:g} | {r['precision']:.3f} | {r['recall']:.3f} | **{r['f1']:.3f}** | {r['ap50']:.3f} | "
         f"{r['map']:.3f} | {r['ap50_at_min_thr']:.3f} | {r['map_at_min_thr']:.3f} | {r['boxes_per_img']} | {r['sec_per_img']} |" for r in abl] + ["",
         "Speed is the per-image time recorded during the WP2 run (same machine for both rows); WP6 re-measures it properly.", "",
         "## Recall ceiling of the B2 filter (test GT)", "",
         f"Of {ceil['n_gt']} GT boxes, {ceil['too_big']} are larger than max_area_frac {ma}, {ceil['too_small']} are smaller "
         f"than {DEFAULT['min_area_frac'] * 100:.2f}% of the image and {ceil['aspect']} have aspect > {DEFAULT['max_aspect']:g} "
         "(e.g. egg cartons seen edge-on). The filter can never output these, so they cap recall.", "",
         "![PR curve](pr_curve.png)", "",
         "## Per image (test, locked setting) — sorted by F1", "",
         "| image | GT | pred | TP | P | R | F1 |", "|---|---|---|---|---|---|---|"] + \
        [f"| {x['stem']} | {x['gt']} | {x['pred']} | {x['tp']} | {x['precision']:.2f} | {x['recall']:.2f} | {x['f1']:.2f} |" for x in ranked] + ["",
         "Cases: `viz/worst_*.jpg`, `viz/best_*.jpg` (green TP, red FP, yellow FN)."]
    (out / "E1_report.md").write_text("\n".join(L) + "\n")
    t = {r["setting"]: r for r in abl}
    print(f"[B5] test tiled @ {thr}: P {t['tiled']['precision']:.3f} R {t['tiled']['recall']:.3f} F1 {t['tiled']['f1']:.3f} "
          f"mAP@0.5 {t['tiled']['ap50_at_min_thr']:.3f} (min thr) | full-only F1 {t['full']['f1']:.3f}")
    print(f"[E1] report -> {out / 'E1_report.md'}")


if __name__ == "__main__":
    main()

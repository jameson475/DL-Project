"""WP7 / D2: turn the hand-made SKU folders into data/sku_labels.csv and check them.

python -m src.build_sku_index [--json ~/Downloads/sku_selection.json] [--miss-sim 0.8]

Input: --json = the file exported by data/sku_candidates/sku_tool.html (src/sku_tool.py); its SKUs are written as
data/sku/<sku>/ folders (crop images copied in, existing files kept) and then read like hand-made folders.
Hand-made folders: data/sku/<sku>/*.jpg (copied from data/sku_candidates/ or data/crops/). A file name only has to contain
the crop_id (img_00123__gt__4 / img_00123__pseudo__7); prefixes such as "nb03_0.81__" are fine.
Folder name = SKU name; "<brand>__<product>" (two underscores) also fills the brand column.

Checks (TRAINING_PLAN §4 D2):
- every file maps to a crop in data/crops/index.csv; no crop is in two SKUs (errors, exit code 1);
- usable SKU: >= 1 GT crop in a test GT image B (target) and >= 1 crop from another photo A != B (query);
- rule 3, "label every instance of the SKU in a target image": lists unlabeled GT crops in the SKU's target
  images whose DINOv2-S similarity to the SKU is >= --miss-sim (at most 8 per image), to look at: they may be
  the same product, or only a similar package.
Writes data/sku_labels.csv (crop_id,sku,brand) and results/sku_stats.md.
"""
import argparse, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.io import read_csv, write_csv

CROP_RE = re.compile(r"(img_\d+__(?:gt|pseudo)__\d+)", re.I)


def read_folders(sku_dir):
    """-> ({sku: [crop_id]}, [unparsable file paths])"""
    skus, bad = {}, []
    for d in sorted(p for p in Path(sku_dir).iterdir() if p.is_dir() and not p.name.startswith(".")):
        ids = []
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            m = CROP_RE.search(f.name)
            (ids.append(m.group(1).lower()) if m else bad.append(str(f)))
        if ids:
            skus[d.name] = sorted(set(ids))
    return skus, bad


SKU_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")


def materialize_json(js_path, sku_dir, index, data_root):
    """Write the SKUs of a sku_tool export as folders. -> list of errors."""
    import json, shutil
    errs = []
    skus = json.loads(Path(js_path).read_text()).get("skus", {})
    for sku, ids in skus.items():
        if not SKU_NAME_RE.match(sku):
            errs.append(f"bad SKU name in {js_path}: {sku!r}")
            continue
        d = Path(sku_dir) / sku
        d.mkdir(parents=True, exist_ok=True)
        for c in ids:
            for other in Path(sku_dir).glob(f"*/{c.lower()}.jpg"):   # moved to this SKU in the tool
                if other.parent.name != sku:
                    other.unlink()
            c = c.lower()
            if c not in index:
                errs.append(f"{sku}: {c} is not in data/crops/index.csv")
                continue
            dst = d / f"{c}.jpg"
            if not dst.exists():
                shutil.copy2(Path(data_root) / index[c]["file"], dst)
    return errs


def check(skus, index):
    """-> (labels rows, per-SKU stats, errors)"""
    errs, owner, labels, stats = [], {}, [], []
    for sku, ids in skus.items():
        brand = sku.split("__", 1)[0] if "__" in sku else ""
        for c in ids:
            if c not in index:
                errs.append(f"{sku}: {c} is not in data/crops/index.csv")
                continue
            if c in owner:
                errs.append(f"{c} is in two SKUs: {owner[c]} and {sku}")
                continue
            owner[c] = sku
            labels.append({"crop_id": c, "sku": sku, "brand": brand})
        ok_ids = [c for c in ids if c in index]
        photos = {index[c]["stem"] for c in ok_ids}
        targets = sorted({index[c]["stem"] for c in ok_ids if index[c]["source"] == "gt"})
        n_queries = sum(1 for c in ok_ids for b in targets if index[c]["stem"] != b)
        stats.append({"sku": sku, "brand": brand, "crops": len(ok_ids),
                      "gt_crops": sum(index[c]["source"] == "gt" for c in ok_ids), "photos": len(photos),
                      "targets": targets, "pairs": n_queries, "usable": bool(targets) and n_queries > 0})
    return labels, stats, errs


def missed(stats, labels, index, rows, feats_dir, thr, per_image=8):
    """Unlabeled GT crops in each SKU's target images that look like the SKU."""
    fn, idn = Path(feats_dir) / "dinov2_s.npy", Path(feats_dir) / "ids.txt"
    if not (fn.exists() and idn.exists()):
        return None
    F, ids = np.load(fn), idn.read_text().split()
    pos = {c: i for i, c in enumerate(ids)}
    lab = {x["crop_id"]: x["sku"] for x in labels}
    gt_by_img = defaultdict(list)
    for r in rows:
        if r["source"] == "gt":
            gt_by_img[r["stem"]].append(r["crop_id"])
    out = []
    for s in stats:
        mine = [pos[c] for c, k in lab.items() if k == s["sku"] and c in pos]
        if not mine or not s["targets"]:
            continue
        c = F[mine].mean(0)
        c /= np.linalg.norm(c) + 1e-9
        for b in s["targets"]:
            hits = [(cid, float(F[pos[cid]] @ c)) for cid in gt_by_img[b] if cid not in lab and cid in pos]
            hits = sorted([h for h in hits if h[1] >= thr], key=lambda h: -h[1])[:per_image]
            out += [(s["sku"], b, cid, sim) for cid, sim in hits]
    return sorted(out, key=lambda x: (x[0], -x[3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--json", help="sku_selection.json exported by sku_tool.html")
    ap.add_argument("--miss-sim", type=float, default=0.8)
    ap.add_argument("--report", default="results/sku_stats.md")
    a = ap.parse_args()
    root = Path(a.data_root)
    rows = read_csv(root / "crops" / "index.csv")
    index = {r["crop_id"]: r for r in rows}
    json_errs = materialize_json(a.json, root / "sku", index, root) if a.json else []
    if not (root / "sku").is_dir():
        raise SystemExit(f"no {root / 'sku'}/ folder yet (see docs/SKU_LABELING_GUIDE.md)")
    skus, bad = read_folders(root / "sku")
    labels, stats, errs = check(skus, index)
    errs += json_errs + [f"no crop_id in file name: {f}" for f in bad]
    write_csv(root / "sku_labels.csv", labels, ["crop_id", "sku", "brand"])
    miss = missed(stats, labels, index, rows, root / "sku_candidates" / "_feats", a.miss_sim)

    use = [s for s in stats if s["usable"]]
    L = ["# SKU labels", "",
         f"{len(stats)} SKU folders, {len(labels)} labeled crops; **{len(use)} usable SKUs** "
         f"(>= 1 target in a test GT image + >= 1 query from another photo), "
         f"{sum(s['pairs'] for s in use)} (query, target) pairs for E5.", ""]
    L += [f"- ERROR {e}" for e in errs] + ([""] if errs else [])
    L += ["| SKU | brand | crops | GT crops | photos | target images | query-target pairs | usable |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| {s['sku']} | {s['brand']} | {s['crops']} | {s['gt_crops']} | {s['photos']} | {len(s['targets'])} | "
          f"{s['pairs']} | {'yes' if s['usable'] else '**no**'} |" for s in stats]
    L += ["", "## Not usable", ""]
    L += [f"- {s['sku']}: " + ("no crop from a test GT image (needs a target)" if not s["targets"]
                                 else "all crops come from the target image(s) (needs a query from another photo)")
          for s in stats if not s["usable"]] or ["- none"]
    L += ["", f"## Possibly missed instances (unlabeled GT crops in a target image, similarity >= {a.miss_sim})", "",
          "Every instance of a SKU in its target image must be labeled, or it counts as a wrong answer. "
          "Open these crops (data/crops/gt/<crop_id>.jpg) and copy the ones that are the same product into the SKU folder.", ""]
    if miss is None:
        L.append("- (no feature cache: run src.propose_sku_clusters first)")
    else:
        L += [f"- {sku}: {b} -> `{cid}` ({s:.2f})" for sku, b, cid, s in miss] or ["- none"]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n")

    print(f"[sku] {len(stats)} SKU folders, {len(labels)} crops, {len(use)} usable SKUs, "
          f"{sum(s['pairs'] for s in use)} query-target pairs -> {root / 'sku_labels.csv'}, {a.report}")
    for s in stats:
        if not s["usable"]:
            print(f"  not usable: {s['sku']}")
    if miss:
        print(f"  {len(miss)} possibly missed instances listed in {a.report}")
    for e in errs:
        print(f"  ERROR {e}")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()

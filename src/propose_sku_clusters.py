"""WP7 / D2: propose SKU candidates so the SKU folders can be made by hand quickly.

python -m src.propose_sku_clusters [--group-dist 0.15] [--k 40] [--min-sim 0.5] [--any-store]

Every SKU of E5 needs a target (a crop in a test GT image) and a query (a crop of the same product in another
photo). So candidates are anchored on the GT crops:
1. DINOv2-S features (CLS token, crop padded to a square, 224 px, L2-normalised) for every crop in
   data/crops/index.csv; cached in data/sku_candidates/_feats/ (also used by build_sku_index.py).
2. GT crops are grouped with average-linkage clustering on cosine distance (cut at --group-dist): a group is
   usually one product repeated on a shelf, sometimes across several GT images.
3. For each group, the --k crops from OTHER photos of the SAME store (--any-store to drop that) closest to the
   group's mean feature (cosine >= --min-sim). Candidates are ranked by their best match.
   Note: DINOv2 CLS similarity of 0.8+ also happens between different products with a similar package style
   (e.g. snack bags), so the neighbours are suggestions to check, not matches.
4. data/sku_candidates/c<rank>/ holds the group's GT crops (gt__<crop_id>.jpg) and the neighbours
   (nb<rank>_<sim>__<crop_id>.jpg); index.html shows them all; gt_by_image.html shows every GT crop per test image.
The folder is rebuilt on every run. Candidates are only suggestions: the SKU folders in data/sku/ are the labels
(see docs/SKU_LABELING_GUIDE.md). File names may keep any prefix: build_sku_index.py finds the crop_id inside them.
"""
import argparse, html, shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.common.io import read_csv

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def pad_square(im, fill=(124, 116, 104)):
    w, h = im.size
    s = max(w, h)
    out = Image.new("RGB", (s, s), fill)
    out.paste(im, ((s - w) // 2, (s - h) // 2))
    return out


def embed(files, model_name="facebook/dinov2-small", size=224, batch=64):
    import torch
    from transformers import AutoModel
    from src.common.device import get_device
    dev, _, _ = get_device()
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    feats = []
    for i in tqdm(range(0, len(files), batch), desc="dinov2_s"):
        x = []
        for f in files[i:i + batch]:
            with Image.open(f) as im:
                a = np.asarray(pad_square(im.convert("RGB")).resize((size, size), Image.BICUBIC), np.float32) / 255
            x.append((a - MEAN) / STD)
        x = torch.from_numpy(np.stack(x).transpose(0, 3, 1, 2)).to(dev)
        with torch.no_grad():
            f = model(pixel_values=x).last_hidden_state[:, 0]
        feats.append(torch.nn.functional.normalize(f, dim=1).float().cpu().numpy())
    return np.concatenate(feats) if feats else np.zeros((0, 384), np.float32)


def load_or_embed(rows, root, cache):
    ids = [r["crop_id"] for r in rows]
    fn, idn = cache / "dinov2_s.npy", cache / "ids.txt"
    if fn.exists() and idn.exists() and idn.read_text().split() == ids:
        print(f"[sku] features from cache {fn}")
        return np.load(fn)
    F = embed([root / r["file"] for r in rows])
    cache.mkdir(parents=True, exist_ok=True)
    np.save(fn, F)
    idn.write_text("\n".join(ids) + "\n")
    return F


def cluster(F, dist):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    if len(F) < 2:
        return np.ones(len(F), int)
    return fcluster(linkage(pdist(F, "cosine"), "average"), t=dist, criterion="distance")


def candidates(rows, F, group_dist=0.15, k=40, min_sim=0.5, strong=0.65, store=None):
    """-> list of dicts {gt: [row idx], nb: [(row idx, sim)], n_photos_strong} sorted best first."""
    stems = np.array([r["stem"] for r in rows])
    gt_idx = np.array([i for i, r in enumerate(rows) if r["source"] == "gt"])
    if len(gt_idx) == 0:
        return []
    lab = cluster(F[gt_idx], group_dist)
    out = []
    for l in np.unique(lab):
        g = gt_idx[lab == l]
        c = F[g].mean(0)
        c /= np.linalg.norm(c) + 1e-9
        sim = F @ c
        sim[np.isin(stems, stems[g])] = -1          # neighbours must come from other photos
        if store is not None:                        # ... of the same store
            stores = {store[s] for s in stems[g]}
            sim[~np.isin(np.array([store[s] for s in stems]), list(stores))] = -1
        order = np.argsort(-sim)[:k]
        nb = [(int(i), float(sim[i])) for i in order if sim[i] >= min_sim]
        if not nb:
            continue
        n_strong = len({stems[i] for i, s in nb if s >= strong})
        out.append({"gt": g.tolist(), "nb": nb, "n_photos_strong": n_strong, "best": nb[0][1]})
    out.sort(key=lambda x: -x["best"])
    return out


PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>{t}</title><style>
body{{font:14px system-ui,sans-serif;margin:16px;color:#191919}} h2{{font-size:15px;margin:22px 0 2px}}
p{{margin:0 0 6px;color:#666}} .row{{display:flex;flex-wrap:wrap;gap:6px}}
figure{{margin:0;width:120px;border:3px solid transparent}} figure.gt{{border-color:#f47230}}
img{{width:120px;height:120px;object-fit:contain;background:#eee}} figcaption{{font-size:10px;color:#666;word-break:break-all}}
</style></head><body><h1>{t}</h1><p>{note}</p>{body}</body></html>"""


def fig(src, cap, gt=False):
    return (f'<figure class="{"gt" if gt else ""}"><img loading="lazy" src="{html.escape(src)}">'
            f'<figcaption>{html.escape(cap)}</figcaption></figure>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--group-dist", type=float, default=0.15, help="cosine distance cut for grouping GT crops")
    ap.add_argument("--k", type=int, default=40, help="neighbours per candidate")
    ap.add_argument("--min-sim", type=float, default=0.5, help="cosine similarity floor for neighbours")
    ap.add_argument("--max-candidates", type=int, default=150)
    ap.add_argument("--any-store", action="store_true", help="also look for neighbours in other stores")
    a = ap.parse_args()
    root = Path(a.data_root)
    rows = read_csv(root / "crops" / "index.csv")
    out = root / "sku_candidates"
    F = load_or_embed(rows, root, out / "_feats")
    store = None if a.any_store else {r["stem"]: r["store"] for r in read_csv(root / "meta.csv")}
    cands = candidates(rows, F, a.group_dist, a.k, a.min_sim, store=store)[: a.max_candidates]

    for d in out.glob("c[0-9]*"):
        if d.is_dir():
            shutil.rmtree(d)
    secs = []
    for rank, c in enumerate(cands, 1):
        d = out / f"c{rank:03d}"
        d.mkdir(parents=True)
        figs = []
        for i in c["gt"]:
            r = rows[i]
            shutil.copy2(root / r["file"], d / f"gt__{r['crop_id']}.jpg")
            figs.append(fig(f"{d.name}/gt__{r['crop_id']}.jpg", r["crop_id"], gt=True))
        for j, (i, s) in enumerate(c["nb"], 1):
            r = rows[i]
            name = f"nb{j:02d}_{s:.2f}__{r['crop_id']}.jpg"
            shutil.copy2(root / r["file"], d / name)
            figs.append(fig(f"{d.name}/{name}", f"{s:.2f} {r['crop_id']}"))
        gt_ph = len({rows[i]["stem"] for i in c["gt"]})
        secs.append(f'<section><h2>{d.name}</h2><p>{len(c["gt"])} GT crops in {gt_ph} test image(s); '
                    f'{len(c["nb"])} neighbours from other photos ({c["n_photos_strong"]} photos with similarity '
                    f'&ge; 0.65)</p><div class="row">{"".join(figs)}</div></section>')
    (out / "index.html").write_text(PAGE.format(
        t="SKU candidates", body="".join(secs),
        note=f"{len(cands)} candidates. Orange = GT crops (targets) from a test GT image; the rest are the closest "
             "crops from other photos of the same store, most similar first (number = cosine similarity). "
             "Similar package style also scores high: check every neighbour."))

    by_img = defaultdict(list)
    for r in rows:
        if r["source"] == "gt":
            by_img[r["stem"]].append(r)
    body = ""
    for s, v in sorted(by_img.items()):
        v = sorted(v, key=lambda r: int(r["crop_id"].rsplit("__", 1)[1]))
        body += (f'<section><h2>{s}</h2><p>{len(v)} GT crops</p><div class="row">'
                 + "".join(fig(f"../{r['file']}", r["crop_id"], gt=True) for r in v) + "</div></section>")
    (out / "gt_by_image.html").write_text(PAGE.format(
        t="GT crops by test image", body=body,
        note="Every GT box of every test GT image. Use it to add instances of a SKU that the candidate missed."))
    from src.sku_tool import write_tool
    tool = write_tool(out, rows, cands)
    print(f"[sku] {len(rows)} crops ({sum(r['source'] == 'gt' for r in rows)} GT); {len(cands)} candidates "
          f"-> {out}/index.html, click tool -> {tool}")


if __name__ == "__main__":
    main()

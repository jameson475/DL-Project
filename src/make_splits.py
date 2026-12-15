"""A3: group images into store/session and split train/val/test (70/10/20, seed 42).

python -m src.make_splits [--mode block|session] [--seg-gap-s 20] [--store-gap-min 20] [--store-gap-m 100]

--mode block   (default, recommended) every store with >= --min-block-imgs kept images is cut into three
               CONTIGUOUS time blocks (train -> val -> test). Cuts are placed on session boundaries, at the
               largest time gap within +-8% of the 70% / 80% points. Smaller stores and images without a
               timestamp go to train. Only 2 split boundaries per store -> adjacent shots of the same shelf
               rarely end up in different splits, and val/test cover every large store.
--mode session shuffle sessions and assign greedily to hit 70/10/20 (TRAINING_PLAN §4 A3). With continuous
               shooting this needs a ~20 s gap and produces many train/test boundaries inside one aisle.

Reads data/meta_raw.csv, data/exclude.txt, data/ood.txt (both optional; one stem per line, '#' comments),
      data/store_names.csv (optional: store,name).
Writes data/meta.csv (§11 fields): split in {train,val,test,ood,excluded}; keep=1 only for train/val/test.
       results/sessions.md
"""
import argparse, random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from src.common.io import META_FIELDS, read_csv, write_csv
from src.sessions import assign_sessions

RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}


def read_list(p):
    if not Path(p).exists():
        return set()
    return {l.split("#")[0].strip().lower() for l in Path(p).read_text().splitlines() if l.split("#")[0].strip()}


def split_sessions(sizes, seed=42):
    """Greedy: shuffle sessions, then assign each to the split furthest below its target image count."""
    total = sum(sizes.values())
    target = {k: v * total for k, v in RATIOS.items()}
    have = {k: 0 for k in RATIOS}
    order = list(sizes)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda s: -sizes[s])
    out = {}
    for s in order:
        k = max(RATIOS, key=lambda k: (target[k] - have[k]) / target[k])
        out[s] = k
        have[k] += sizes[s]
    return out


def block_split(rows, win=0.08):
    """rows: kept, timed images of ONE store. Returns {stem: split} with contiguous train|val|test blocks."""
    rs = sorted(rows, key=lambda r: (r["datetime"], r["stem"]))
    n = len(rs)
    t = [datetime.fromisoformat(r["datetime"]) for r in rs]
    # candidate cut i = first image of a new block; only on session boundaries
    cand = [i for i in range(1, n) if rs[i]["session"] != rs[i - 1]["session"]]
    gap = {i: (t[i] - t[i - 1]).total_seconds() for i in cand}
    cuts, lo_i = [], 1
    for q in (RATIOS["train"], RATIOS["train"] + RATIOS["val"]):
        target = q * n
        c = [i for i in cand if i > lo_i and abs(i - target) <= win * n] or \
            sorted((i for i in cand if i > lo_i), key=lambda i: abs(i - target))[:1]
        if not c:
            break
        best = max(c, key=lambda i: (gap[i], -abs(i - target)))
        cuts.append(best)
        lo_i = best
    labels = {}
    for i, r in enumerate(rs):
        labels[r["stem"]] = "train" if not cuts or i < cuts[0] else ("val" if len(cuts) < 2 or i < cuts[1] else "test")
    return labels, [gap[c] for c in cuts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--mode", choices=["block", "session"], default="block")
    ap.add_argument("--seg-gap-s", type=float, default=20)
    ap.add_argument("--store-gap-min", type=float, default=20)
    ap.add_argument("--store-gap-m", type=float, default=100)
    ap.add_argument("--min-block-imgs", type=int, default=40, help="stores smaller than this go to train (block mode)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root = Path(a.data_root)
    rows = assign_sessions(read_csv(root / "meta_raw.csv"), a.store_gap_min, a.store_gap_m, a.seg_gap_s)
    excl, ood = read_list(root / "exclude.txt"), read_list(root / "ood.txt")
    names = {r["store"]: r["name"] for r in read_csv(root / "store_names.csv")} if (root / "store_names.csv").exists() else {}
    unknown = (excl | ood) - {r["stem"] for r in rows}
    if unknown:
        print(f"[A3] WARNING exclude/ood lists contain unknown stems: {sorted(unknown)[:10]}")
    for r in rows:
        r["split"] = "excluded" if r["stem"] in excl else ("ood" if r["stem"] in ood else None)
        r["keep"] = 0 if r["split"] else 1
    kept = [r for r in rows if r["keep"]]

    info = ""
    if a.mode == "session":
        sizes = Counter(r["session"] for r in kept)
        assign = split_sessions(dict(sizes), a.seed)
        for r in kept:
            r["split"] = assign[r["session"]]
    else:
        by_store = defaultdict(list)
        for r in kept:
            by_store[r["store"]].append(r)
        parts = []
        for s, rs in by_store.items():
            timed = [r for r in rs if r["datetime"]]
            if s == "notime" or len(timed) < a.min_block_imgs:
                for r in rs:
                    r["split"] = "train"
                continue
            lab, gaps = block_split(timed)
            for r in rs:
                r["split"] = lab.get(r["stem"], "train")
            parts.append(f"{s}: cuts at gaps {gaps} s")
        info = "; ".join(parts)
    for r in rows:
        r["store"] = names.get(r["store"], r["store"])
    write_csv(root / "meta.csv", rows, META_FIELDS)

    # ---- report ----
    by = defaultdict(list)
    for r in rows:
        by[r["session"]].append(r)
    lines = ["# Sessions", "",
             f"mode: **{a.mode}**; new store if gap > {a.store_gap_min} min or GPS jump > {a.store_gap_m} m; "
             f"new session if gap > {a.seg_gap_s} s" + (f"; {info}" if info else ""), "",
             "| session | store | split | time range | images (kept/total) | first image |", "|---|---|---|---|---|---|"]
    for s, rs in by.items():
        k = sum(r["keep"] for r in rs)
        sp = "/".join(sorted({r["split"] for r in rs}))
        tr = f"{rs[0]['datetime'][5:16]} – {rs[-1]['datetime'][11:16]}" if rs[0]["datetime"] else "—"
        lines.append(f"| {s} | {rs[0]['store']} | {sp} | {tr} | {k}/{len(rs)} | `images_1600/{rs[0]['stem']}.jpg` |")
    cnt = Counter(r["split"] for r in rows)
    nk = sum(cnt[k] for k in RATIOS)
    per_store = Counter((r["store"], r["split"]) for r in kept)
    # boundaries between consecutive kept images of the same store that change split
    tl = sorted((r for r in kept if r["datetime"]), key=lambda r: r["datetime"])
    nb = sum(1 for x, y in zip(tl, tl[1:]) if x["store"] == y["store"] and x["split"] != y["split"])
    summ = ", ".join(f"{k}: {cnt[k]} ({cnt[k] / max(nk, 1):.0%})" for k in RATIOS)
    lines += ["", f"**{summ}**; ood: {cnt['ood']}; excluded: {cnt['excluded']}; "
              f"split boundaries inside stores: {nb}", "", "| store | train | val | test |", "|---|---|---|---|"]
    for s in sorted({r["store"] for r in kept}):
        lines.append(f"| {s} | " + " | ".join(str(per_store[(s, k)]) for k in RATIOS) + " |")
    Path("results").mkdir(exist_ok=True)
    Path("results/sessions.md").write_text("\n".join(lines) + "\n")
    if a.mode == "session":
        leak = [s for s, rs in by.items() if len({r["split"] for r in rs if r["keep"]}) > 1]
        assert not leak, f"sessions across splits: {leak}"
    print(f"[A3] mode={a.mode}: {summ}; ood {cnt['ood']}; excluded {cnt['excluded']}; boundaries inside stores: {nb}")
    if info:
        print(f"[A3] {info}")


if __name__ == "__main__":
    main()

"""A2: quality audit + contact sheets grouped by session for a human to pick exclusions.

python -m src.audit [--data-root data]
Outputs: results/audit.csv, results/audit_contact_sheet*.jpg (one row per session, problem images outlined in red),
         data/exclude_suggested.txt (auto candidates: exact duplicates, blur bottom 5%, exposure extremes).
HUMAN: copy the stems you really want to drop into data/exclude.txt (one per line, '#' comments ok).
Content problems (scenery, signs, non-supermarket stores, live seafood, loose meat) must be picked by eye.
"""
import argparse, hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.common.io import read_csv, write_csv
from src.sessions import assign_sessions

TW, TH, PER_ROW, ROWS_PER_PAGE = 240, 180, 12, 30


def quality(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (1024, int(1024 * g.shape[0] / g.shape[1])))
    return float(cv2.Laplacian(g, cv2.CV_64F).var()), float(g.mean()), float((g > 250).mean()), float((g < 10).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--blur-pct", type=float, default=5)
    a = ap.parse_args()
    root = Path(a.data_root)
    rows = read_csv(root / "meta_raw.csv")
    for r in tqdm(rows, desc="A2 quality"):
        r["sharpness"], r["mean_lum"], r["over_frac"], r["under_frac"] = quality(root / "images_1600" / f"{r['stem']}.jpg")
        r["md5"] = hashlib.md5((root / "images" / f"{r['stem']}.jpg").read_bytes()).hexdigest()
    rows = assign_sessions(rows)

    sharp = np.array([r["sharpness"] for r in rows]); lum = np.array([r["mean_lum"] for r in rows])
    blur_thr = np.percentile(sharp, a.blur_pct)
    lo, hi = np.percentile(lum, 1), np.percentile(lum, 99)
    seen = {}
    for r in rows:
        flags = []
        if r["md5"] in seen:
            flags.append(f"dup_of:{seen[r['md5']]}")
        else:
            seen[r["md5"]] = r["stem"]
        if r["sharpness"] <= blur_thr: flags.append("blur")
        if r["mean_lum"] <= lo or r["under_frac"] > 0.4: flags.append("dark")
        if r["mean_lum"] >= hi or r["over_frac"] > 0.2: flags.append("bright")
        r["flags"] = ";".join(flags)
    fields = ["stem", "file", "datetime", "store", "session", "dt_prev_s", "dist_prev_m",
              "sharpness", "mean_lum", "over_frac", "under_frac", "md5", "flags"]
    Path("results").mkdir(exist_ok=True)
    write_csv("results/audit.csv", rows, fields)
    cands = [r for r in rows if r["flags"]]
    (root / "exclude_suggested.txt").write_text(
        "# auto candidates — review the contact sheets, then put final choices in data/exclude.txt\n"
        + "".join(f"{r['stem']}  # {r['flags']}\n" for r in cands))

    # contact sheets: one (wrapped) row block per session
    lines, cur = [], None
    for r in rows:
        if r["session"] != cur:
            cur = r["session"]; lines.append([])
        if len(lines[-1]) == PER_ROW:
            lines.append([])
        lines[-1].append(r)
    pages = [lines[i:i + ROWS_PER_PAGE] for i in range(0, len(lines), ROWS_PER_PAGE)]
    for pi, page in enumerate(pages):
        sheet = Image.new("RGB", (PER_ROW * TW, len(page) * (TH + 22)), "white")
        d = ImageDraw.Draw(sheet)
        for li, line in enumerate(page):
            y = li * (TH + 22)
            for ci, r in enumerate(line):
                im = Image.open(root / "images_1600" / f"{r['stem']}.jpg"); im.thumbnail((TW - 4, TH))
                x = ci * TW
                sheet.paste(im, (x + 2, y + 20))
                if r["flags"]:
                    d.rectangle([x + 1, y + 19, x + 2 + im.width, y + 21 + im.height], outline="red", width=3)
                d.text((x + 3, y + 3), f"{r['stem']} {r['store']}/{r['session']} {r['flags'][:12]}", fill="black")
        name = "results/audit_contact_sheet.jpg" if len(pages) == 1 else f"results/audit_contact_sheet_{pi + 1:02d}.jpg"
        sheet.save(name, quality=80)
    print(f"[A2] {len(rows)} images, {len(cands)} auto candidates -> {root/'exclude_suggested.txt'}; "
          f"{len(pages)} contact sheet page(s) in results/")


if __name__ == "__main__":
    main()

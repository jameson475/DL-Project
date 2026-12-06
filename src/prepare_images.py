"""A1: read standardized JPGs from data/raw, fix orientation, make 1600px copies, extract EXIF.

python -m src.prepare_images [--data-root data] [--force]
Outputs: data/images/<stem>.jpg, data/images_1600/<stem>.jpg, data/meta_raw.csv, results/a1_check.jpg
"""
import argparse, random, shutil
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

from src.common.io import META_RAW_FIELDS, write_csv

try:  # HEIC also accepted, just in case
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

EXTS = {".jpg", ".jpeg", ".png", ".heic"}


def _deg(dms, ref):
    d, m, s = (float(x) for x in dms)
    v = d + m / 60 + s / 3600
    return -v if ref in ("S", "W") else v


def read_exif(img):
    exif = img.getexif()
    sub, gps = exif.get_ifd(0x8769), exif.get_ifd(0x8825)
    t = sub.get(0x9003) or exif.get(0x0132)
    try:
        t = datetime.strptime(t, "%Y:%m:%d %H:%M:%S").isoformat() if t else ""
    except ValueError:
        t = ""
    lat = lon = ""
    if gps and 2 in gps and 4 in gps:
        lat = round(_deg(gps[2], gps.get(1, "N")), 7)
        lon = round(_deg(gps[4], gps.get(3, "E")), 7)
    return t, lat, lon, (exif.get(0x0110) or ""), exif.get(0x0112, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--long-side", type=int, default=1600)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    root = Path(a.data_root)
    raw, out, out_s = root / "raw", root / "images", root / f"images_{a.long_side}"
    out.mkdir(parents=True, exist_ok=True); out_s.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in raw.rglob("*") if p.suffix.lower() in EXTS and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"no images under {raw}")
    rows, missing = [], {"datetime": 0, "gps": 0}
    seen = {}
    for p in tqdm(files, desc="A1"):
        stem = p.stem.lower()
        if stem in seen:
            raise SystemExit(f"duplicate stem {stem}: {seen[stem]} and {p}")
        seen[stem] = p
        dst, dst_s = out / f"{stem}.jpg", out_s / f"{stem}.jpg"
        img = Image.open(p)
        t, lat, lon, cam, orient = read_exif(img)
        if not (dst.exists() and dst_s.exists()) or a.force:
            if orient == 1 and p.suffix.lower() in (".jpg", ".jpeg"):
                shutil.copy2(p, dst)                       # no re-encode
                full = img.convert("RGB")
            else:
                full = ImageOps.exif_transpose(img).convert("RGB")
                ex = img.getexif()
                ex[0x0112] = 1                             # pixels are upright now: reset Orientation, or
                full.save(dst, quality=95, exif=ex.tobytes())   # EXIF-aware viewers (CVAT) rotate twice
            s = a.long_side / max(full.size)
            small = full.resize((round(full.width * s), round(full.height * s)), Image.LANCZOS) if s < 1 else full
            small.save(dst_s, quality=92)
            W, H = full.size
        else:
            with Image.open(dst) as d:
                W, H = d.size
        missing["datetime"] += not t
        missing["gps"] += lat == ""
        rows.append({"stem": stem, "file": p.name, "width": W, "height": H, "datetime": t,
                     "lat": lat, "lon": lon, "camera": cam})

    write_csv(root / "meta_raw.csv", rows, META_RAW_FIELDS)
    print(f"[A1] {len(rows)} images -> {out}, {out_s}; missing datetime={missing['datetime']} gps={missing['gps']}")

    # visual orientation check: 5 random images
    random.seed(42)
    pick = random.sample(rows, min(5, len(rows)))
    thumbs = []
    for r in pick:
        im = Image.open(out_s / f"{r['stem']}.jpg"); im.thumbnail((400, 400)); thumbs.append(im)
    sheet = Image.new("RGB", (sum(t.width for t in thumbs) + 10 * len(thumbs), 400), "white")
    x = 0
    for t in thumbs:
        sheet.paste(t, (x, 0)); x += t.width + 10
    Path("results").mkdir(exist_ok=True)
    sheet.save("results/a1_check.jpg", quality=85)
    print("[A1] orientation check -> results/a1_check.jpg")


if __name__ == "__main__":
    main()

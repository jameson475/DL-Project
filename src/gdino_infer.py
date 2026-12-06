"""B1: Grounding DINO zero-shot pseudo-labels (tiled + full image), raw low-threshold output.

python -m src.gdino_infer --limit 5            # trial run + previews in results/b1_preview/
python -m src.gdino_infer --resume             # full run, skips images already done
Options: --tile 3x3 (4:3 images; pilot: 3x2 on 16:9 >> full, 4x3 only +7% for 2x time), --no-full,
         --batch N (tiles per forward on GPU), --name gdino_raw

Output data/preds/<name>/<stem>.json (§11 format, original-image pixels, xyxy) with extra fields:
  source[i] in {"tile","full"}, phrases[i], time_full_s, time_tiles_s, config.
No NMS / merging is applied here: the no-tiling ablation is just filter_boxes(..., use_sources=["full"]).
"""
import argparse, inspect, json, logging, time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from src.common.device import get_device
from src.common.io import read_csv, write_pred
from src.common.postprocess import filter_boxes

MODEL = "IDEA-Research/grounding-dino-tiny"
PROMPT = "product . package . bottle . box . bag . jar . can ."
Image.MAX_IMAGE_PIXELS = None


def tiles(W, H, nx, ny, overlap):
    tw, th = W / (nx - (nx - 1) * overlap), H / (ny - (ny - 1) * overlap)
    out = []
    for j in range(ny):
        for i in range(nx):
            x0, y0 = int(i * tw * (1 - overlap)), int(j * th * (1 - overlap))
            out.append((x0, y0, int(min(W, x0 + tw)), int(min(H, y0 + th))))
    return out


class GDino:
    def __init__(self, device, fp16=True):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).to(device).eval()
        self.half = fp16 and device == "cuda"
        if self.half:
            self.model.half()
        params = inspect.signature(self.proc.post_process_grounded_object_detection).parameters
        self.thr_kw = "threshold" if "threshold" in params else "box_threshold"   # transformers version differences
        logging.info(f"transformers post-process threshold kw = {self.thr_kw}; fp16={self.half}")

    @torch.no_grad()
    def __call__(self, images, prompt, thr):
        inp = self.proc(images=images, text=[prompt] * len(images), return_tensors="pt").to(self.device)
        if self.half:
            inp["pixel_values"] = inp["pixel_values"].half()
        out = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(
            out, inp["input_ids"], **{self.thr_kw: thr}, text_threshold=0.2,  # only affects phrase labels
            target_sizes=[im.size[::-1] for im in images])
        return [(r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy(),
                 list(r.get("text_labels", r.get("labels", [""] * len(r["boxes"]))))) for r in res]


def run_batch(det, images, prompt, thr, batch):
    out = []
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        try:
            out += det(chunk, prompt, thr)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            logging.warning(f"OOM with batch {len(chunk)}; retrying one by one")
            for im in chunk:
                out += det([im], prompt, thr)
    return out


def detect_image(det, img, a, nx, ny):
    W, H = img.size
    B, S, P, SRC = [], [], [], []
    t_full = t_tiles = 0.0
    if not a.no_full:
        t0 = time.time()
        (b, s, p), = run_batch(det, [img], a.prompt, a.raw_thr, 1)
        t_full = time.time() - t0
        B.append(b); S.append(s); P += p; SRC += ["full"] * len(b)
    if nx * ny > 1:
        t0 = time.time()
        boxes = tiles(W, H, nx, ny, a.overlap)
        res = run_batch(det, [img.crop(t) for t in boxes], a.prompt, a.raw_thr, a.batch)
        for (x0, y0, x1, y1), (b, s, p) in zip(boxes, res):
            # drop boxes touching an inner tile border: the neighbouring tile sees them whole
            m = np.ones(len(b), bool)
            if x0 > 0: m &= b[:, 0] > 4
            if y0 > 0: m &= b[:, 1] > 4
            if x1 < W: m &= b[:, 2] < (x1 - x0) - 4
            if y1 < H: m &= b[:, 3] < (y1 - y0) - 4
            B.append(b[m] + np.array([x0, y0, x0, y0], np.float32)); S.append(s[m])
            P += [q for q, k in zip(p, m) if k]; SRC += ["tile"] * int(m.sum())
        t_tiles = time.time() - t0
    B = np.concatenate(B) if B else np.zeros((0, 4), np.float32)
    S = np.concatenate(S) if S else np.zeros(0, np.float32)
    return B, S, P, SRC, t_full, t_tiles


def preview(img, boxes, path):
    im = img.copy(); im.thumbnail((1600, 1600)); s = im.width / img.width
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle([v * s for v in b], outline=(0, 255, 0), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--name", default="gdino_raw")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--raw-thr", type=float, default=0.08)
    ap.add_argument("--tile", default="3x3")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--no-full", action="store_true")
    ap.add_argument("--batch", type=int, default=None, help="tiles per forward (default: 4 on cuda, 1 otherwise)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stems", nargs="*", help="only these stems")
    ap.add_argument("--preview-thr", type=float, default=0.2)
    ap.add_argument("--no-fp16", action="store_true")
    a = ap.parse_args()

    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(f"logs/{a.name}.log"), logging.StreamHandler()])
    root = Path(a.data_root)
    out = root / "preds" / a.name
    dev, name, _ = get_device()
    a.batch = a.batch or (4 if dev == "cuda" else 1)
    nx, ny = map(int, a.tile.lower().split("x"))

    stems = [r["stem"] for r in read_csv(root / "meta_raw.csv")]
    if a.stems:
        stems = [s for s in stems if s in set(a.stems)]
    if a.limit:
        stems = stems[:: max(1, len(stems) // a.limit)][: a.limit]   # spread over the whole shoot
    todo = [s for s in stems if not (a.resume and (out / f"{s}.json").exists())]
    cfg = {"model": MODEL, "prompt": a.prompt, "raw_thr": a.raw_thr, "tile": a.tile, "overlap": a.overlap,
           "full": not a.no_full, "device": dev, "device_name": name, "batch": a.batch}
    logging.info(f"{len(todo)}/{len(stems)} images to do -> {out} | {cfg}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    det = GDino(dev, fp16=not a.no_fp16)
    times = []
    for k, stem in enumerate(tqdm(todo, desc="B1 gdino")):
        img = Image.open(root / "images" / f"{stem}.jpg").convert("RGB")
        t0 = time.time()
        B, S, P, SRC, tf, tt = detect_image(det, img, a, nx, ny)
        dt = time.time() - t0
        times.append(dt)
        write_pred(out / f"{stem}.json", stem, img.width, img.height, B, S, dt,
                   source=SRC, phrases=P, time_full_s=round(tf, 3), time_tiles_s=round(tt, 3))
        logging.info(f"{stem}: {len(B)} raw boxes ({SRC.count('tile')} tile / {SRC.count('full')} full), {dt:.1f}s")
        if a.limit or k < 10:
            fb, _, _ = filter_boxes(B, S, img.width, img.height, {"box_thr": a.preview_thr}, sources=SRC)
            preview(img, fb, Path("results/b1_preview") / f"{stem}.jpg")
    if times:
        logging.info(f"done: {len(times)} images, mean {np.mean(times):.1f}s/img, total {sum(times) / 60:.1f} min")


if __name__ == "__main__":
    main()

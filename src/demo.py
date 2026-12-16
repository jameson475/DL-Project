"""End-to-end demo: find a query product on a shelf photo.

python -m src.demo --query query.jpg --shelf shelf.jpg [--weights runs/v8n_pseudo/weights/best.pt] [--out demo.png]

Pipeline (the E8 setting):
  1. YOLOv8n student (trained on Grounding DINO pseudo-labels) detects every product on the shelf photo
     (conf and imgsz from configs/yolo.yaml).
  2. Each box is cropped with a 5% margin (boxes with a short side < 32 px are skipped).
  3. DINOv2-S encodes the query and every crop (CLS token, crop padded to a square, L2-normalized).
  4. Crops are ranked by cosine similarity to the query.
Writes a picture with the query on the left and the shelf on the right: top-1 box in orange, ranks 2-5 in blue,
the other detections in thin grey. Prints the time of each step.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.make_crops import crop_boxes

DETECT_SIDE = 1600   # YOLO was trained on the 1600 px copies


def load(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def font(size):
    for name in ('DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'Arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Finder:
    """Loads both models once; find() can then be called for many (query, shelf) pairs."""

    def __init__(self, weights, cfg_path='configs/yolo.yaml', device='auto'):
        from ultralytics import YOLO
        from src.extract_features import FrozenEncoder
        cfg = yaml.safe_load(Path(cfg_path).read_text()) if Path(cfg_path).exists() else {}
        self.conf, self.imgsz = float(cfg.get('conf', 0.52)), int(cfg.get('imgsz', 1024))
        self.encoder = FrozenEncoder('dinov2_s', device)
        dev = self.encoder.device
        self.yolo_device = (dev.partition(':')[2] or '0') if dev.startswith('cuda') else dev
        self.yolo = YOLO(weights)

    def find(self, query, shelf, top_k=5):
        t = {}
        start = perf_counter()
        small = ImageOps.contain(shelf, (DETECT_SIDE, DETECT_SIDE)) if max(shelf.size) > DETECT_SIDE else shelf
        res = self.yolo.predict(small, conf=self.conf, imgsz=self.imgsz, max_det=500,
                                device=self.yolo_device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() * np.asarray([shelf.width / small.width, shelf.height / small.height] * 2)
        t['detect'] = perf_counter() - start

        start = perf_counter()
        kept = crop_boxes(shelf, boxes, *shelf.size)
        boxes = boxes[[i for i, _ in kept]] if kept else np.zeros((0, 4))
        crops = [c for _, c in kept]
        t['crop'] = perf_counter() - start

        start = perf_counter()
        q = self.encoder.encode([query])[0]
        feats = np.concatenate([self.encoder.encode(crops[i:i + 32]) for i in range(0, len(crops), 32)]) \
            if crops else np.zeros((0, q.size), np.float32)
        t['encode'] = perf_counter() - start

        start = perf_counter()
        sims = feats @ q
        order = np.argsort(-sims, kind='stable')
        t['rank'] = perf_counter() - start
        return {'boxes': boxes, 'sims': sims, 'order': order[:top_k], 'n': len(boxes), 'time': t}


def render(query, shelf, r, out, title=''):
    H, pad, left = 900, 24, 340
    top = pad + 56
    view = ImageOps.contain(shelf, (1600, H - top - pad))
    W = left + view.width + pad
    canvas = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(canvas)
    f_big, f_mid, f_small = font(30), font(22), font(18)
    d.text((pad, pad), title or 'End-to-end: find the query product on the shelf', fill='black', font=f_big)

    d.text((pad, top), 'Query', fill='black', font=f_mid)
    q = ImageOps.contain(query, (left - 2 * pad, 300))
    canvas.paste(q, (pad, top + 34))
    d.rectangle([pad - 2, top + 32, pad + q.width + 1, top + 35 + q.height], outline='#f47230', width=3)

    t = r['time']
    total = sum(t.values())
    lines = [f"YOLOv8n: {r['n']} products",
             f"detect  {t['detect']:.2f} s", f"crop    {t['crop']:.2f} s",
             f"encode  {t['encode']:.2f} s  (DINOv2-S)", f"rank    {t['rank'] * 1000:.1f} ms",
             f"total   {total:.2f} s", '',
             'orange = top-1', 'blue = top 2-5', 'grey = other detections']
    y = top + 34 + q.height + 24
    for line in lines:
        d.text((pad, y), line, fill='#333333', font=f_small)
        y += 26

    x0 = left
    canvas.paste(view, (x0, top))
    s = view.width / shelf.width
    box = lambda b: [x0 + b[0] * s, top + b[1] * s, x0 + b[2] * s, top + b[3] * s]
    ranked = list(r['order'])
    for i, b in enumerate(r['boxes']):
        if i not in ranked:
            d.rectangle(box(b), outline='#b0b0b0', width=1)
    for rank, i in reversed(list(enumerate(ranked, 1))):
        c = '#f47230' if rank == 1 else '#257de0'
        bb = box(r['boxes'][i])
        d.rectangle(bb, outline=c, width=5 if rank == 1 else 3)
        label = f"{rank}  {r['sims'][i]:.2f}"
        tw = d.textlength(label, font=f_small)
        d.rectangle([bb[0], bb[1] - 24, bb[0] + tw + 10, bb[1]], fill=c)
        d.text((bb[0] + 5, bb[1] - 23), label, fill='white', font=f_small)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--query', required=True, help='image of the product to find')
    ap.add_argument('--shelf', required=True, help='shelf photo to search')
    ap.add_argument('--weights', default='runs/v8n_pseudo/weights/best.pt', help='YOLOv8n student weights')
    ap.add_argument('--out', default='results/demo/demo.jpg')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--title', default='')
    ap.add_argument('--no-blur', action='store_true', help='do not blur people in the saved picture')
    a = ap.parse_args()

    print('loading YOLOv8n student and DINOv2-S ...', flush=True)
    finder = Finder(a.weights, device=a.device)
    query, shelf = load(a.query), load(a.shelf)
    finder.find(query, shelf)                      # warm-up, so the printed times are steady-state
    r = finder.find(query, shelf, a.top_k)
    t = r['time']
    print(f"detected {r['n']} products | detect {t['detect']:.2f}s  crop {t['crop']:.2f}s  "
          f"encode {t['encode']:.2f}s  rank {t['rank'] * 1000:.1f}ms  total {sum(t.values()):.2f}s")
    for rank, i in enumerate(r['order'], 1):
        x1, y1, x2, y2 = r['boxes'][i].round().astype(int)
        print(f"  #{rank}  similarity {r['sims'][i]:.3f}  box ({x1}, {y1}, {x2}, {y2})")
    shown = shelf
    if not a.no_blur:   # stock COCO YOLOv8n, class person (privacy); ultralytics downloads it if missing
        from src.blur_people import blur_image, load_model
        shown = blur_image(shelf, load_model('yolov8n.pt'))
        shown = shown[0] if isinstance(shown, tuple) else shown
    print('saved', render(query, shown, r, a.out, a.title))


if __name__ == '__main__':
    main()

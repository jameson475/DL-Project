"""WP11: blur people in figures (TRAINING_PLAN §4 F).

python -m src.blur_people IMG [IMG ...] [--out-dir DIR] [--conf 0.25]   # default: overwrite in place

Detects the COCO `person` class with the stock COCO-pretrained YOLOv8n (`yolov8n.pt`, downloaded by ultralytics on
first use) -- NOT our product detector in runs/v8n_pseudo, which only knows `product` -- and applies a strong
Gaussian blur to each person box (padded by 10%).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PERSON = 0  # COCO class id


def load_model(weights="yolov8n.pt"):
    from ultralytics import YOLO
    m = YOLO(weights)
    if m.names.get(PERSON) != "person":
        raise SystemExit(f"{weights} is not a COCO model (class 0 = {m.names.get(PERSON)!r}); use the stock yolov8n.pt")
    return m


def person_boxes(model, im, conf=0.25):
    r = model.predict(np.asarray(im.convert("RGB"))[:, :, ::-1], conf=conf, classes=[PERSON], verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))


def blur_boxes(im, boxes, pad=0.10):
    """Blur each box (x1,y1,x2,y2 in pixels) with a radius scaled to the box size. Returns a new image."""
    im = im.convert("RGB").copy()
    W, H = im.size
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        x1, y1 = max(0, int(x1 - pad * w)), max(0, int(y1 - pad * h))
        x2, y2 = min(W, int(x2 + pad * w)), min(H, int(y2 + pad * h))
        if x2 <= x1 or y2 <= y1:
            continue
        reg = im.crop((x1, y1, x2, y2))
        im.paste(reg.filter(ImageFilter.GaussianBlur(max(8, 0.15 * max(x2 - x1, y2 - y1)))), (x1, y1))
    return im


def blur_image(im, model, conf=0.25):
    """-> (image with people blurred, number of people)"""
    b = person_boxes(model, im, conf)
    return (blur_boxes(im, b) if len(b) else im), len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out-dir", help="write here instead of overwriting")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--weights", default="yolov8n.pt")
    a = ap.parse_args()
    model = load_model(a.weights)
    for p in map(Path, a.images):
        out, n = blur_image(Image.open(p), model, a.conf)
        dst = Path(a.out_dir) / p.name if a.out_dir else p
        dst.parent.mkdir(parents=True, exist_ok=True)
        out.save(dst, quality=92) if dst.suffix.lower() in (".jpg", ".jpeg") else out.save(dst)
        print(f"[blur] {p} -> {dst}: {n} person(s)")


if __name__ == "__main__":
    main()

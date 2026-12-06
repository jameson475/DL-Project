"""Readers/writers for the file formats in TRAINING_PLAN §11."""
import csv, json
from pathlib import Path

import numpy as np

from .boxes import xywh_to_xyxy, xyxy_to_xywh

META_RAW_FIELDS = ["stem", "file", "width", "height", "datetime", "lat", "lon", "camera"]
META_FIELDS = META_RAW_FIELDS + ["session", "store", "split", "keep"]


# ---------- csv ----------
def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------- predictions: data/preds/<detector>/<stem>.json ----------
def write_pred(path, stem, width, height, boxes, scores, time_s, **extra):
    rec = {"stem": stem, "width": int(width), "height": int(height),
           "boxes": np.asarray(boxes, dtype=float).reshape(-1, 4).round(2).tolist(),
           "scores": np.asarray(scores, dtype=float).round(5).tolist(),
           "time_s": float(time_s), **extra}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rec))


def read_pred(path):
    r = json.loads(Path(path).read_text())
    r["boxes"] = np.asarray(r["boxes"], dtype=np.float32).reshape(-1, 4)
    r["scores"] = np.asarray(r["scores"], dtype=np.float32)
    return r


def read_preds_dir(d):
    return {p.stem: read_pred(p) for p in sorted(Path(d).glob("*.json"))}


# ---------- COCO GT ----------
def read_coco(path):
    """-> {stem: {"width", "height", "boxes" (xyxy)}}; images without annotations get empty arrays."""
    c = json.loads(Path(path).read_text())
    out = {}
    for im in c["images"]:
        out[im["id"]] = {"stem": Path(im["file_name"]).stem, "width": im["width"], "height": im["height"], "boxes": []}
    for a in c["annotations"]:
        out[a["image_id"]]["boxes"].append(a["bbox"])
    res = {}
    for v in out.values():
        res[v["stem"]] = {"width": v["width"], "height": v["height"],
                          "boxes": xywh_to_xyxy(v["boxes"]) if v["boxes"] else np.zeros((0, 4), np.float32)}
    return res


def write_coco(path, images):
    """images: list of {"stem", "width", "height", "boxes" (xyxy), optional "scores"}."""
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "product"}]}
    aid = 1
    for iid, im in enumerate(images, 1):
        coco["images"].append({"id": iid, "file_name": f"{im['stem']}.jpg",
                               "width": int(im["width"]), "height": int(im["height"])})
        for k, b in enumerate(xyxy_to_xywh(im["boxes"]).tolist()):
            ann = {"id": aid, "image_id": iid, "category_id": 1, "bbox": [round(x, 2) for x in b],
                   "area": round(b[2] * b[3], 2), "iscrowd": 0}
            if "scores" in im:
                ann["score"] = float(im["scores"][k])
            coco["annotations"].append(ann)
            aid += 1
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(coco))
    return coco

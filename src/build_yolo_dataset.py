"""WP5 C1: whole images, train/val pseudo-labels only; no test in dataset.yaml."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from src.common.boxes import xyxy_to_xywh
from src.common.postprocess import filter_boxes
from src.wp56_utils import b2_config, digest_file, fingerprint, locked_config, progress, rows, scale_boxes, validate_inputs, write_json


def normalized_labels(boxes, width, height):
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    xywh = xyxy_to_xywh(b)
    # xyxy -> top-left xywh -> center xywh, which is the format YOLO expects.
    xywh[:, :2] += xywh[:, 2:] / 2
    # Normalize by the actual training image size so each value is in [0, 1].
    xywh /= np.array([width, height, width, height], np.float32)
    if len(xywh) and (not np.isfinite(xywh).all() or (xywh < 0).any() or (xywh > 1+1e-6).any()):
        raise ValueError('Invalid normalized YOLO coordinates')
    return xywh


def build(root, config='configs/gdino.yaml', force=False):
    root = Path(root).resolve()
    cfg = locked_config(config)
    validate_inputs(root)
    selected = rows(root)
    # I only include train and val here. Test stays out of training and early stopping.
    trainval = [r for r in selected if r['split'] in ('train', 'val')]
    signature = fingerprint({'meta': digest_file(root/'meta.csv'), 'config': cfg,
        'preds': {r['stem']: digest_file(root/'preds/gdino_raw'/f"{r['stem']}.json") for r in trainval},
        'images': {r['stem']: digest_file(root/'images_1600'/f"{r['stem']}.jpg") for r in trainval}, 'format': 2})
    dest = root/'yolo'
    marker = dest/'wp5_manifest.json'
    if marker.exists() and not force:
        if json.loads(marker.read_text())['signature'] != signature:
            raise ValueError('Dataset inputs changed. Rebuild deliberately with --force and start a separate training run.')
        required = [dest/k/r['split']/f"{r['stem']}.{ext}" for r in trainval
                    for k, ext in [('images','jpg'),('labels','txt')]]
        if all(p.exists() for p in required):
            print('[C1] dataset cache is complete; unchanged');return dest/'dataset.yaml'
    # Clearing only this generated dataset prevents stale test/old split images from leaking in.
    if dest.exists():
        shutil.rmtree(dest)
    counts = {'train': [], 'val': []}
    sizes = {'train': [], 'val': []}
    for r in trainval:
        stem, split = r['stem'], r['split']
        p = json.loads((root/'preds/gdino_raw'/f'{stem}.json').read_text())
        # Reuse the team's postprocessing so the student gets the same pseudo-label rule.
        b, _, _ = filter_boxes(p['boxes'], p['scores'], p['width'], p['height'], b2_config(cfg))
        src = root/'images_1600'/f'{stem}.jpg'
        with Image.open(src) as im:
            width, height = im.size
        # The teacher boxes are in original pixels; the copied image is smaller.
        b = scale_boxes(b, (p['width'], p['height']), (width, height))
        b = b[(b[:,2]>b[:,0]) & (b[:,3]>b[:,1])]
        labels = normalized_labels(b, width, height)
        img_dest = dest/'images'/split/f'{stem}.jpg'
        lab_dest = dest/'labels'/split/f'{stem}.txt'
        img_dest.parent.mkdir(parents=True, exist_ok=True);lab_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, img_dest)
        # Class 0 is product in YOLO; COCO uses category id 1 for the same class.
        lab_dest.write_text(''.join('0 '+' '.join(f'{v:.8f}' for v in b)+'\n' for b in labels))
        counts[split].append(len(labels))
        sizes[split].extend((b[:,2:]-b[:,:2]).tolist())
    (dest/'dataset.yaml').write_text(yaml.safe_dump({'path':str(dest), 'train':'images/train',
        'val':'images/val', 'nc':1, 'names':['product']}, sort_keys=False))
    manifest = {'signature':signature,'pseudo_thr':cfg['pseudo_thr'],'max_area_frac':cfg['max_area_frac'],
        'whole_image_training':True,'images':{s:len(v) for s,v in counts.items()},
        'boxes':{s:int(sum(v)) for s,v in counts.items()},
        'mean_boxes_per_image':{s:float(np.mean(v)) if v else 0 for s,v in counts.items()},
        'box_width_height_pixels_p05_p50_p95':{s:np.percentile(np.asarray(v),[5,50,95],axis=0).tolist() if v else [] for s,v in sizes.items()}}
    write_json(marker,manifest);print('[C1]', json.dumps(manifest,indent=2))
    write_json('results/wp5/dataset_stats.json',manifest)
    progress(f'C1 built train/val pseudo-label dataset: {manifest["images"]}; test excluded; threshold 0.25.')
    return dest/'dataset.yaml'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',default='data');ap.add_argument('--config',default='configs/gdino.yaml');ap.add_argument('--force',action='store_true')
    a=ap.parse_args();build(a.data_root,a.config,a.force)

if __name__=='__main__':main()

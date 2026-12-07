"""WP5/6 helpers; upstream src/common is left unchanged."""
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import yaml


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, path)


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def rows(root, split=None):
    with open(Path(root) / 'meta.csv', newline='') as f:
        result = [r for r in csv.DictReader(f) if r['keep'] == '1'
                  and r['split'] in ('train', 'val', 'test')]
    return sorted([r for r in result if split is None or r['split'] == split], key=lambda r: r['stem'])


# I keep the teacher settings fixed at the values selected in WP4.
# This prevents a later experiment from quietly changing the training labels.
def locked_config(path='configs/gdino.yaml'):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get('pseudo_thr') != .25 or cfg.get('max_area_frac') != .30:
        raise ValueError('Expected WP4 locked pseudo_thr=0.25 and max_area_frac=0.30. Do not retune on test.')
    return cfg


def b2_config(cfg, threshold=None, sources=None):
    c = {k: cfg[k] for k in ('nms_iou', 'max_area_frac', 'contain_thr') if k in cfg}
    c['box_thr'] = cfg['pseudo_thr'] if threshold is None else threshold
    if sources is not None:
        c['use_sources'] = list(sources)
    return c


def select_device(request='auto'):
    import torch
    from src.common.device import get_device
    if request == 'auto':
        return get_device()[0]
    if request in ('0', 'cuda', 'cuda:0'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. In Colab select Runtime > Change runtime type > GPU.')
        return 'cuda:0'
    if request == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable')
    return request


# GPU calls can finish after Python returns, so timing needs an explicit sync.
def sync(device):
    import torch
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    elif str(device) == 'mps':
        torch.mps.synchronize()


def disable_external_tracking():
    """Keep optional experiment services disabled; output is saved locally/Drive only."""
    os.environ['WANDB_MODE']='disabled'
    os.environ['COMET_MODE']='DISABLED'
    import ultralytics
    settings=getattr(ultralytics,'settings',None)
    if settings is not None:
        settings.update({k:False for k in ('sync','hub','wandb','comet','clearml','mlflow',
            'neptune','dvc','raytune','tensorboard') if k in settings})


def seed_everything(seed=42):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment(device):
    import torch
    versions = {}
    for name in ('torch', 'torchvision', 'ultralytics', 'transformers', 'numpy', 'pycocotools'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    hardware = platform.processor() or platform.machine()
    gpu_uuid = None
    if str(device).startswith('cuda'):
        props = torch.cuda.get_device_properties(device)
        hardware = props.name
        gpu_uuid = str(getattr(props, 'uuid', 'unavailable'))
    return {'device': str(device), 'hardware': hardware, 'gpu_uuid': gpu_uuid,
            'platform': platform.platform(), 'python': platform.python_version(), 'versions': versions,
            'cuda_runtime': torch.version.cuda}


def log_setup(name):
    Path('logs').mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(f'logs/{name}.log')], force=True)


def progress(message):
    with open('PROGRESS.md', 'a') as f:
        f.write(f"\n- {time.strftime('%Y-%m-%d %H:%M:%S')} WP5/6: {message}\n")


# Boxes use xyxy coordinates. Each axis needs its own scale factor.
def scale_boxes(boxes, source_size, target_size):
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    b *= np.array([target_size[0] / source_size[0], target_size[1] / source_size[1]] * 2)
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, target_size[0])
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, target_size[1])
    return b


# I check the image dimensions before training because the GT and predictions
# use original-image coordinates, while YOLO trains on the 1600px copies.
def validate_inputs(root):
    """Validate actual dimensions and original-coordinate predictions before training."""
    from PIL import Image
    root = Path(root)
    active = rows(root)
    if len({r['stem'] for r in active}) != len(active):
        raise ValueError('Duplicate stems in meta.csv')
    for r in active:
        stem = r['stem']
        with Image.open(root / 'images' / f'{stem}.jpg') as im:
            size = im.size
        if size != (int(r['width']), int(r['height'])):
            raise ValueError(f'{stem}: upright image dimensions differ from meta.csv')
        with Image.open(root / 'images_1600' / f'{stem}.jpg') as im:
            if max(im.size) > 1600:
                raise ValueError(f'{stem}: images_1600 has the wrong dimensions')
        p = json.loads((root / 'preds/gdino_raw' / f'{stem}.json').read_text())
        if (p['width'], p['height']) != size or len(p['boxes']) != len(p['scores']):
            raise ValueError(f'{stem}: inconsistent raw prediction dimensions or arrays')
        if len(p.get('source', [])) != len(p['boxes']):
            raise ValueError(f'{stem}: full/tile source labels are required')
        b = np.asarray(p['boxes'], float).reshape(-1, 4)
        if not np.isfinite(b).all() or not np.isfinite(p['scores']).all():
            raise ValueError(f'{stem}: nonfinite raw predictions')
    by_stem = {r['stem']: r for r in active}
    gt_sets = {}
    for split in ('val', 'test'):
        d = json.loads((root / 'annotations' / f'{split}_gt.json').read_text())
        if {c['id']: c['name'] for c in d['categories']} != {1: 'product'}:
            raise ValueError('GT must have the single category product')
        ims = {im['id']: im for im in d['images']}
        stems = set()
        for im in d['images']:
            stem = Path(im['file_name']).stem
            r = by_stem.get(stem)
            if not r or r['split'] != split or (im['width'], im['height']) != (int(r['width']), int(r['height'])):
                raise ValueError(f'{split}_gt: split or coordinate mismatch for {stem}')
            stems.add(stem)
        if len(stems) != len(d['images']) or len(ims) != len(d['images']):
            raise ValueError('Duplicate GT images')
        for ann in d['annotations']:
            im = ims[ann['image_id']]
            x, y, w, h = ann['bbox']
            if ann['category_id'] != 1 or not all(np.isfinite([x, y, w, h])) or min(x, y) < 0 or min(w, h) <= 0 or x+w > im['width']+.1 or y+h > im['height']+.1:
                raise ValueError(f'Invalid GT annotation {ann["id"]}')
        gt_sets[split] = stems
    if gt_sets['val'] & gt_sets['test']:
        raise ValueError('val/test GT overlap')
    summary = {split: len(rows(root, split)) for split in ('train', 'val', 'test')}
    print('[inputs]', summary, '| GT:', {k: len(v) for k, v in gt_sets.items()})
    return summary

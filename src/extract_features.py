"""WP8: frozen image embeddings; run from project root with python -m src.extract_features."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.common.io import read_csv

MODELS = ('clip_b32', 'dinov2_s', 'dinov2_b')
CLIP_ARCH = 'ViT-B-32-quickgelu'


def crop_path(row, data_root):
    """Accept absolute, project-relative data/..., or data-root-relative paths."""
    root = Path(data_root)
    p = Path(row['file'])
    if p.is_absolute():
        candidates = [p]
    elif p.parts and p.parts[0] == 'data':
        candidates = [root.joinpath(*p.parts[1:]), p]
    else:
        candidates = [root / p, root.parent / p, p]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing crop {row['crop_id']}: {candidates}")


def square(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    w, h = image.size
    side = max(w, h)
    canvas = Image.new('RGB', (side, side), (127, 127, 127))
    canvas.paste(image, ((side-w)//2, (side-h)//2))
    return canvas


class FrozenEncoder:
    """Reusable encoder for WP9. Input: PIL images. Output: normalized float32 N x D."""
    def __init__(self, name, device='auto'):
        os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
        import torch
        from src.common.device import get_device
        self.torch = torch
        self.name = name
        self.device = get_device()[0] if device == 'auto' else device
        torch.manual_seed(42)
        if name == 'clip_b32':
            import open_clip
            self.net, _, self.preprocess = open_clip.create_model_and_transforms(
                CLIP_ARCH, pretrained='openai')
        elif name in ('dinov2_s', 'dinov2_b'):
            from transformers import AutoImageProcessor, AutoModel
            model_id = 'facebook/dinov2-' + ('small' if name == 'dinov2_s' else 'base')
            self.preprocess = AutoImageProcessor.from_pretrained(model_id)
            self.net = AutoModel.from_pretrained(model_id)
        else:
            raise ValueError(name)
        self.net.eval().requires_grad_(False).to(self.device)

    def encode(self, images):
        torch = self.torch
        images = [square(im) for im in images]
        with torch.inference_mode():
            if self.name == 'clip_b32':
                batch = torch.stack([self.preprocess(im) for im in images]).to(self.device)
                feats = self.net.encode_image(batch)
            else:
                batch = self.preprocess(images=images, return_tensors='pt').to(self.device)
                feats = self.net(**batch).last_hidden_state[:, 0, :]
            feats = torch.nn.functional.normalize(feats.float(), dim=-1)
        return feats.cpu().numpy().astype(np.float32)


def extract(args):
    root = Path(args.data_root)
    rows = sorted(read_csv(root/'crops/index.csv'), key=lambda r: r['crop_id'])
    if args.scope == 'protocol':
        from src.eval_retrieval import load_protocol
        _, _, _, pairs = load_protocol(root, args.target_split)
        needed = {cid for q, _, gallery in pairs for cid in [q, *gallery]}
        rows = [r for r in rows if r['crop_id'] in needed]
    ids = [r['crop_id'] for r in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Crop index must be nonempty with unique crop_id values')
    paths = [crop_path(r, root) for r in rows]
    fingerprint = hashlib.sha256(json.dumps([
        (i, str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
        for i, p in zip(ids, paths)]).encode()).hexdigest()
    dest = root/'features'/args.model
    manifest = {'model': args.model, 'crop_fingerprint': fingerprint,
                'padding': 'square_rgb127', 'seed': 42}
    if args.model == 'clip_b32':
        manifest['architecture'] = CLIP_ARCH
    if not args.force and (dest/'manifest.json').exists():
        previous = json.loads((dest/'manifest.json').read_text())
        if all(previous.get(k) == v for k, v in manifest.items()):
            if (dest/'feats.npy').exists() and (dest/'ids.txt').exists():
                old = np.load(dest/'feats.npy')
                old_ids = (dest/'ids.txt').read_text().splitlines()
                if old_ids == ids and old.ndim == 2 and len(old) == len(ids):
                    print(f'[cache] {dest}: {len(ids)} crops; skipped')
                    return
        raise ValueError('Cache is stale or incomplete; rerun with --force')
    encoder = FrozenEncoder(args.model, args.device)
    from tqdm import tqdm
    chunks = []
    for start in tqdm(range(0, len(paths), args.batch_size), desc=args.model):
        images = []
        for path in paths[start:start+args.batch_size]:
            with Image.open(path) as im:
                images.append(im.copy())
        chunks.append(encoder.encode(images))
    features = np.concatenate(chunks)
    if not np.isfinite(features).all() or not np.allclose(
            np.linalg.norm(features, axis=1), 1, atol=1e-4):
        raise ValueError('Invalid embeddings')
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'feats.npy.tmp').open('wb') as f:
        np.save(f, features)
    (dest/'feats.npy.tmp').replace(dest/'feats.npy')
    (dest/'ids.txt').write_text('\n'.join(ids)+'\n')
    manifest['device'] = encoder.device
    (dest/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Saved {features.shape} to {dest}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data-root', default='data')
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--force', action='store_true')
    p.add_argument('--target-split', choices=['test', 'val'], default='test')
    p.add_argument('--scope', choices=['protocol', 'all'], default='protocol',
                   help='protocol: only labeled queries and ALL GT crops in their target photos')
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('--batch-size must be positive')
    extract(args)

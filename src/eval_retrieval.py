"""WP8: exhaustive cross-photo query/target retrieval on all target GT crops."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.common.io import read_csv
from src.extract_features import crop_path


def ranking_metrics(relevant):
    rel = np.asarray(relevant, dtype=bool)
    if not rel.any():
        raise ValueError('A legal query-target pair must contain a positive')
    precision = np.cumsum(rel) / np.arange(1, len(rel)+1)
    return {'hit1': float(rel[0]), 'hit5': float(rel[:5].any()),
            'ap': float(precision[rel].sum()/rel.sum())}


def load_protocol(root, target_split='test'):
    rows = read_csv(root/'crops/index.csv')
    index = {r['crop_id']: r for r in rows}
    if len(index) != len(rows):
        raise ValueError('Duplicate crop IDs in index')
    labels, brands = {}, {}
    for r in read_csv(root/'sku_labels.csv'):
        cid, sku = r['crop_id'], r['sku'].strip()
        if cid not in index or not sku:
            raise ValueError(f'Unknown crop or empty SKU: {r}')
        if cid in labels:
            raise ValueError(f'Duplicate SKU label: {cid}')
        labels[cid] = sku
        if r.get('brand', '').strip():
            brand = r['brand'].strip()
            if sku in brands and brands[sku] != brand:
                raise ValueError(f'Inconsistent brand for {sku}')
            brands[sku] = brand
    brand_file = root/'sku_brand.csv'
    if brand_file.exists():
        for r in read_csv(brand_file):
            if r.get('brand', '').strip():
                if r['sku'] in brands and brands[r['sku']] != r['brand'].strip():
                    raise ValueError(f'Inconsistent brand for {r["sku"]}')
                brands[r['sku']] = r['brand'].strip()
    # WP7 explicitly identifies these as colour placeholders, not actual brands.
    brands = {sku: brand for sku, brand in brands.items()
              if brand.lower() not in {'black', 'green', 'yellow'}}
    galleries = {}
    for cid, r in index.items():
        if r['split'] == target_split and r['source'] == 'gt':
            galleries.setdefault(r['stem'], []).append(cid)
    for gallery in galleries.values():
        gallery.sort()
    pairs = []
    for q in sorted(labels):
        for stem, gallery in sorted(galleries.items()):
            if stem != index[q]['stem'] and any(labels.get(g) == labels[q] for g in gallery):
                pairs.append((q, stem, gallery))
    if not pairs:
        raise ValueError('No legal cross-photo pairs. Check SKU labels and split/source fields.')
    return index, labels, brands, pairs


def confusion_image(root, index, ids, path):
    canvas = Image.new('RGB', (720, 270), 'white')
    draw = ImageDraw.Draw(canvas)
    for k, (label, cid) in enumerate(zip(('query', 'wrong top-1', 'correct'), ids)):
        with Image.open(crop_path(index[cid], root)) as im:
            thumb = ImageOps.contain(im.convert('RGB'), (230, 230))
        canvas.paste(thumb, (k*240+(240-thumb.width)//2, 30+(230-thumb.height)//2))
        draw.text((k*240+5, 5), label, fill='black')
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def evaluate(root, model, protocol, output_dir, max_examples=5, write_pairs=True):
    index, labels, brands, pairs = protocol
    feature_dir = root/'features'/model
    ids = (feature_dir/'ids.txt').read_text().splitlines()
    feats = np.load(feature_dir/'feats.npy')
    if len(ids) != len(set(ids)) or feats.ndim != 2 or len(feats) != len(ids):
        raise ValueError(f'{model}: invalid feature/ID alignment')
    if not np.isfinite(feats).all() or not np.allclose(np.linalg.norm(feats, axis=1), 1, atol=1e-4):
        raise ValueError(f'{model}: embeddings must be finite and L2 normalized')
    lookup = {cid: i for i, cid in enumerate(ids)}
    needed = {cid for q, _, gallery in pairs for cid in [q, *gallery]}
    missing = needed - lookup.keys()
    if missing:
        raise ValueError(f'{model}: missing {len(missing)} embeddings; example {sorted(missing)[:3]}')
    records, errors, same_brand, brand_known_errors, saved = [], 0, 0, 0, 0
    for q, stem, gallery in pairs:
        scores = feats[[lookup[g] for g in gallery]] @ feats[lookup[q]]
        order = np.argsort(-scores, kind='stable')
        ranked = [gallery[i] for i in order]
        relevant = [labels.get(g) == labels[q] for g in ranked]
        metric = ranking_metrics(relevant)
        records.append({'query': q, 'target': stem, 'sku': labels[q],
                        'gallery_size': len(gallery), 'top5': ranked[:5], **metric})
        if not relevant[0]:
            errors += 1
            qb, predicted_brand = brands.get(labels[q]), brands.get(labels.get(ranked[0]))
            if qb is not None and predicted_brand is not None:
                brand_known_errors += 1
                same_brand += int(qb == predicted_brand)
            if saved < max_examples:
                correct = next(g for g, yes in zip(ranked, relevant) if yes)
                confusion_image(root, index, [q, ranked[0], correct],
                                output_dir/'e5_confusions'/model/f'{saved:03d}.jpg')
                saved += 1
    metrics = {'Hit@1': float(np.mean([r['hit1'] for r in records])),
               'Hit@5': float(np.mean([r['hit5'] for r in records])),
               'mAP': float(np.mean([r['ap'] for r in records])), 'n_pairs': len(records),
               'n_queries': len({r['query'] for r in records}), 'top1_errors': errors,
               'same_brand_errors': same_brand, 'brand_known_errors': brand_known_errors,
               'brand_unknown_errors': errors-brand_known_errors,
               'same_brand_fraction_of_errors': same_brand/errors if errors and brand_known_errors == errors else None,
               'same_brand_fraction_of_known_brand_errors': same_brand/brand_known_errors if brand_known_errors else None}
    if write_pairs:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir/f'e5_pairs_{model}.json').write_text(json.dumps(records, indent=2))
    manifest = feature_dir/'manifest.json'
    meta = json.loads(manifest.read_text()) if manifest.exists() else {}
    return metrics, meta


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data-root', default='data')
    p.add_argument('--models', nargs='+', default=['clip_b32', 'dinov2_s', 'dinov2_b'])
    p.add_argument('--output-dir', default='results')
    p.add_argument('--target-split', choices=['test', 'val'], default='test')
    p.add_argument('--max-examples', type=int, default=5)
    p.add_argument('--check-only', action='store_true', help='validate labels and crop paths without models')
    args = p.parse_args()
    root, out = Path(args.data_root), Path(args.output_dir)
    protocol = load_protocol(root, args.target_split)
    if args.check_only:
        index, labels, _, pairs = protocol
        needed = {cid for q, _, gallery in pairs for cid in [q, *gallery]}
        for cid in needed:
            crop_path(index[cid], root)
        print(json.dumps({'labeled_crops': len(labels), 'skus': len(set(labels.values())),
                          'query_target_pairs': len(pairs), 'required_crops': len(needed),
                          'target_photos': len({b for _, b, _ in pairs})}, indent=2))
        return
    result = {'exp': 'E5', 'config': {'models': args.models, 'target_split': args.target_split,
              'seed': 42, 'gallery': 'all GT crops from one target photo',
              'query_photo_differs_from_target': True},
              'metrics': {}, 'device': {}, 'feature_metadata': {},
              'timestamp': datetime.now(timezone.utc).isoformat()}
    for model in args.models:
        metrics, meta = evaluate(root, model, protocol, out, args.max_examples)
        result['metrics'][model] = metrics
        result['device'][model] = meta.get('device', 'unknown')
        result['feature_metadata'][model] = meta
        print(model, json.dumps(metrics))
    out.mkdir(parents=True, exist_ok=True)
    (out/'E5.json').write_text(json.dumps(result, indent=2))
    print(f'Saved {out / "E5.json"}; no model selected using test scores.')


if __name__ == '__main__':
    main()

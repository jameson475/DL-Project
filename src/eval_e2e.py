"""WP9: compare GT crops, YOLOv8n and Grounding DINO for SKU localization."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

from src.common.boxes import as_array, iou_matrix
from src.common.io import read_coco, read_pred
from src.common.postprocess import filter_boxes
from src.eval_retrieval import evaluate, load_protocol
from src.extract_features import MODELS, FrozenEncoder, crop_path


def localization(order, boxes, positives):
    overlaps = iou_matrix(boxes, positives)
    matches = (overlaps[order] >= 0.5).any(axis=1)
    return bool(len(matches) and matches[0]), bool(matches[:5].any())


def detector(args, name, config, device):
    if args.mode == 'cached':
        directory = Path(args.data_root) / 'preds' / name

        def predict(stem, image, resized):
            rec = read_pred(directory / f'{stem}.json')
            if (rec['width'], rec['height']) != image.size:
                raise ValueError(f'{stem}: prediction dimensions differ from the original image')
            if name == 'yolov8n':
                keep = rec['scores'] >= args.yolo_conf if args.yolo_conf is not None else slice(None)
                return rec['boxes'][keep]
            if args.gdino_source == 'full' and 'source' not in rec:
                raise ValueError(f'{stem}: missing Grounding DINO source field')
            return filter_boxes(rec['boxes'], rec['scores'], *image.size, config, rec.get('source'))[0]

        return predict

    if name == 'yolov8n':
        from ultralytics import YOLO
        model = YOLO(args.yolo_weights)
        yolo_device = device.partition(':')[2] or '0' if device.startswith('cuda') else device

        def predict(stem, image, resized):
            result = model.predict(resized, conf=args.yolo_conf, imgsz=args.yolo_imgsz,
                                   max_det=500, device=yolo_device, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            return boxes * np.asarray([image.width / resized.width, image.height / resized.height] * 2)

        return predict

    from src.gdino_infer import GDino, detect_image
    raw = config['raw']
    model = GDino(device)
    nx, ny = (1, 1) if args.gdino_source == 'full' else map(int, str(raw['tile']).split('x'))
    options = argparse.Namespace(no_full=False, prompt=raw['prompt'], raw_thr=raw['raw_thr'],
                                 overlap=raw['overlap'], batch=args.gdino_batch)

    def predict(stem, image, resized):
        boxes, scores, _, sources, _, _ = detect_image(model, image, options, nx, ny)
        return filter_boxes(boxes, scores, *image.size, config, sources)[0]

    return predict


def read_image(path):
    with Image.open(path) as image:
        return image.convert('RGB')


def render(query, shelf, top, name, hits, destination):
    canvas = Image.new('RGB', (1200, 740), 'white')
    draw = ImageDraw.Draw(canvas)
    thumb = ImageOps.contain(query, (210, 250))
    canvas.paste(thumb, (10, 60))
    view = ImageOps.contain(shelf, (960, 680))
    canvas.paste(view, (230, 45))
    sx, sy = view.width / shelf.width, view.height / shelf.height
    for rank, (x1, y1, x2, y2) in reversed(list(enumerate(top, 1))):
        coords = (230 + x1 * sx, 45 + y1 * sy, 230 + x2 * sx, 45 + y2 * sy)
        color = '#ff5500' if rank == 1 else '#0066dd'
        draw.rectangle(coords, outline=color, width=4)
        draw.text(coords[:2], str(rank), fill='white', stroke_width=2, stroke_fill=color)
    draw.text((10, 15), f'Query  |  {name}  |  Top-1 hit={hits[0]}  Top-5 hit={hits[1]}', fill='black')
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def run_detector(args, name, config, protocol, gt, encoder, query_features, make_demos):
    from src.make_crops import crop_boxes

    root = Path(args.data_root)
    index, labels, _, pairs = protocol
    predict = detector(args, name, config, encoder.device)
    cache, records = {}, []

    def inputs(stem):
        shelf = read_image(root / 'images' / f'{stem}.jpg')
        needs_resized = args.crop_source == 'images_1600' or (name == 'yolov8n' and args.mode == 'live')
        resized = read_image(root / 'images_1600' / f'{stem}.jpg') if needs_resized else None
        return shelf, resized

    def candidates(stem, shelf, resized):
        raw = predict(stem, shelf, resized)
        gt_record = gt[stem]
        if (gt_record['width'], gt_record['height']) != shelf.size:
            raise ValueError(f'{stem}: GT dimensions differ from the original image')
        crop_image = resized if args.crop_source == 'images_1600' else shelf
        kept = crop_boxes(crop_image, raw, *shelf.size)
        boxes = as_array([raw[i] for i, _ in kept])
        crops = [crop for _, crop in kept]
        features = [encoder.encode(crops[i:i + args.batch_size])
                    for i in range(0, len(crops), args.batch_size)]
        return boxes, np.concatenate(features) if features else None

    if args.mode == 'live':
        _, stem, _ = pairs[0]
        candidates(stem, *inputs(stem))  # warm-up

    latency = []
    for n, (query, stem, gallery) in enumerate(pairs):
        print(f'[{name}] pair {n + 1}/{len(pairs)}', flush=True)
        if args.mode == 'live' or stem not in cache:
            shelf, resized = inputs(stem)
            start = perf_counter()
            boxes, features = candidates(stem, shelf, resized)
            if args.mode == 'cached':
                cache[stem] = boxes, features
        else:
            boxes, features = cache[stem]
        order = np.argsort(-(features @ query_features[query]), kind='stable') if features is not None else np.empty(0, dtype=int)
        if args.mode == 'live':
            latency.append(perf_counter() - start)
        positives = [gt[stem]['boxes'][int(g.rsplit('__', 1)[1])] for g in gallery if labels.get(g) == labels[query]]
        hits = localization(order, boxes, positives)
        records.append({'query': query, 'target': stem, 'sku': labels[query], 'Hit@1': hits[0], 'Hit@5': hits[1],
                        'n_candidates': len(boxes), 'top5_xyxy': boxes[order[:5]].tolist()})
        if make_demos and n < args.demos:
            query_image = read_image(crop_path(index[query], root))
            render(query_image, read_image(root / 'images' / f'{stem}.jpg'), boxes[order[:5]],
                   name, hits, Path(args.output_dir) / 'e8_demo' / f'{n + 1:02}.jpg')
    return {'Hit@1': float(np.mean([r['Hit@1'] for r in records])),
            'Hit@5': float(np.mean([r['Hit@5'] for r in records])),
            'n_pairs': len(records), 'empty_galleries': sum(r['n_candidates'] == 0 for r in records),
            'mean_latency_s': float(np.mean(latency)) if latency else None,
            'p90_latency_s': float(np.percentile(latency, 90)) if latency else None}, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default='data')
    p.add_argument('--output-dir', default='results')
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--selection', required=True, choices=['validation', 'preselected', 'test-exploratory'])
    p.add_argument('--mode', choices=['cached', 'live'], default='cached')
    p.add_argument('--detectors', nargs='+', choices=['yolov8n', 'gdino_raw'], default=['yolov8n', 'gdino_raw'])
    p.add_argument('--gdino-config', default='configs/gdino.yaml')
    p.add_argument('--gdino-source', choices=['locked', 'full'], default='locked')
    p.add_argument('--yolo-weights')
    p.add_argument('--yolo-conf', type=float)
    p.add_argument('--yolo-imgsz', type=int, default=1024)
    p.add_argument('--gdino-batch', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='auto')
    p.add_argument('--crop-source', choices=['images', 'images_1600'], default='images_1600')
    p.add_argument('--demos', type=int, default=5)
    args = p.parse_args()
    if min(args.batch_size, args.yolo_imgsz, args.gdino_batch) < 1:
        p.error('batch sizes and image size must be positive')
    if args.yolo_conf is not None and not 0 <= args.yolo_conf <= 1:
        p.error('--yolo-conf must be between 0 and 1')
    if args.mode == 'live' and 'yolov8n' in args.detectors and (not args.yolo_weights or args.yolo_conf is None):
        p.error('live YOLO requires --yolo-weights and the WP5 validation threshold --yolo-conf')
    root, out = Path(args.data_root), Path(args.output_dir)
    protocol = load_protocol(root)
    index, _, _, pairs = protocol
    gt = read_coco(root / 'annotations/test_gt.json')
    for _, stem, gallery in pairs:
        for g in gallery:
            recorded = [float(index[g][key]) for key in ('x1', 'y1', 'x2', 'y2')]
            box = gt[stem]['boxes'][int(g.rsplit('__', 1)[1])]
            if not np.allclose(box, recorded, rtol=0, atol=0.11):
                raise ValueError(f'{g}: crop index and canonical GT differ')
    raw = yaml.safe_load(Path(args.gdino_config).read_text())
    threshold = raw['pseudo_thr'] if args.gdino_source == 'locked' else 0.15
    config = dict(raw=raw, box_thr=threshold, max_area_frac=raw['max_area_frac'],
                  nms_iou=raw['nms_iou'], contain_thr=raw['contain_thr'],
                  use_sources=['full'] if args.gdino_source == 'full' else ['tile', 'full'])
    ref, _ = evaluate(root, args.model, protocol, out, max_examples=0, write_pairs=False)
    feat_dir = root / 'features' / args.model
    ids = (feat_dir / 'ids.txt').read_text().splitlines()
    vectors = np.load(feat_dir / 'feats.npy')
    queries = {q for q, _, _ in pairs}
    query_features = {cid: vec for cid, vec in zip(ids, vectors) if cid in queries}
    encoder = FrozenEncoder(args.model, args.device)
    metrics = {'gt_reference': {key: ref[key] for key in ('Hit@1', 'Hit@5', 'n_pairs')}}
    records = {}
    for i, name in enumerate(args.detectors):
        metrics[name], records[name] = run_detector(
            args, name, config, protocol, gt, encoder, query_features, make_demos=i == 0)
    result = {'exp': 'E8', 'device': encoder.device, 'timestamp': datetime.now(timezone.utc).isoformat(),
              'config': {'model': args.model, 'selection': args.selection, 'mode': args.mode, 'iou': 0.5,
                         'crop_source': args.crop_source, 'gdino_source': args.gdino_source, 'gdino_conf': threshold,
                         'yolo_conf': args.yolo_conf, 'yolo_imgsz': args.yolo_imgsz,
                         'latency_scope': 'live detection, candidate crops and encoding, and ranking; query feature and shelf images preloaded'},
              'metrics': metrics, 'pairs': records}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'E8.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()

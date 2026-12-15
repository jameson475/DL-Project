# Label-free Retail Shelf Detection and Fine-grained Product Retrieval

COMS W4995 final project.

The project has two objectives:

1. **Label-free shelf detection.** Grounding DINO is a zero-shot teacher. It produces pseudo-labels, which are distilled into a single-class YOLOv8n detector. The teacher and the student are compared on a small human-corrected test set, for accuracy and for speed.
2. **Fine-grained product retrieval.** Frozen CLIP and DINOv2 features are compared for finding a given product (SKU) on a shelf photo. The best detector is then combined with the best feature model for an end-to-end evaluation.

Photos are our own phone pictures of retail shelves (grocery stores and other retail stores), 576 photos from 10 stores. The images are **not** in this repository; they are shared separately with the team.

## Status

| Work package | What | Status |
|---|---|---|
| WP0 | Shared code (`src/common/`), tests | done |
| WP1 | Image preparation, audit, train/val/test split | done |
| WP2 | Grounding DINO inference (3×3 tiles + full image) | done |
| WP3 | Human-corrected boxes for val (8 images) and test (28 images) | done |
| WP4 | Threshold selection on val + teacher evaluation (E1) | done |
| WP5 | YOLOv8n distillation (E2) | done: F1 0.564 / AP50 0.593 on test (teacher full image: 0.687 / 0.603) |
| WP6 | Speed benchmark | done: T4, 606 ms YOLOv8n vs 1050 ms GDINO full image vs 6299 ms tiled |
| WP7 | Product crops + SKU labeling | done: 20 SKUs, 87 crops, 35 query-target pairs (30 min of labeling) |
| WP8 | Frozen-feature retrieval: CLIP ViT-B/32, DINOv2-S, DINOv2-B (E5) | done: best Hit@1 88.6% (DINOv2-S) |
| WP9 | End-to-end detection + retrieval (E8) | done: Hit@1 65.7% with YOLOv8n boxes vs 88.6% with GT boxes |
| WP11 | Summary tables and figures | done: `results/summary.md`, `results/figures/` |

Out of scope (cut for time): YOLOv8s, a second pseudo-label threshold, self-training, tiled YOLO training, the sliding-window retrieval baseline (E4), and DINOv2 fine-tuning (E6).

`TRAINING_PLAN.md` records the scope, protocol, file formats and status of every work package.

## Results

All tables and figures: [`results/summary.md`](results/summary.md) (regenerate with `python -m src.summarize`).

| Experiment | Result (test) |
|---|---|
| E1 teacher, Grounding DINO 3×3 tiles + full image @0.25 | P 0.721 / R 0.470 / F1 0.569 / AP50 0.558, 6.9 s per photo (MacBook GPU) |
| E1 teacher, full image only @0.15 | P 0.741 / R 0.640 / F1 0.687 / AP50 0.603, 0.8 s per photo |
| E2 student, YOLOv8n @0.52 | P 0.818 / R 0.430 / F1 0.564 / AP50 0.593, 3.1M parameters |
| E5 frozen retrieval, Hit@1 | CLIP 71.4%, DINOv2-S 88.6%, DINOv2-B 77.1% |
| E8 end to end (DINOv2-S), Hit@1 | GT boxes 88.6%, YOLOv8n 65.7%, Grounding DINO 60.0% |

Thresholds were chosen on val only and then locked (`configs/gdino.yaml`: `box_thr = 0.25`, `max_area_frac = 0.30`). Detection is evaluated on 28 test photos with 969 human-corrected boxes, matched at IoU 0.5; mAP uses all boxes with score ≥ 0.10.

Two findings from E1 (full report: `results/e1/E1_report.md`):
- **Val and test disagree on the threshold.** The best threshold on test would be 0.15 (F1 0.682), not 0.25. The val set is small: 8 images from 3 shelf segments, mostly bottles and cartons, which Grounding DINO scores high. Test has 14 segments with lower-scoring products (noodle bags, seafood trays, toys). The threshold was not re-tuned on test.
- **Tiling does not pay off.** Full-image inference alone is more accurate and about 9× faster.

## Repository layout

```
configs/gdino.yaml        Grounding DINO settings; pseudo_thr is locked
src/common/               shared I/O, box utilities, B2 post-processing filter, device detection
src/prepare_images.py     WP1: orientation fix, 1600 px copies, EXIF metadata
src/audit.py              WP1: contact sheets for manual review
src/sessions.py           WP1: group photos into shelf segments and stores
src/make_splits.py        WP1: train/val/test split (contiguous time blocks per store)
src/gdino_infer.py        WP2: Grounding DINO inference
src/export_for_annotation.py, merge_coco.py, check_gt.py    WP3: CVAT packs, merge, checks
src/eval_det.py           WP4: P/R/F1 and COCO mAP for any detector
src/run_e1.py             WP4: threshold sweep on val, lock, E1 report on test
src/make_crops.py         WP7: product crops (GT boxes of test images + pseudo-label boxes of other photos)
src/propose_sku_clusters.py   WP7: DINOv2-S candidates for SKU folders (anchored on GT crops)
src/sku_tool.py           WP7: click-to-select SKU labeling page
src/build_sku_index.py    WP7: SKU folders / sku_tool export -> data/sku_labels.csv + checks
src/build_yolo_dataset.py, train_yolo.py, run_e2.py, benchmark_speed.py   WP5/WP6: YOLOv8n student, E2, speed
src/extract_features.py, eval_retrieval.py    WP8: frozen features, E5
src/eval_e2e.py           WP9: end-to-end detection + retrieval, E8
src/summarize.py          WP11: results/summary.md + results/figures/ (300 dpi)
src/blur_people.py        WP11: blur people in figures (stock COCO YOLOv8n, class person)
tests/                    pytest unit tests
results/                  summary.md, figures/, E1 (e1/), E2, E5, E8 results
```

All files exchanged between work packages follow the formats in `TRAINING_PLAN.md` §5. In particular:
- predictions are in `data/preds/<detector>/<stem>.json`, in original-image pixels, xyxy;
- ground truth is in `data/annotations/{val,test}_gt.json`, COCO format with a single class `product`.

## Quick start

```bash
# install PyTorch for your platform first (https://pytorch.org)
pip install -r requirements.txt
python -m src.common.device        # writes configs/hw.yaml
python -m pytest -q tests          # 30 passed
```

Put the images in `data/raw/`, then:

```bash
python -m src.prepare_images       # data/images, data/images_1600, data/meta_raw.csv
python -m src.gdino_infer --resume # data/preds/gdino_raw/
python -m src.audit                # review sheets -> write data/exclude.txt
python -m src.make_splits          # data/meta.csv
python -m src.run_e1               # needs data/annotations/{val,test}_gt.json
```

To evaluate any detector against the test ground truth:

```bash
python -m src.eval_det --gt data/annotations/test_gt.json --pred-dir data/preds/gdino_raw --thr 0.25
python -m src.eval_det --gt data/annotations/test_gt.json --pred-dir data/preds/yolov8n --no-filter
```

Step-by-step instructions are in `README_RUN.md`.

## Documents

| File | Content |
|---|---|
| `TRAINING_PLAN.md` | Scope, protocol, file formats and work-package status |
| `PROGRESS.md` | Log of what was done, with key numbers |
| `README_RUN.md` | Local run guide |
| `ANNOTATION_GUIDE.md` | Box annotation rules (WP3) |
| `SKU_LABELING_GUIDE.md` | How the SKU labels were built with the click-to-select page (WP7) |

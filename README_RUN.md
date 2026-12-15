# Run guide: data preparation, pseudo-labels, ground truth, E1 and SKU labels (WP0–WP4, WP7)

Run every command from the project root (the folder that holds this file).

## 0. Environment (about 10 minutes)
```bash
# 1) Install PyTorch for your platform first (for CUDA, pick the command at https://pytorch.org)
# 2) Other dependencies
pip install -r requirements.txt
# 3) Detect the device and write configs/hw.yaml
python -m src.common.device
python -m pytest -q tests          # all tests should pass
```
The first Grounding DINO run downloads about 700 MB of weights from HuggingFace.

## 1. Data
Download `COMS4995/Data/standardized_images-*.zip` from Drive, unzip it, and put all `img_*.JPG` files in `data/raw/` (subfolders are fine).

## 2. A1: orientation, 1600 px copies, EXIF (about 10 minutes)
```bash
python -m src.prepare_images
```
- Output: `data/images/` (full resolution), `data/images_1600/`, `data/meta_raw.csv`.
- Check `results/a1_check.jpg`: if the 5 random photos are upright, continue.
- The last log line prints how many photos lack a time or GPS; it should be close to 0.

## 3. B1: Grounding DINO (start right after A1; no need to wait for A2/A3)
Try 5 photos first and look at the previews:
```bash
python -m src.gdino_infer --limit 5
```
Open `results/b1_preview/` and check that the green boxes sit on products (preview threshold 0.2). Then run everything:
```bash
python -m src.gdino_infer --resume
```
- Output: `data/preds/gdino_raw/<stem>.json`; log in `logs/gdino_raw.log`.
- You can stop with Ctrl-C at any time and continue with `--resume`.
- Each photo = 1 full-image pass + 9 tile passes. Measured: about 7 s/photo on a MacBook GPU (MPS); 50–85 s/photo on a 4-core CPU.
- On out-of-memory the script falls back to one tile at a time; if that is not enough add `--batch 1`, then `--no-fp16`.
- On a Mac (MPS) the script sets `PYTORCH_ENABLE_MPS_FALLBACK=1` itself.

## 4. A2: audit (in parallel with B1)
```bash
python -m src.audit
```
- Open `results/audit_contact_sheet*.jpg`: **each row is one shelf segment**; red frames mark flagged photos (duplicate, blurred, too dark or too bright). The suggested list is in `data/exclude_suggested.txt`.
- 👤 **Manual step**: create `data/exclude.txt` with one stem per line (e.g. `img_00029`); text after `#` is a comment. Remove by content:
  - scenery, parking lots, store signs, restaurant banners
  - live seafood tanks and loose meat (not SKU products)
  - flagged photos that really are bad (not every `blur` suggestion has to go)

## 5. A3: split
```bash
python -m src.make_splits                 # default --mode block
```
- **block mode (default)**: every large store (≥ 40 photos) is cut by time into three contiguous blocks train → val → test. Each cut is placed on a shelf-segment boundary, at the largest time gap near the target ratio; small stores and photos without a time go to train. Each store has only 2 boundaries, so neighbouring shots rarely land in different splits.
- **session mode**: `python -m src.make_splits --mode session --seg-gap-s 20` assigns shelf segments at random. With continuous shooting this creates many boundaries inside a store.
- Optional `data/ood.txt`: photos listed there get `split=ood` and are not split (we hold out store04 this way). Photos in `data/exclude.txt` get `split=excluded`.
- Check `results/sessions.md`: the end lists train/val/test counts per store and the number of boundaries inside stores.
- 👤 Optional: name the stores in `data/store_names.csv` and run again:
  ```
  store,name
  store05,99 Ranch
  ```

## 6. WP3: annotation packs (about 1 minute)
```bash
python -m src.export_for_annotation
```
- Takes 8 val and 28 test photos (at least 1 per shelf segment, spread evenly in time within a segment), **chosen by time only, without looking at the detections**.
- Pre-labels = raw GDINO boxes + B2 filter at threshold 0.15 (`annotation_prelabel_thr` in `configs/gdino.yaml`).
- Output `annotation_pack/`: `val/`, `test_A/`, `test_B/`, `test_C/`. Each pack has `images/` (1600 px copies), `prelabels_<pack>.json` (for CVAT import) and `preview/` (pre-labels drawn on the photos); `selection.csv` lists the chosen photos.
- Test is split into 3 packs balanced by pre-label count, one per annotator.
- Labeling rules and CVAT import/export: `ANNOTATION_GUIDE.md`. Afterwards merge with `src.merge_coco` and check with `src.check_gt`.

## 7. WP4: threshold selection + E1 (about 15 s, CPU is enough)
Needs `data/annotations/{val,test}_gt.json` (merged WP3 output) and `data/preds/gdino_raw/`.
```bash
python -m src.run_e1            # sweep thresholds on val -> lock pseudo_thr / max_area_frac in configs/gdino.yaml -> E1 on test
python -m src.eval_det --gt data/annotations/test_gt.json --pred-dir data/preds/gdino_raw --thr 0.25   # a single evaluation
```
- Metrics: P/R/F1 with greedy matching at IoU 0.5; mAP@0.5 and mAP@0.5:0.95 from pycocotools (maxDets 1000).
- Output `results/e1/`: `E1_report.md`, `val_sweep.csv`, `test_thr.csv`, `test_ablation.csv` (tiled vs full image), `test_per_image.csv`, `pr_curve.png/.csv`, `viz/` (3 best and 3 worst photos; green TP, red FP, yellow FN).
- Once `pseudo_thr` is locked, a rerun refuses to change it; use `--force` only if `val_gt` changed. The WP5 YOLO pseudo-labels read this value.
- Detectors whose output is already filtered (e.g. YOLO): `python -m src.eval_det --gt ... --pred-dir data/preds/yolov8n --no-filter`.

## 8. WP7: crops + SKU candidates (about 10 minutes) + manual SKU labeling
Needs `data/images_1600/`, `data/meta.csv`, `data/preds/gdino_raw/`, `data/annotations/test_gt.json`.
```bash
python -m src.make_crops              # data/crops/{gt,pseudo}/ + data/crops/index.csv
python -m src.propose_sku_clusters    # data/sku_candidates/index.html, gt_by_image.html, sku_tool.html (click-to-select page)
# manual: open sku_tool.html, select the SKUs, export sku_selection.json (SKU_LABELING_GUIDE.md, section 3)
python -m src.build_sku_index --json ~/Downloads/sku_selection.json   # data/sku/ + sku_labels.csv + results/sku_stats.md
```
- Crops are cut from `images_1600` (`--src images` uses the full-resolution photos), long side at most 384 px; boxes in `index.csv` stay in full-resolution pixels.
- GT crops come from the 28 labeled test photos; pseudo-label crops come from the other train/val/test photos at the locked pseudo_thr (0.25).
- Candidates are not clustered globally: they are anchored on groups of GT crops and taken from other photos of **the same store** (`--any-store` removes this limit).

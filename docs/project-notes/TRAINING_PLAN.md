# TRAINING_PLAN.md — Grocery shelf product detection and retrieval (COMS W4995 final project)

This file records the project's scope, protocol, file formats and the status of each work package (WP).
All work packages are finished. Items marked "not done" were cut for time and should not be implemented.

---

## 1. Status

| WP | Status | Key results / differences from the original plan |
|---|---|---|
| WP0 Shared code | ✅ Done | `src/common/{io,boxes,device,postprocess}.py`; `python -m pytest -q tests` should pass |
| WP1 Data preparation | ✅ Done | 576 photos. Split with `make_splits --mode block` (contiguous time blocks per store): train 299 / val 64 / test 61. store04 is held out as OOD (`split=ood`). Removed photos are listed in `data/exclude.txt` |
| WP2 Grounding DINO pseudo-labels | ✅ Done | Prompt `product . package . bottle . box . bag . jar . can .`; **3×3 tiles** + full image; raw score threshold 0.08. Every box has a `source` (tile/full), so there is **no separate `gdino_full/` folder**: full-image-only results come from `filter_boxes(..., cfg={"use_sources": ["full"]}, sources=...)`. B2 has an extra group-box suppression step (`boxes.group_suppress_mask`) |
| WP3 Human ground truth | ✅ Done | Pre-label threshold 0.15; labeled on the 1600 px copies and mapped back to full resolution by `merge_coco.py`. val 8 images / 375 boxes, test 28 images / 969 boxes. Time estimated at 30 min per pack (`results/annotation_time.txt`) |
| WP4 E1 | ✅ Done | **pseudo_thr = 0.25 and max_area_frac = 0.30, locked** (`configs/gdino.yaml`). Test @0.25: P 0.721 / R 0.470 / F1 0.569; full image only: F1 0.687 at 0.8 s/photo (tiled: 6.9 s/photo). Results in `results/e1/` |
| WP5 YOLO distillation | ✅ Done | YOLOv8n only, pseudo-labels at 0.25; conf 0.52 (chosen on val, `configs/yolo.yaml`). Test: P 0.818 / R 0.430 / F1 0.564 / AP50 0.593 (`results/E2.json`) |
| WP6 Speed benchmark | ✅ Done | T4, batch 1, FP32, 50 photos: YOLOv8n 606 ms, GDINO full image 1050 ms, tiled 6299 ms (`results/E2_speed.json`) |
| WP7 Crops + SKU labels | ✅ Done | **20 usable SKUs, 87 crops, 35 (query, target) pairs**, 30 min of labeling. Files on Drive `COMS4995/WP7/`: `crops.zip` (WP8 must use this copy so crop ids match), `sku_labels.csv`, `sku_stats.md`, `sku.zip`, `sku_selection_v2.json` |
| WP8 E5 | ✅ Done | Hit@1: CLIP 71.4%, DINOv2-S 88.6%, DINOv2-B 77.1% (`results/E5.json`) |
| WP9 E8 | ✅ Done | DINOv2-S; Hit@1: GT boxes 88.6%, YOLOv8n 65.7%, GDINO tiled 60.0%; CPU latency 0.78 s vs 20.7 s (`results/E8.json`, `results/e8_live/`) |
| WP10 E6 | ❌ Not done | |
| WP11 Summary and figures | ✅ Done | `python -m src.summarize` → `results/summary.md` + `results/figures/` (300 dpi, people blurred) |

### Not done (cut for time)
- YOLOv8s (E2 uses v8n only)
- Pseudo-label threshold ablation (training another model on 0.15 pseudo-labels)
- Self-training
- Tiled YOLO training (YOLO is trained on the full `images_1600` photos)
- E4 (sliding-window retrieval without cropping)
- E6 / WP10 (DINOv2 fine-tuning)
- E3, E7, text queries

### Points the report must state
1. Large val/test gap: val picks 0.25, but 0.15 is best on test (F1 0.682 vs 0.569). Val has 8 photos from 3 shelf segments, mostly bottles and milk cartons with high GDINO scores; test has 14 segments with noodle bags, seafood trays and toys that score lower. **The threshold is not changed because of this**; 0.15 is reported only as an oracle number.
2. 3×3 tiling does not pay off: the full image alone has higher F1 and mAP and is about 9× faster.
3. (WP7) Each SKU has only 2 photos: queries come from a neighbouring photo of the same shelf, so E5 measures re-finding a product on the same shelf from another viewpoint, not cross-store retrieval. Instances in the target photo were selected by hand; missed ones were found with the DINOv2 similarity list and confirmed by hand (27 crops).

---

## 2. Scope

**Objective 1 — Label-free shelf detection.**
Grounding DINO (zero-shot teacher) → pseudo-labels → distilled into a single-class YOLOv8 detector; teacher and student are compared on a human-corrected test subset for accuracy and speed.

**Objective 2 — Fine-grained product retrieval and end-to-end localization.**
Frozen CLIP and DINOv2 features are compared for retrieval; the best detector and the best features are then evaluated end to end.

| ID | Experiment |
|---|---|
| E1 | Grounding DINO P/R/mAP across box thresholds; tiling ablation |
| E2 | Grounding DINO vs YOLOv8n, accuracy and speed |
| E5 | Frozen-feature retrieval: CLIP ViT-B/32 vs DINOv2-S/14 vs DINOv2-B/14 |
| E8 | End to end: detector + best features |

**Principles**
- Intermediate results (converted images, boxes, crops, features) are cached on disk and skipped if they exist, unless `--force` is given.
- Fixed random seed `42`. Every threshold is chosen on val and locked **before** evaluating on test. Nothing is tuned on test.
- Files in `data/raw/` are never deleted or overwritten.

---

## 3. Environment

- `src/common/device.py` picks `cuda` → `mps` → `cpu` and writes `configs/hw.yaml`. On MPS it sets `PYTORCH_ENABLE_MPS_FALLBACK=1`.

| Tier | Condition | YOLO imgsz | YOLO batch |
|---|---|---|---|
| high | CUDA ≥ 8 GB | 1024 | -1 (auto) |
| mid | CUDA 4–8 GB or MPS | 640 | 8 |
| low | CPU | 640 | 4 |

- Dependencies are in `requirements.txt` (PyTorch is installed separately for each platform).

Directory layout:
```
configs/            hw.yaml, gdino.yaml, yolo.yaml
data/
  raw/              standardized JPGs (read only)
  images/           full-resolution JPGs, orientation fixed
  images_1600/      copies with a 1600 px long side
  meta.csv          per-photo metadata + split
  preds/            detector outputs, one json per photo
  annotations/      human-corrected COCO json (val_gt.json, test_gt.json)
  yolo/             YOLO dataset
  crops/            product crops
  sku/              SKU labels (one folder per SKU)
  features/         cached features
src/
results/            one json / report per experiment + figures
runs/               ultralytics training output
```

---

## 4. Pipeline

### A. Data preparation (WP1)
- **A1** `src/prepare_images.py`: fixes EXIF orientation, writes `data/images/` and `data/images_1600/`, and reads time, GPS, camera and size into `data/meta_raw.csv`.
- **A2** `src/audit.py`: flags blurred, dark, bright and duplicate photos in a contact sheet; a person writes the photos to remove into `data/exclude.txt`.
- **A3** `src/make_splits.py`: groups photos into sessions (shelf segments) and splits them. Default `--mode block`: every large store is cut into contiguous train → val → test time blocks (target 70/10/20) on session boundaries; small stores and photos without a time go to train. Photos listed in `data/ood.txt` get `split=ood`.

### B. Grounding DINO pseudo-labels (WP2–WP4)
- **B1** `src/gdino_infer.py`: `IDEA-Research/grounding-dino-tiny`, 3×3 tiles (20% overlap) + full image, raw box threshold 0.08 and text threshold 0.2, all classes merged into one class `product`. Output: `data/preds/gdino_raw/<stem>.json`.
- **B2** `filter_boxes` in `src/common/postprocess.py` (reused everywhere):
  1. score ≥ `box_thr`
  2. drop boxes smaller than 0.05% of the image
  3. drop boxes larger than 30% of the image (whole shelves)
  4. drop boxes with aspect ratio > 8 or < 1/8 (price strips, shelf edges)
  5. class-agnostic NMS at IoU 0.5
  6. group-box suppression: a box that contains ≥ 2 smaller boxes is dropped; a box that contains exactly one drops the inner box if the inner box scores lower
  7. at most 500 boxes per photo
- **B3** `src/export_for_annotation.py`, `src/merge_coco.py`, `src/check_gt.py`: 8 val and 28 test photos (every session covered, chosen by time only), pre-labeled at 0.15 and corrected in CVAT. Rules in `ANNOTATION_GUIDE.md`.
- **B4** Threshold selection on val only (`src/run_e1.py`): the best F1 gives `pseudo_thr`, locked in `configs/gdino.yaml`.
- **B5** E1 on test (`src/eval_det.py`, `src/run_e1.py`): P/R/F1 at IoU 0.5 with greedy matching; mAP@0.5 and mAP@0.5:0.95 with pycocotools; PR curve; tiled vs full-image ablation.

### C. YOLO distillation (WP5–WP6)
- `src/build_yolo_dataset.py`: train = pseudo-labels of the train split, val = pseudo-labels of the val split; test is never in the YOLO dataset.
- YOLOv8n is trained on `images_1600`, `epochs=80 patience=20 seed=42 close_mosaic=10`, `max_det=500` at prediction.
- E2: the conf threshold is chosen on `val_gt` by F1, then YOLOv8n is evaluated on `test_gt` with `eval_det.py --no-filter`.
- Speed (`src/benchmark_speed.py`): same machine, batch 1, 10 warm-up runs, mean latency over 50 test photos including pre- and post-processing; parameter count and weight size.

### D. SKU labels and frozen-feature retrieval (WP7–WP8)
- **D1** `src/make_crops.py`: GT crops from every `test_gt` box, pseudo-label crops (at `pseudo_thr`) from all other photos as query candidates; 5% margin; crops with a short side < 32 px are skipped.
- **D2** `src/propose_sku_clusters.py` + `src/sku_tool.py` + `src/build_sku_index.py`: candidates are anchored on GT crops and taken from other photos of the same store (global clustering did not work: the same product in two photos scored 0.6–0.8, different look-alike products 0.80–0.88). A person selects every SKU in a click-to-select page; `build_sku_index` writes `data/sku_labels.csv` and checks every SKU. Rules in `SKU_LABELING_GUIDE.md`:
  - same product, flavour and size = one SKU;
  - every instance of the SKU in a target photo must be labeled (an unlabeled copy would count as a wrong answer);
  - every SKU needs one instance in a test GT photo and one instance in **another** photo (the query).
- **D3** Retrieval protocol (`src/eval_retrieval.py`): a query is a crop of SKU s from photo A; the target is a test GT photo B ≠ A that contains s; the gallery is **all** GT crops in B. Metrics: Hit@1, Hit@5 and mAP.
- **D4** E5 (`src/extract_features.py`): CLIP `ViT-B-32` / `openai`, DINOv2 small and base (CLS token); crops are padded to a square before resizing; features are L2-normalized and compared by cosine similarity.

### E. End to end (WP9)
`src/eval_e2e.py`: detect on the target photo → crop → DINOv2-S features → rank. A hit is a top-K box with IoU ≥ 0.5 to any GT box of SKU s. GT boxes (E5) give the upper bound. End-to-end latency per pair is recorded.

### F. Summary (WP11)
`src/summarize.py` reads every result and writes `results/summary.md` and `results/figures/`; `src/blur_people.py` blurs people (COCO YOLOv8n `person` class + Gaussian blur).

---

## 5. File formats (work packages exchange data only through these files)

| File | Producer | Format |
|---|---|---|
| `data/meta_raw.csv` | WP1 | `stem,file,width,height,datetime,lat,lon,camera` |
| `data/meta.csv` | WP1 | the fields above + `session,store,split,keep` (split ∈ train/val/test/ood/excluded; keep ∈ 0/1) |
| `data/preds/<detector>/<stem>.json` | WP2, WP5 | `{"stem":str,"width":int,"height":int,"boxes":[[x1,y1,x2,y2],...],"scores":[...],"time_s":float}`; **full-resolution pixel coordinates**, xyxy. `<detector>` is e.g. `gdino_raw` (low-threshold raw output) or `yolov8n` |
| `data/annotations/{val,test}_gt.json` | WP3 (human) | COCO; `images[].file_name = "<stem>.jpg"` with full-resolution width and height; one category `{"id":1,"name":"product"}`; bbox in xywh full-resolution pixels |
| `configs/gdino.yaml` | WP4 | `prompt, box_thr, text_thr, tile, nms_iou, pseudo_thr (locked)` |
| `data/crops/index.csv` | WP7 | `crop_id,file,stem,split,source(gt/pseudo),x1,y1,x2,y2`; crop_id = `<stem>__<source>__<idx>` |
| `data/sku_labels.csv` | WP7 (human + script) | `crop_id,sku,brand` (brand may be empty) |
| `data/features/<model>/feats.npy` + `ids.txt` | WP8 | N×D float32, L2-normalized; `ids.txt` has one crop_id per line in row order |
| `results/<EXP>.json` | each WP | `{"exp":"E2","config":{...},"metrics":{...},"device":"...","timestamp":"..."}` |

Shared code lives in `src/common/`: `io.py` (reads and writes the formats above), `boxes.py` (IoU, NMS, coordinate conversion), `device.py`, `postprocess.py`. Every WP imports these instead of writing its own.

`data/` and `runs/` are not in git (`.gitignore`); large files are shared through Drive. `configs/` and `results/` are committed.

---

## 6. Work packages and dependencies

```
WP0 shared code ─┬─> WP1 data ──> WP2 GDINO pseudo-labels ──> WP3 human GT
                 │                                               │
                 │   detection: WP4 E1 + lock threshold ──> WP5 YOLO ──> WP6 speed
                 │                                               │
                 │   retrieval: WP7 crops + SKU labels ──> WP8 E5 ──> WP9 E8
                 │                                                       │
                 └──────────────────────────────────────────────> WP11 summary
```

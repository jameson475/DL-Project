# PROGRESS

## 2026-12-03 — WP0 / WP1 / WP2 code (Claude, cloud session)
- WP0: `src/common/{boxes,io,device,postprocess}.py`, `tests/test_common.py` (6 passed). `python -m src.common.device` writes `configs/hw.yaml`.
- WP1: `src/prepare_images.py` (A1), `src/audit.py` (A2), `src/sessions.py` + `src/make_splits.py` (A3).
- WP2: `src/gdino_infer.py` (B1). Tested on 33 pilot images (CPU): A1→A3 run end to end; GDINO 3x3+full = 50–85 s/img on 4-core CPU; batch=3 vs batch=1 identical (387 vs 388 raw boxes, 47 vs 47 after filtering).
- Deviations from TRAINING_PLAN (from the pilot; TRAINING_STRATEGY.md was removed on 12/7, see git history):
  - sessions: split unit = shelf segment (gap > 90 s); store = gap > 20 min or GPS > 100 m. GPS not used inside a store (54 m noise within 2 s).
  - B1: tile 3x3 (+full), prompt adds `package`, raw_thr 0.08, phrases use text_thr 0.2.
  - B2: + box-in-box suppression (`contained_mask`).
  - no separate `gdino_full` run: every box has `source` (tile/full); no-tiling ablation = `filter_boxes(..., cfg={"use_sources": ["full"]}, sources=...)`. Per-image `time_full_s` / `time_tiles_s` are recorded for the speed ablation.
- Known issue: close-up shots (large products) get fragmented by 3x3 tiles and can contain big false boxes (glass doors). To be handled by sweeping max_area_frac / thresholds on val_gt.

## 2026-12-04 — review of the local WP0–2 run (Claude, cloud session)
Inputs: Drive `COMS4995/WP0-2/` (RUN_LOG.md, meta.csv, sessions.md, exclude.txt, ood.txt, gdino_raw.zip).
- Run OK: 576 images, GDINO 576/576 on MPS, 7.0 s/img (0.8 s full + 6.2 s for 9 tiles), 0 images without boxes.
- **Bug fixed in B2 post-processing** (`boxes.contained_mask` -> `boxes.group_suppress_mask`): v1 dropped every box lying inside a
  larger box, regardless of score. Large low-score "group" boxes (a whole shelf bay or row) therefore deleted the real products
  inside them: -31% boxes at thr 0.20 and counts were non-monotonic in the threshold (0.15: 43.9 < 0.20: 44.5).
  v2 drops the *group* box when it contains >= 2 smaller boxes, and drops an inner box only when it is the single child of a
  box that scores at least as high. Mean boxes/img on train+val+test (n=424):
  | thr | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 |
  |---|---|---|---|---|---|
  | v1 (old) | 37.5 | 43.9 | 44.5 | 38.7 | — |
  | no suppression | 143.3 | 91.5 | 64.5 | 46.1 | — |
  | **v2 (new)** | 104.7 | 74.8 | 57.4 | 43.3 | 31.1 |
  Raw predictions are unaffected: no need to re-run GDINO. Tests: 7 passed (new monotonicity test).
- **Split**: the local run used `--seg-gap-s 20` (session mode) to reach 70/10/20. That gives 15 train/val/test boundaries
  inside stores (21–176 s apart, i.e. neighbouring shots of the same aisle), val = one 47-image segment of store05 only,
  test = 70/84 from store05. New default `--mode block` (contiguous time blocks per store): 4 boundaries,
  train 299 (71%) / val 64 (15%, store05 53 + store09 11) / test 61 (14%, store05 47 + store09 14).
  `--mode session --seg-gap-s 20` reproduces the local meta.csv exactly (576/576).
- Merged the local agent's two make_splits changes (ood.txt -> split=ood; excluded images -> split=excluded).
- Data note: stores span two regions (San Jose area: store00–03, 08, 09; LA area: store04–07)
  and two phones (iPhone 13 Pro Max 446, iPhone 16 Pro 126). The proposal says "LA stores" — update the wording.

## 2026-12-04 — WP3 tools (Claude, cloud session)
- Split switched to `--mode block` (user approved). Checked meta.csv: 576 rows, only `split` changed vs the local run,
  excluded/ood match the lists, 4 in-store boundaries, all at real scene changes (noodles→frozen squid, beer pallet→fish
  counter, wine→cereal, crackers→backpacks; 24–116 s gaps). store09 test contains some non-grocery shelves (backpacks): kept.
- `src/export_for_annotation.py`: val 8 / test 28 picked by time only (every session ≥ 1, evenly spaced inside a
  session) -> no selection bias from the detector. Pre-labels at thr 0.15 with B2 v2 filter on images_1600, COCO 1.0
  for CVAT. test split into test_A/B/C balanced by pre-label count.
  On the real data: val 8 imgs (sessions 3/3, 74 boxes/img); test 28 imgs (sessions 14/14; 10/9/9 imgs, ~400 boxes each).
- `src/merge_coco.py`: CVAT zips -> §11 GT (scaled back to original px, ids renumbered, refuses wrong split / duplicates /
  rotated boxes). `src/check_gt.py`: format + bounds + near-duplicates + kept/deleted/added vs pre-labels -> results/gt_check.md.
- `ANNOTATION_GUIDE.md`: rules + CVAT steps. Tests: 10 passed (simulated CVAT export round trip).
- Deviation from TRAINING_PLAN B3: pre-label thr 0.15 instead of 0.25 (the old 0.25 numbers were with the buggy v1 filter;
  at 0.15 annotators mostly delete, which is faster than drawing). Annotation done on 1600 px copies, not originals.
- Fix: prepare_images kept the original EXIF Orientation tag on images it had already rotated, so EXIF-aware viewers
  would rotate them twice. Now reset to 1. Does not affect GDINO (reads pixels only) or images_1600 (saved without EXIF).

## 2026-12-06 — WP3 merged, WP4 / E1 (Claude, cloud session)
- WP3: test_A/B/C merged -> test_gt.json 28 imgs / 969 boxes; val_gt.json 8 / 375. check_gt OK (no errors).
  Annotators changed the pre-labels a lot on test (pre-label precision 0.62, recall 0.76) and less on val (0.57 / 0.90).
- `src/eval_det.py` (P/R/F1 greedy IoU 0.5 + pycocotools mAP, maxDets 1000), `src/run_e1.py` (B4 + B5), tests 12 passed.
- B4 (val): best F1 at box_thr 0.25, max_area_frac 0.30 (F1 0.795; 0.20 gives 0.782) -> **pseudo_thr 0.25 LOCKED**.
  max_area 0.15 vs 0.30 makes almost no difference (0 test GT boxes exceed 30% of the image).
- B5 (test, 28 imgs): at the locked 0.25: P 0.721 R 0.470 F1 0.569. Test-best would be 0.15 (F1 0.682) -> large
  val/test gap. Cause: val = 8 images / 3 sessions of bottles and cartons that GDINO scores high (val recall 0.90 -> 0.84
  from 0.15 to 0.25), test = 14 sessions incl. noodle bags, seafood trays, toys with lower scores (recall 0.76 -> 0.47).
  Same stores (store05/09) in both, so it is a content gap, not a store gap. Not re-tuned on test (protocol).
- Tiled (3x3 + full) vs full image only, each with its own val threshold: test F1 0.569 vs 0.687, mAP@0.5 (all boxes
  >= 0.10) 0.558 vs 0.603, 6.9 vs 0.8 s/img. Tiling does not pay off on this GT; it adds fragments and group boxes.
- Tried: counting low-score boxes as children for group suppression (`group_support_thr`) -> worse on val and test, reverted.

## 2026-12-07 — WP7 code (Claude, cloud session)
- `src/make_crops.py` (D1): GT crops from test_gt (28 imgs), pseudo crops at the locked pseudo_thr 0.25 from all other
  train/val/test photos; 5% margin, short side < 32 px (in the 1600 px copy) skipped, long side capped at 384 px.
  Crops are cut from images_1600 (boxes in index.csv stay in original pixels).
- `src/propose_sku_clusters.py` (D2): DINOv2-S CLS features (pad to square, 224 px) cached in
  data/sku_candidates/_feats/. Global agglomerative clustering (the plan) was tried first on the 36 local images and
  kept 0 clusters at distance 0.25: cross-photo similarity of the same product (~0.6–0.8) overlaps with different
  products of a similar package style (top cross-photo pairs at 0.80–0.88 were all different products).
  Replaced by GT-anchored candidates: GT crops grouped at cosine distance 0.15, then the 40 nearest crops from other
  photos of the same store. index.html + gt_by_image.html for browsing.
- `src/build_sku_index.py`: data/sku/<brand>__<product>/ folders -> data/sku_labels.csv; usability check (target in a
  test GT image + query from another photo), duplicate check, list of possibly missed instances in target images.
- `SKU_LABELING_GUIDE.md`. Tests: 16 passed. Not yet run on the full data (needs images_1600 of all photos).
- Note for E5: DINOv2-S CLS does not separate look-alike snack bags well; expect brand/flavour confusions.

## 2026-12-07 — WP7 SKU labels done (Jie + Claude)
- Click tool `src/sku_tool.py` (data/sku_candidates/sku_tool.html) + `build_sku_index --json`; tests 18 passed.
- Jie labeled 20 SKUs in the click tool, **30 min**. Checks (Claude): crop ids identical to the local crops
  (pixel-identical GT crops), 0 errors, 20/20 usable.
- Rule 3 (every instance in the target image): the first export had 60 crops. Claude reviewed the
  "possibly missed" list at full size and proposed 27 more GT crops of the same products in the target images (12 SKUs);
  Jie checked them on a contact sheet and accepted all. Rejected: different flavour/product (e.g. sua gt_13 is squid
  floss, not pork floss; kadina cream-corn vs original kept apart). Left out as unsure: 99ranch nut gt_25,
  99ranch orange gt_2, mana gt_21.
- Final: **20 SKUs, 87 crops, 35 (query, target) pairs**. Drive `COMS4995/WP7/` (v2 = `v2_rule3_fixed/`):
  sku_labels.csv, sku_stats.md, sku.zip, sku_selection_v2.json, crops.zip.
- Caveats for the report: (1) every SKU has exactly 2 photos: queries come from the neighbouring photo of the same
  shelf (candidates are same-store), so E5 measures re-finding a product from another view of the same shelf, not
  cross-store retrieval; (2) popmart__popmart = plain Pop Mart boxes whose series cannot be told apart in the crops
  (kept as one SKU); (3) doritos query img_00556__pseudo__21 shows no flavour text; (4) brand column: black / green /
  yellow are colour placeholders, not brands.

  ## 2026-12-07 — WP8 / E5 completed (Victoria Nian)
- Added frozen feature extraction and retrieval evaluation for CLIP ViT-B/32, DINOv2-S/14, and DINOv2-B/14. Used the WP7 v2 SKU labels and evaluated all three models on the same 35 query–target pairs across 7 shelf photos.
- Ran all three encoders on CPU and extracted features for 337 crops. Corrected the CLIP QuickGELU configuration to match the OpenAI checkpoint and reran the evaluation.
- Final E5 results (Hit@1 / Hit@5 / mAP): CLIP 71.4% / 97.1% / 77.8%; DINOv2-S 88.6% / 97.1% / 87.5%; DINOv2-B 77.1% / 97.1% / 83.8%. DINOv2-S ranked the correct product first in 31 of 35 pairs.
- Saved the final metrics in `results/E5.json`. See [E5 report](results/e5/E5_report.md) for the evaluation protocol and reproduction commands.
- WP9 / E8 accuracy comparison completed on 35 query–target pairs using DINOv2-S. Hit@1 / Hit@5: GT boxes 88.6% / 97.1%; YOLOv8n 65.7% / 80.0%; Grounding DINO 60.0% / 77.1%. Results are in `results/E8.json`. The comparison used cached detections;
- Live CPU benchmarking completed on 35 query–target pairs. Mean end-to-end latency was 0.784 s for YOLOv8n + DINOv2-S and 20.703 s for tiled + full-image Grounding DINO + DINOv2-S. Query embeddings were precomputed for both pipelines. Results are in results/e8_live/E8.json.

## 2026-12-07 — WP11 summary and figures (Jie + Claude)
- Branch `wp11` = main + `wp5&6` (E2, E2_speed) + `victoria/wp8-wp9` (E5, E8); merged without conflicts.
- `src/summarize.py` -> results/summary.md (overview, E1, E2 + speed, E5, E8, human cost; missing inputs are shown as
  "not available") and results/figures/ (300 dpi): fig1 E1 PR curve, fig2 E2 speed vs AP50 (log latency, T4),
  fig3 E5 bars, fig4 E8 bars, fig5 E8 examples. Colours follow the model in every figure.
- `src/blur_people.py`: stock COCO YOLOv8n `person` + Gaussian blur; checked on a street photo (4 people blurred);
  0 people found in the E8 examples. Tests: 30 passed.
- Points for the report, from reading the results together:
  - E2 AP floors differ (YOLO 0.001, teacher 0.10), so AP50 0.593 vs 0.603 may favour YOLO; compare P/R/F1.
  - E8: detection is the larger loss (Hit@1 88.6% with GT boxes -> 65.7% YOLOv8n / 60.0% GDINO tiled).
  - E8 uses GDINO tiled @ 0.25 (the pseudo-label setting), not the better full-image setting; E8 latency is CPU,
    E2 latency is T4: not comparable across tables.
  - E8 retrieval encoder (DINOv2-S) was chosen after E5 on test: exploratory.
  - Not pushed by WP8: results/e5_confusions/ (failure examples) -> fig6 is skipped. All 5 E8 examples come from the
    same shelf photo (img_00536).

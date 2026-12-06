# E1 — Grounding DINO (teacher) on the human-corrected GT

val 8 images / 375 boxes (threshold selection only); test 28 images / 969 boxes (reported). Matching: IoU 0.5, greedy in score order; mAP with pycocotools (maxDets 1000). Predictions: `data/preds/gdino_raw` + B2 filter.

## B4 — threshold chosen on val

**Locked: pseudo_thr = 0.25, max_area_frac = 0.3** (best val F1 = 0.795, tiled). No-tiling ablation: best val thr 0.15, max_area 0.3.

Val sweep (3x3 tiles + full image):

| box_thr | max_area | P | R | F1 | mAP@0.5 | mAP@.5:.95 | boxes/img |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.15 | 0.378 | 0.811 | **0.516** | 0.681 | 0.638 | 100.5 |
| 0.125 | 0.15 | 0.479 | 0.864 | **0.617** | 0.733 | 0.679 | 84.5 |
| 0.15 | 0.15 | 0.571 | 0.896 | **0.698** | 0.766 | 0.709 | 73.5 |
| 0.175 | 0.15 | 0.631 | 0.893 | **0.740** | 0.774 | 0.705 | 66.4 |
| 0.2 | 0.15 | 0.690 | 0.896 | **0.780** | 0.785 | 0.697 | 60.9 |
| 0.25 | 0.15 | 0.754 | 0.835 | **0.792** | 0.741 | 0.652 | 51.9 |
| 0.3 | 0.15 | 0.819 | 0.733 | **0.774** | 0.665 | 0.587 | 42.0 |
| 0.1 | 0.3 | 0.379 | 0.813 | **0.517** | 0.683 | 0.638 | 100.5 |
| 0.125 | 0.3 | 0.481 | 0.867 | **0.619** | 0.734 | 0.679 | 84.5 |
| 0.15 | 0.3 | 0.574 | 0.901 | **0.701** | 0.774 | 0.713 | 73.6 |
| 0.175 | 0.3 | 0.632 | 0.899 | **0.742** | 0.776 | 0.708 | 66.6 |
| 0.2 | 0.3 | 0.691 | 0.901 | **0.782** | 0.794 | 0.701 | 61.1 |
| 0.25 | 0.3 | 0.755 | 0.840 | **0.795** | 0.749 | 0.657 | 52.1 |
| 0.3 | 0.3 | 0.820 | 0.739 | **0.777** | 0.665 | 0.588 | 42.2 |

## B5 — test, every threshold (max_area_frac locked)

| box_thr | max_area | P | R | F1 | mAP@0.5 | mAP@.5:.95 | boxes/img |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.3 | 0.402 | 0.756 | **0.525** | 0.558 | 0.462 | 65.1 |
| 0.125 | 0.3 | 0.517 | 0.782 | **0.622** | 0.592 | 0.493 | 52.4 |
| 0.15 | 0.3 | 0.615 | 0.765 | **0.682** | 0.590 | 0.502 | 43.0 |
| 0.175 | 0.3 | 0.653 | 0.690 | **0.671** | 0.547 | 0.458 | 36.6 |
| 0.2 | 0.3 | 0.676 | 0.620 | **0.647** | 0.499 | 0.413 | 31.8 |
| 0.25 | 0.3 | 0.721 | 0.470 | **0.569** | 0.387 | 0.324 | 22.5 | ← locked
| 0.3 | 0.3 | 0.769 | 0.333 | **0.465** | 0.287 | 0.236 | 15.0 |

Note: mAP is computed on the boxes left after the threshold, so it is truncated at high thresholds; the comparable teacher mAP is the one at the lowest threshold (ablation table, `mAP @ min thr`).

## Tiled vs full image (each with its own val-chosen threshold)

| setting | thr | P | R | F1 | mAP@0.5 | mAP@.5:.95 | mAP@0.5 @ min thr | mAP@.5:.95 @ min thr | boxes/img | s/img (Mac MPS, WP2 run) |
|---|---|---|---|---|---|---|---|---|---|---|
| tiled | 0.25 | 0.721 | 0.470 | **0.569** | 0.387 | 0.324 | 0.558 | 0.462 | 22.5 | 6.87 |
| full | 0.15 | 0.741 | 0.640 | **0.687** | 0.534 | 0.436 | 0.603 | 0.482 | 29.9 | 0.76 |

Speed is the per-image time recorded during the WP2 run (same machine for both rows); WP6 re-measures it properly.

## Recall ceiling of the B2 filter (test GT)

Of 969 GT boxes, 0 are larger than max_area_frac 0.3, 2 are smaller than 0.05% of the image and 2 have aspect > 8 (e.g. egg cartons seen edge-on). The filter can never output these, so they cap recall.

![PR curve](pr_curve.png)

## Per image (test, locked setting) — sorted by F1

| image | GT | pred | TP | P | R | F1 |
|---|---|---|---|---|---|---|
| img_00115 | 29 | 13 | 0 | 0.00 | 0.00 | 0.00 |
| img_00528 | 22 | 9 | 2 | 0.22 | 0.09 | 0.13 |
| img_00531 | 11 | 10 | 2 | 0.20 | 0.18 | 0.19 |
| img_00566 | 43 | 17 | 7 | 0.41 | 0.16 | 0.23 |
| img_00564 | 65 | 15 | 11 | 0.73 | 0.17 | 0.28 |
| img_00568 | 32 | 15 | 7 | 0.47 | 0.22 | 0.30 |
| img_00571 | 12 | 6 | 3 | 0.50 | 0.25 | 0.33 |
| img_00560 | 10 | 11 | 4 | 0.36 | 0.40 | 0.38 |
| img_00117 | 103 | 36 | 30 | 0.83 | 0.29 | 0.43 |
| img_00549 | 20 | 15 | 8 | 0.53 | 0.40 | 0.46 |
| img_00562 | 57 | 23 | 20 | 0.87 | 0.35 | 0.50 |
| img_00533 | 20 | 15 | 9 | 0.60 | 0.45 | 0.51 |
| img_00542 | 77 | 55 | 34 | 0.62 | 0.44 | 0.52 |
| img_00570 | 14 | 9 | 6 | 0.67 | 0.43 | 0.52 |
| img_00121 | 19 | 23 | 11 | 0.48 | 0.58 | 0.52 |
| img_00122 | 38 | 22 | 17 | 0.77 | 0.45 | 0.57 |
| img_00558 | 17 | 12 | 9 | 0.75 | 0.53 | 0.62 |
| img_00126 | 89 | 56 | 50 | 0.89 | 0.56 | 0.69 |
| img_00555 | 19 | 17 | 13 | 0.76 | 0.68 | 0.72 |
| img_00552 | 37 | 26 | 23 | 0.88 | 0.62 | 0.73 |
| img_00573 | 29 | 32 | 23 | 0.72 | 0.79 | 0.75 |
| img_00125 | 29 | 29 | 22 | 0.76 | 0.76 | 0.76 |
| img_00536 | 28 | 38 | 26 | 0.68 | 0.93 | 0.79 |
| img_00545 | 54 | 42 | 39 | 0.93 | 0.72 | 0.81 |
| img_00128 | 19 | 15 | 14 | 0.93 | 0.74 | 0.82 |
| img_00119 | 34 | 28 | 26 | 0.93 | 0.76 | 0.84 |
| img_00539 | 20 | 19 | 17 | 0.89 | 0.85 | 0.87 |
| img_00124 | 22 | 23 | 22 | 0.96 | 1.00 | 0.98 |

Cases: `viz/worst_*.jpg`, `viz/best_*.jpg` (green TP, red FP, yellow FN).

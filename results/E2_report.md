# E2: test detection results

| Model | Conf | P | R | F1 | AP50 | AP50:95 |
|---|---:|---:|---:|---:|---:|---:|
| yolov8n | 0.520 | 0.818 | 0.430 | 0.564 | 0.593 | 0.404 |
| gdino_tiled | 0.250 | 0.721 | 0.470 | 0.569 | 0.558 | 0.462 |
| gdino_full | 0.150 | 0.741 | 0.640 | 0.687 | 0.603 | 0.482 |

AP uses lower score floors (YOLO .001; teacher .10 per WP4). These finite floors truncate the available rankings. P/R/F1 use each val-chosen operating threshold.

Teacher values are recomputed with the shared WP4 evaluation code. Speed is measured separately in WP6.

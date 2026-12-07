# WP8 / E5 — Frozen product retrieval

**Completed:** December 7, 2026  
**Owner:** Victoria Nian

## Work completed

- Integrated the frozen image encoders in `src/extract_features.py` and the retrieval evaluator in `src/eval_retrieval.py`.
- Used the team's WP7 `crops.zip` and corrected `v2_rule3_fixed/sku_labels.csv`. Verified 20 SKUs, 87 labeled crops, and 35 query–target pairs across 7 target shelf photos. The feature cache covered 337 unique crops, including 302 ground-truth gallery crops.
- Ran CLIP ViT-B/32 (OpenAI weights), DINOv2-S/14, and DINOv2-B/14 on CPU. Saved embeddings of 512, 384, and 768 dimensions respectively. Used the CLIP QuickGELU architecture that matches the OpenAI checkpoint, re-extracted its features, and reran E5.
- Evaluated all three models on the same 35 pairs. Exported the aggregate scores, rankings by pair, and examples of incorrect top-ranked matches.

## Evaluation protocol

Each query is a labeled product crop. The candidates are the ground-truth product crops retained by WP7 from a different shelf photo containing that SKU. Each frozen encoder generates L2-normalized embeddings, and the evaluator ranks the candidates by cosine similarity. A candidate with the query SKU counts as relevant. Unlabeled candidates remain in the gallery and are treated as negatives. Hit@1 and Hit@5 indicate whether a relevant crop appears in the first one or five results. mAP is the mean of the average precision scores over the 35 pairs.

## Final results

| Frozen encoder | Hit@1 | Hit@5 | mAP |
|---|---:|---:|---:|
| CLIP ViT-B/32 | 71.4% (25/35) | 97.1% (34/35) | 77.8% |
| DINOv2-S/14 | **88.6% (31/35)** | 97.1% (34/35) | **87.5%** |
| DINOv2-B/14 | 77.1% (27/35) | 97.1% (34/35) | 83.8% |

All three encoders retrieved a correct crop in the top five on 34 of 35 pairs. DINOv2-S/14 put a correct crop first on six more pairs than CLIP and four more than DINOv2-B/14. The experiment measures retrieval across nearby views of the same shelf. The sample covers seven target photos, so the ranking describes this dataset.

## Reproduction and outputs

From the repository root with the WP7 data and project Python environment:

```bash
python -m src.eval_retrieval --check-only
python -m src.extract_features --model clip_b32 --device cpu --batch-size 4
python -m src.extract_features --model dinov2_s --device cpu --batch-size 4
python -m src.extract_features --model dinov2_b --device cpu --batch-size 4
python -m src.eval_retrieval
```

If a CLIP cache predates the QuickGELU correction, add `--force` to the CLIP command once. The run writes:

- `results/E5.json` for aggregate metrics.
- `results/e5_pairs_<model>.json` for individual query–target rankings.
- `results/e5_confusions/<model>/` for examples of incorrect top-ranked matches.
- `data/features/<model>/` for the feature matrix and crop IDs.

## WP9 handoff

DINOv2-S/14 was selected after inspecting these E5 test results, so its use in E8 is recorded as exploratory. The Grounding DINO portion of E8 has completed. The YOLO comparison is waiting for WP5's per-image test predictions. The YOLO confidence threshold has been confirmed as 0.52, selected on the validation set.

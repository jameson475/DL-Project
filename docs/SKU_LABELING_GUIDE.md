# SKU labeling guide (WP7)

E5 and E8 ask: given a small product image (the query), can we find the same product in another shelf photo (the target)?
For this we build a set of **SKUs** by hand: each SKU holds every crop of one product.

**Result: 20 usable SKUs, 87 crops, 35 (query, target) pairs, 30 minutes of labeling** with the click-to-select page below.

---

## 1. Scripts (on a machine with all photos, about 10 minutes)

Needs `data/images_1600/`, `data/meta.csv`, `data/preds/gdino_raw/`, `data/annotations/test_gt.json` (in Drive `COMS4995/WP4/annotations_gt.zip`).

```bash
python -m src.make_crops              # crops -> data/crops/{gt,pseudo}/ and data/crops/index.csv
python -m src.propose_sku_clusters    # candidates -> data/sku_candidates/index.html and the click-to-select page sku_tool.html
                                      # (the first run downloads DINOv2-S, about 90 MB)
```

- **GT crops** (`__gt__`): every box in the 28 labeled test photos; these can be targets.
- **Pseudo-label crops** (`__pseudo__`): GDINO boxes at threshold 0.25 in the other photos; these can be queries.
- Each candidate `c001`, `c002`, ... = a group of identical-looking GT crops (orange frame) + the most similar crops from other photos of the same store, sorted by similarity (the number shown).

> Note: DINOv2 also ranks **different products with similar packaging** very high (various colourful snack bags often score above 0.8).
> Candidates only narrow the search; **every crop has to be checked by eye**.

---

## 2. What counts as one SKU

- **The same product with the same flavour and size** is one SKU.
  - Same brand, different flavour (e.g. spicy and original) = **different** SKUs.
  - Large and small packs of the same product = **different** SKUs.
- The same product seen from another angle, with glare or partly hidden, is still the same SKU.
- Leave out crops that are so hidden or cut off that the flavour cannot be told.

**Prefer**:
- products that appear in two or three different photos;
- brands with several flavours or sizes side by side. These are harder and more useful for analysis; each flavour can be its own SKU.

---

## 3. Click-to-select page

After `python -m src.propose_sku_clusters` there is a `data/sku_candidates/sku_tool.html` (to rebuild only the page without recomputing features: `python -m src.sku_tool`). Open it in a browser.

Each candidate is a card with three rows:
- ① orange frame = target: this product in a labeled test photo;
- ② the most similar crops from other photos, with their similarity. Different products with similar packaging also score high, so check each one;
- ③ "Other products in the target photo": every GT crop in the same test photo.

For each SKU:
1. **Click a crop** to select it (green frame + ✓); click again to deselect. Hovering shows a large preview in the bottom-right corner.
2. Select the crops of this product in ①, in ②, and **all** of them in ③.
   - **Key rule: every instance of the product in the target photo must be selected** (row ③ is there for this). A missed copy would count as a wrong answer at retrieval time and make the results unfair.
3. Type the SKU name and click "Save as SKU".
   - Lower case, no spaces, **two underscores** between brand and product, e.g. `nissin__cup_noodle_seafood`; without a brand, just the product, e.g. `duck_eggs_6pk`.
   - If one product is spread over several candidates, select it in another card and save it under **the same name**; it is merged.
4. Click "Skip" for unwanted candidates; tick "Hide done" at the top to see only open ones.
5. Each SKU needs at least 1 orange target crop + 1 crop from **another photo**; otherwise the page marks it "not usable".
6. A crop can belong to one SKU only: crops already in another SKU are faded and say "in xxx"; saving one again asks whether to move it.

Progress is saved in the browser (it survives closing and reopening the same browser). The top bar shows saved and usable SKUs; the row below lists saved SKUs, and ✕ deletes one.

When done (or partly done), click "**Export sku_selection.json**", then:

```bash
python -m src.build_sku_index --json ~/Downloads/sku_selection.json
```

This builds the `data/sku/<name>/` folders and runs the checks in section 4. You can export and run it as often as you like.
To combine work from several people, use "Import" to load another person's json (SKUs with the same name are merged), then export one combined file.

---

## 4. Checks

`build_sku_index` writes `data/sku_labels.csv` and a report in `results/sku_stats.md`. Look at three things:
1. **usable SKUs**: how many there are.
2. **Not usable**: missing a target (no GT crop) or missing a query (every crop comes from the target photo itself). Add crops or delete the SKU.
3. **Possibly missed instances**: GT crops in the target photo that look like the SKU but are not in it. Check each: if it is the same product, add it in the page (save under the same name) and export again; if not, ignore it.

On an ERROR (e.g. one crop in two SKUs) the script stops; fix it and run again.

---

## 5. Hand-in

Put in Drive `COMS4995/WP7/`:
- `sku_selection.json`: the page export
- `sku.zip`: the whole `data/sku/` folder
- `sku_labels.csv`, `sku_stats.md`
- `crops.zip`: the whole `data/crops/` folder (WP8 extracts features from it; crop ids must match)
- the time spent (minutes), for the human cost in the report

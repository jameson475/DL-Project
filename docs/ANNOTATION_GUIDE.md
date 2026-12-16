# Annotation guide (WP3: correcting the val / test boxes)

We **correct** Grounding DINO pre-labels instead of drawing from scratch. There is one class, `product`.
It covers **any retail product**, not only groceries: toys, collectible figures, books, cups, cosmetics, bath bombs and so on.
The corrected boxes are the ground truth for E1 (teacher), E2 (YOLO student) and E8 (end to end), so **their quality decides every detection metric**.
Please follow the rules below so that all annotators label the same way.

| Pack | Photos | Annotator |
|---|---|---|
| `val` | 8 | Jie (labeled first) |
| `test_A` / `test_B` / `test_C` | 10 / 9 / 9 | Jie / Yuhan / Zhicheng |

Val was labeled first so that the pseudo-label threshold could be locked and YOLO training could start while test was being labeled.

---

## 1. Labeling rules

### Label
1. **One box for every product whose front is visible.** A row of 6 bottles gets 6 boxes, never one box around the row or group.
2. A multi-pack sold as one unit (a 6-can pack, a case of beer) counts as **one** product.
3. A stack of boxes (e.g. a beer display): **one box for every visible case side**.
4. Hanging products (snack bags, backpacks): one box each.
5. **Packaged, price-labeled trays or boxes** in fridges or fresh-food cases: one each.
6. Products in display cases (figures under glass, samples): one box each if clearly visible; do not label the case itself, price screens, posters or stands.
7. Occluded products: label only if **≥ 30% is visible**, and box **only the visible part**; do not guess the hidden outline.
8. Products cut by the photo edge: label if ≥ 30% is visible, with the box ending at the edge.
9. Products behind glass doors: label if clearly visible.

### Do not label
- Price tags, shelf labels, promotion signs, shelf edges, empty spots, glass door frames, fridge light strips.
- Products more than 70% occluded, e.g. back-row items showing only a cap or top edge.
- **Items too small to tell apart as one product even when zoomed in** (roughly a short side under 20 px on the 1600 px photo).
- Loose goods that cannot be separated into single items: loose fruit and vegetables, live seafood, fish on ice.
  (Unpackaged items that **can** be separated are labeled: bath bombs, displayed figures, hanging key chains, one box each.)
- Reflections in glass or mirrors; people, shopping carts.
- **Pictures printed on a package** (e.g. a food photo on the box). Pre-labels often contain these; delete them.

### Box tightness
- Boxes follow the visible outline of the product. If one side is off by **more than 10% of that side's length**, adjust it.
- **Do not rotate boxes**; use axis-aligned rectangles only. CVAT boxes have a rotation handle, and rotated boxes fail at merge time.

### When unsure
Do not spend long on it. Write the photo name and the case into `results/annotation_notes.txt`, e.g.
`img_00542 do the small jars behind the glass bottles in the top-left row count?`; one person makes the final call.

---

## 2. Common pre-label errors (check these first)
- **Large boxes** around a whole shelf bay, a row or a group of products. Delete them.
- **Duplicate boxes**: two offset boxes on one product. Keep the tighter one.
- **Fragments**: one large product split into two or three pieces (tiling causes this on close-up photos). Delete the pieces and draw one full box.
- **Missed products**: dark packaging, reflective bottles, the top and bottom shelves, photo edges.

**Suggested order** (faster than fixing as you go): delete all wrong boxes first, then add the missed ones, then fix tightness.

> Note: pre-labels are only a starting point. **A box is not correct just because it is there.** These labels are used to
> evaluate Grounding DINO itself; accepting the pre-labels as they are would inflate the teacher's score.

---

## 3. CVAT steps

Use app.cvat.ai (a free account is enough); each annotator creates their own task.

1. **Create a task**: Tasks → **+** → Create a new task
   - Name: the pack name, e.g. `test_B`
   - Labels: Add label → name **`product`** (exactly this, lower case), type Rectangle (or Any) → Done
   - Select files: drag in **all** jpgs from `annotation_pack/<pack>/images/`
   - Advanced configuration → **Image quality 95** (at the default 70, small products blur)
   - Submit & Open
2. **Import the pre-labels**: on the task page, Actions → **Upload annotations** → format **COCO 1.0** →
   `annotation_pack/<pack>/prelabels_<pack>.json` → OK. Open the job; the green boxes should be there.
3. **Label**: open the job (Job #... at the bottom of the task page).
   - `N` draws a new rectangle (click two corners); `Delete` removes the selected box; drag a corner to resize
   - `F` next photo, `D` previous photo; scroll to zoom, drag to pan
   - **Save often with `Ctrl+S`**
4. **Export**: on the task page, Actions → **Export task dataset** → format **COCO 1.0**, **without** Save images → OK.
   Download the zip from the notification (or the Requests page) and **rename it `<pack>.zip`** (e.g. `test_B.zip`).
5. **Hand in**: put the zip in Drive `COMS4995/WP3/annotation_exports/` and note the time spent (next section).

---

## 4. Time spent
The report needs the human cost, so after each pack add a line to `results/annotation_time.txt`:
```
part,annotator,minutes,n_images
val,Jie,30,8
```

---

## 5. After hand-in
```bash
python -m src.merge_coco --split val  annotation_exports/val.zip
python -m src.merge_coco --split test annotation_exports/test_A.zip annotation_exports/test_B.zip annotation_exports/test_C.zip
python -m src.check_gt data/annotations/val_gt.json data/annotations/test_gt.json
```
- `merge_coco` maps the boxes drawn on the 1600 px copies back to full-resolution coordinates, renumbers image and annotation ids
  (so exports from several people never clash), and checks for missing photos, duplicate photos, wrong splits and rotated boxes.
- `check_gt` checks the format and out-of-bounds boxes, lists photos without boxes and near-duplicate boxes (usually an old box left behind
  while editing), and counts how many pre-labels were **kept, deleted and added** → `results/gt_check.md`.

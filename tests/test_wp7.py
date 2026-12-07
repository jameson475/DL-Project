import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.build_sku_index import check, read_folders  # noqa: E402
from src.make_crops import crop_boxes  # noqa: E402
from src.propose_sku_clusters import candidates, pad_square  # noqa: E402


def test_crop_boxes_scales_and_skips_small():
    im = Image.new("RGB", (1600, 1200))                       # 1600 px copy of a 4000 x 3000 original
    boxes = np.array([[400, 300, 1400, 1300], [0, 0, 40, 40]], np.float32)
    kept = crop_boxes(im, boxes, 4000, 3000, margin=0.05, min_side=32, max_side=10000)
    assert [i for i, _ in kept] == [0]                        # 40 px original = 16 px in the copy -> skipped
    w, h = kept[0][1].size
    assert abs(w - 440) <= 1 and abs(h - 440) <= 1           # 1000 px * 1.1 margin * 0.4 scale


def test_pad_square():
    assert pad_square(Image.new("RGB", (30, 90))).size == (90, 90)


def _rows():
    rows = [{"crop_id": f"img_0000{s}__{src}__{i}", "stem": f"img_0000{s}", "source": src}
            for s, src, i in [(1, "gt", 0), (1, "gt", 1), (2, "pseudo", 0), (3, "pseudo", 0), (4, "gt", 0)]]
    F = np.array([[1, 0, 0], [1, 0.05, 0], [0.98, 0.1, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    return rows, F / np.linalg.norm(F, axis=1, keepdims=True)


def test_candidates_anchor_on_gt_and_use_other_photos():
    rows, F = _rows()
    store = {f"img_0000{i}": "s1" for i in range(1, 5)}
    c = candidates(rows, F, group_dist=0.15, k=5, min_sim=0.5, store=store)
    top = c[0]
    assert sorted(top["gt"]) == [0, 1]                         # the two look-alike GT crops of img_00001
    assert top["nb"][0][0] == 2 and all(rows[i]["stem"] != "img_00001" for i, _ in top["nb"])
    store["img_00002"] = "s2"                                  # other store -> not a neighbour any more
    c2 = candidates(rows, F, group_dist=0.15, k=5, min_sim=0.5, store=store)
    assert all(i != 2 for x in c2 for i, _ in x["nb"])


def test_sku_folders_and_usability(tmp_path):
    for sku, files in {"acme__cola": ["gt__img_00001__gt__0.jpg", "nb01_0.81__img_00002__pseudo__0.jpg"],
                       "lonely": ["img_00004__gt__0.jpg"], "dup": ["img_00001__gt__0.jpg"]}.items():
        (tmp_path / sku).mkdir()
        for f in files:
            Image.new("RGB", (8, 8)).save(tmp_path / sku / f)
    (tmp_path / "lonely" / "notes.txt").write_text("x")
    skus, bad = read_folders(tmp_path)
    assert skus["acme__cola"] == ["img_00001__gt__0", "img_00002__pseudo__0"] and not bad
    index = {r["crop_id"]: r for r in _rows()[0]}
    labels, stats, errs = check(skus, index)
    st = {s["sku"]: s for s in stats}
    assert st["acme__cola"]["usable"] and st["acme__cola"]["brand"] == "acme" and st["acme__cola"]["pairs"] == 1
    assert not st["lonely"]["usable"]
    assert len(errs) == 1 and "two SKUs" in errs[0]           # img_00001__gt__0 is in acme__cola and dup

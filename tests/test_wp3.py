import json, sys, zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.export_for_annotation import allocate, coco_for_cvat, select, spaced  # noqa: E402
from src.merge_coco import convert, load_export  # noqa: E402


def test_allocate_covers_every_session():
    a = allocate({"a": 19, "b": 11, "c": 4, "d": 1}, 10)
    assert sum(a.values()) == 10 and all(v >= 1 for v in a.values()) and a["d"] == 1
    assert allocate({"a": 3, "b": 2}, 10) == {"a": 3, "b": 2}            # capped by size
    assert sum(allocate({"a": 5, "b": 5, "c": 5}, 2).values()) == 2       # fewer picks than sessions


def test_spaced_and_select():
    assert spaced(list(range(10)), 2) == [2, 7]
    rows = [{"stem": f"s{i}", "session": "x" if i < 6 else "y", "datetime": f"2026-01-01T10:00:{i:02d}"} for i in range(9)]
    got = select(rows, 3)
    assert len(got) == 3 and {r["session"] for r in got} == {"x", "y"}


def test_cvat_roundtrip_scales_to_original(tmp_path):
    meta = {"img_1": {"width": "4000", "height": "3000", "split": "test"}}
    coco = coco_for_cvat([{"stem": "img_1", "width": 1600, "height": 1200, "boxes": np.array([[160, 120, 320, 240]])}])
    p = tmp_path / "t.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("annotations/instances_default.json", json.dumps(coco))
    out, _ = convert(load_export(p), meta)
    np.testing.assert_allclose(out["img_1"]["boxes"], [[400, 300, 800, 600]], rtol=1e-5)
    assert (out["img_1"]["width"], out["img_1"]["height"]) == (4000, 3000)

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import summarize  # noqa: E402
from src.blur_people import blur_boxes  # noqa: E402


def test_summary_with_missing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["summarize", "--results", str(tmp_path), "--no-blur"])
    summarize.main()
    md = (tmp_path / "summary.md").read_text()
    assert md.count("not available") >= 4 and "not done (out of scope)" in md


def test_summary_tables_and_figures(tmp_path, monkeypatch):
    m = {"Hit@1": 0.8, "Hit@5": 1.0, "mAP": 0.9, "n_pairs": 5, "top1_errors": 1}
    (tmp_path / "E5.json").write_text(json.dumps({"metrics": {"clip_b32": m, "dinov2_s": m}}))
    monkeypatch.setattr(sys, "argv", ["summarize", "--results", str(tmp_path), "--no-blur"])
    summarize.main()
    md = (tmp_path / "summary.md").read_text()
    assert "| DINOv2-S/14 | 80.0% (4/5) | 100.0% | 90.0% | 1 |" in md
    assert (tmp_path / "figures" / "fig3_e5_retrieval.png").exists()


def test_blur_only_inside_box():
    a = np.zeros((100, 100, 3), np.uint8)
    a[::2, ::2] = 255                                         # high-frequency pattern
    out = np.asarray(blur_boxes(Image.fromarray(a), np.array([[40, 40, 60, 60]]), pad=0.0))
    assert (out[:30] == a[:30]).all()                         # untouched outside
    assert out[45:55, 45:55].std() < a[45:55, 45:55].std() / 3  # smoothed inside

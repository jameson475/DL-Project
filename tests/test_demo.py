import numpy as np
from PIL import Image

from src.demo import render


def test_render_marks_ranked_boxes(tmp_path):
    shelf = Image.new('RGB', (800, 600), 'white')
    query = Image.new('RGB', (100, 150), 'red')
    boxes = np.array([[10, 10, 100, 100], [200, 200, 300, 320], [400, 50, 500, 150]], float)
    r = {'boxes': boxes, 'sims': np.array([0.2, 0.9, 0.5]), 'order': np.array([1, 2]), 'n': 3,
         'time': {'detect': 0.1, 'crop': 0.0, 'encode': 0.5, 'rank': 0.001}}
    out = render(query, shelf, r, tmp_path / 'demo.jpg')
    im = Image.open(out)
    assert im.height == 900 and im.width > 340
    px = np.asarray(im.convert('RGB')).reshape(-1, 3)
    assert ((abs(px - [0xf4, 0x72, 0x30]).sum(1)) < 60).any()   # top-1 box in orange

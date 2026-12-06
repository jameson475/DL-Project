"""Device detection + hardware tier (TRAINING_PLAN §1.1). Run directly to (re)generate configs/hw.yaml."""
import os
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def get_device(verbose=True):
    if torch.cuda.is_available():
        dev = "cuda"
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        dev, name, mem = "mps", "Apple MPS", None
    else:
        dev, name, mem = "cpu", f"CPU x{os.cpu_count()}", None
    if verbose:
        print(f"[device] {dev} | {name}" + (f" | {mem:.1f} GB" if mem else ""))
    return dev, name, mem


def tier(dev, mem):
    if dev == "cuda" and mem and mem >= 7.5:
        # imgsz 1024 on whole images_1600
        return {"tier": "high", "yolo_imgsz": 1024, "yolo_batch": -1, "train_v8s": True, "yolo_tiles": False}
    if dev in ("cuda", "mps"):
        # pilot: 640 on whole 4:3 images makes products ~15-40 px -> train on 2x2 tiles at 800 instead
        return {"tier": "mid", "yolo_imgsz": 800, "yolo_batch": 8, "train_v8s": True, "v8s_batch": 4, "yolo_tiles": True}
    return {"tier": "low", "yolo_imgsz": 800, "yolo_batch": 4, "train_v8s": False, "yolo_tiles": True}


def write_hw_yaml(path=ROOT / "configs" / "hw.yaml", overwrite=False):
    dev, name, mem = get_device()
    cfg = {"device": dev, "device_name": name, "gpu_mem_gb": round(mem, 1) if mem else None, **tier(dev, mem)}
    path = Path(path)
    if path.exists() and not overwrite:
        print(f"[device] {path} exists, keeping it (pass --overwrite to regenerate)")
        return yaml.safe_load(path.read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"[device] wrote {path}: {cfg}")
    return cfg


if __name__ == "__main__":
    import sys
    write_hw_yaml(overwrite="--overwrite" in sys.argv)

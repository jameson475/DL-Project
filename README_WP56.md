# WP5 + WP6

Only YOLOv8n, whole-image training, teacher pseudo-label threshold 0.25 and max_area_frac 0.30. No v8s, self-training or test threshold tuning. Upstream `src/common` files are unchanged. This package contains the upstream WP0-4 snapshot plus new WP5/6 scripts; do not upload the entire snapshot over the group repository.

## Colab

Open `WP5_WP6_Colab_EN.ipynb`, select a GPU runtime, and run sections 1-7 in order. The notebook contains the code snapshot; you do not need to upload the source ZIP. Add the shared project folder as a shortcut in My Drive and set `SHARED_ROOT` to its mounted path (default `/content/drive/MyDrive/COMS4995`). All shared inputs are read-only. New results and checkpoints go to your separate `MyDrive/COMS4995_WP56_outputs` folder.

After reconnecting, run sections 1-3 again to restore the local workspace, then section 4 resumes `last.pt` automatically. Finished training is reused. Do not delete the saved run directory or change the training name between sessions. Reducing batch size after an OOM may require choosing a new run name; keep the previous run for diagnosis.

## Local Python environment

Install platform-appropriate PyTorch/torchvision first, then:

```bash
python -m pip install -r requirements_wp56.txt
python -m src.prepare_wp56 --shared-root /path/to/COMS4995
python -m src.prepare_images --data-root data
python -m src.build_yolo_dataset
python -m src.train_yolo --device auto
python -m src.run_e2 --device auto
python -m src.benchmark_speed --device auto
python -m src.package_wp56
```

WP6 loads both Grounding DINO and YOLO on the same device, uses FP32, one image/tile per forward, 10 warmups per setting and a fixed sample of 50 test images (seed 42). It times JPEG decode, preprocessing, inference, postprocessing and coordinate conversion. Model loading/downloads are excluded. GDINO uses the project's original-resolution pipeline; YOLO resizes to long side 1600 before its configured inference size. The comparison is between these project pipelines, not equal input tensor sizes. Do not combine old MPS teacher timings with new CUDA student timings.

## Data and outputs

Required shared inputs:

- `WP0-2/meta.csv` and `WP0-2/gdino_raw.zip`
- `WP4/annotations_gt.zip`
- `Data/standardized_images-*.zip` or `Data/standardized_images/*.JPG`

Training uses pseudo-labels for all 299 train / 64 val images. Test images and test GT are excluded from `dataset.yaml`. YOLO confidence is selected on the 8 human-corrected val images, then locked in `configs/yolo.yaml`; the 28 human-corrected test images are evaluated after that. Predictions for all 61 test images are provided for downstream WP9.

Main outputs: `results/E2.json`, `results/E2_report.md`, `results/E2_speed.json`, `results/e2_speed_vs_map.png`, `runs/v8n_pseudo/weights/best.pt`, `data/preds/yolov8n/*.json`.

AP is computed from low-score rankings (YOLO floor 0.001, teacher floor 0.10 to reproduce WP4); P/R/F1 are computed at val-chosen operating thresholds. These score floors truncate the available rankings and are recorded explicitly. Teacher full-image operating confidence 0.15 comes from the completed WP4 val selection; tiled/pseudo-label confidence stays locked at 0.25. No teacher threshold is chosen on test.

`wp56_handoff.zip` separates `github_upload/` (new code and small results for manual review) from `drive_artifacts/` (weights, test predictions and example photos for team Drive). No script commits, pushes, uploads, changes sharing, or modifies the remote GitHub repository. See `GITHUB_UPLOAD.md` after the run.

## Validation limits

The upstream box/evaluation tests and new data-leakage/coordinate/threshold/timing tests are run locally. Complete model training, actual GPU inference, Drive mounting and live Colab execution still need to run in your session. No scores or timings are supplied as if the experiments had already run.

API references: [Ultralytics train](https://docs.ultralytics.com/modes/train/), [Ultralytics predict](https://docs.ultralytics.com/modes/predict/), [PyTorch CUDA synchronization](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html).

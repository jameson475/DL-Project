# Finding Products on Real Supermarket Shelves

**COMS W4995 · Deep Learning for Computer Vision**  
Jie Zhang, Zhicheng Jiang, and Yuhan Nian · [GitHub repository](https://github.com/jameson475/DL-Project)

Given a photo of a product and a second photo of a supermarket shelf, can we find the same product on that shelf? We first detect candidate products with Grounding DINO or a YOLOv8n student trained on the teacher’s pseudo-labels. We then encode each candidate crop and rank it by cosine similarity to the query. The output is a ranked list of bounding boxes in the shelf photo.

**Start here:** [Results summary](results/summary.md) · [Figures](results/figures/) · [Five localization examples](results/e8_live/e8_demo/)

## Demo example

Given a photo of a bag of Kadina fries and a shelf photo, the system ranks
candidate matches. The orange box marks its first choice.

![The top-ranked Kadina fries match on the shelf](results/demo/01_fries_original.jpg)

## What we found

We collected 576 shelf photographs from 10 stores. Detection evaluation uses 28 test photos with 969 human-corrected boxes. Retrieval evaluation uses 35 query–target pairs covering 20 products and seven target photos. Each query comes from a different view of the same shelf.

| Experiment | Test result | Details |
|---|---|---|
| E1 · Teacher detection | Full-image Grounding DINO achieved F1 0.687, compared with 0.569 using tiles plus the full image. Each setting used its validation-selected threshold. | [E1 report](results/e1/E1_report.md) |
| E2 · Detector distillation | YOLOv8n achieved F1 0.564 and AP50 0.593. | [E2 report](results/E2_report.md) |
| E5 · Retrieval with human boxes | DINOv2-S ranked the correct product first on 31/35 pairs, DINOv2-B on 27/35, and CLIP on 25/35. | [E5 report](results/e5/E5_report.md) |
| E8 · End-to-end localization | With DINOv2-S fixed, YOLOv8n achieved 23/35 first-choice hits and tiled Grounding DINO achieved 21/35. Mean time per pair on the same CPU was 0.784 s and 20.703 s, respectively. | [Live E8 results](results/e8_live/E8.json) |

A localization hit requires IoU ≥ 0.5 with an annotated instance of the queried product. E8 is exploratory because we chose DINOv2-S after reviewing E5 test results. E2 detector timing on a T4 GPU and E8 pipeline timing on a Mac CPU measure different workloads.

## Quick start: reproduce the result tables and figures

Regenerate the report tables and figures from the saved experiment outputs on a CPU. If you downloaded the project ZIP, extract it, open a terminal in the folder containing this README, and start at the virtual-environment step. To start from GitHub, run all of the commands below (macOS or Linux):

```bash
git clone https://github.com/jameson475/DL-Project.git
cd DL-Project
# Create the virtual environment (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate    # macOS / Linux
python -m pip install matplotlib pillow
python -m src.summarize --no-blur
```

Open [results/summary.md](results/summary.md) and [results/figures/](results/figures/) to inspect the outputs. The command regenerates these paths in your checkout. The flag skips the optional person-blurring model for local review. To generate montages with person blurring, install the full dependencies below and run `python -m src.summarize`.

## Run the demo on your own images

YOLOv8n proposes product boxes, and DINOv2-S ranks the crops by similarity
to the query. The output shows the top match in orange and ranks 2–5 in blue.
The script reports the time for each step and blurs people in the saved image.

Install the dependencies in the [experiment setup](#run-the-experiments-with-the-project-data).
Then extract the trained YOLOv8n checkpoint from the handoff archive:

```bash
mkdir -p runs/v8n_pseudo/weights
unzip -j -n wp56_handoff.zip \
  'drive_artifacts/runs/v8n_pseudo/weights/best.pt' \
  -d runs/v8n_pseudo/weights/
```

Replace `query.jpg` and `shelf.jpg` with the paths to your product crop and
target shelf photo. The first run downloads DINOv2-S.

```bash
python -m src.demo --query query.jpg --shelf shelf.jpg \
  --out results/demo/demo.jpg
```

On a 4-core CPU, the demo took about 1–2.5 seconds per shelf photo.
See the [saved demo outputs](results/demo/).

| Example | Result |
|---|---|
| [Kadina fries, original](results/demo/01_fries_original.jpg) | Correct at rank 1 |
| [Kadina fries, cream corn](results/demo/02_fries_creamcorn.jpg) | Correct flavour at rank 1 on the same shelf |
| [Mommy Boss cucumber kimchi](results/demo/03_cucumber_kimchi.jpg) | Correct at rank 1, with the same brand's radish kimchi at rank 2 |
| [Cartoon potato-chip bag](results/demo/04_failure_lookalike.jpg) | A different snack bag with similar colours ranked first |

## Run the experiments with the project data

The project team distributes the raw shelf photos and prepared labels separately. The saved results can be explored with the quick start above. To reproduce a full run, obtain the inputs specified in the relevant guide. Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your platform, then run from the repository root:

```bash
python -m pip install -r requirements.txt -r requirements_wp56.txt
python -m pytest -q tests
```

| Stage | Inputs and instructions |
|---|---|
| Prepare photos, run the teacher, annotate boxes, and evaluate E1 | Start with the standardized shelf images. Follow sections 1–7 of the [data and teacher run guide](docs/README_RUN.md). |
| Train the YOLO student and evaluate E2 | Follow the [YOLO training and benchmark guide](docs/README_WP56.md) for the shared inputs, checkpoint, validation-selected confidence threshold, and test predictions. |
| Prepare the retrieval benchmark | Follow section 8 of the [run guide](docs/README_RUN.md) and the [SKU labeling guide](docs/SKU_LABELING_GUIDE.md), or use the team’s prepared crops and labels. |

### E5: compare frozen encoders

Place the prepared crop images and index under `data/crops/` and the labels at `data/sku_labels.csv`. The first extraction downloads pretrained weights. The following commands use a CPU:

```bash
python -m src.eval_retrieval --check-only
for model in clip_b32 dinov2_s dinov2_b; do
  python -m src.extract_features --model "$model" --device cpu --batch-size 4
done
python -m src.eval_retrieval --output-dir results/reproduced/e5
```

### E8: evaluate detection and retrieval together

Keep the E5 inputs and feature cache. Add the prepared shelf images in `data/images/` and `data/images_1600/`, the annotations at `data/annotations/test_gt.json`, and per-image predictions in `data/preds/yolov8n/` and `data/preds/gdino_raw/`.

```bash
python -m src.eval_e2e --model dinov2_s --selection test-exploratory \
  --mode cached --device cpu --batch-size 4 --yolo-conf 0.52 \
  --output-dir results/reproduced/e8_cached
```

For live CPU timing, use the trained checkpoint extracted in
[Run the demo on your own images](#run-the-demo-on-your-own-images):

```bash
python -m src.eval_e2e --model dinov2_s --selection test-exploratory \
  --mode live --device cpu --batch-size 4 --yolo-conf 0.52 \
  --yolo-weights runs/v8n_pseudo/weights/best.pt \
  --output-dir results/reproduced/e8_live
```

Each run writes an E8.json file in its output directory. The live run measures detection, candidate cropping and encoding, and ranking, with shelf images preloaded and query embeddings precomputed.

## Repository guide

| Location | Contents |
|---|---|
| [src/](src/) and [configs/](configs/) | Pipeline implementation and detector settings |
| [tests/](tests/) | Unit and protocol checks |
| [docs/](docs/) | Run guides, annotation instructions, and project notes |
| [results/](results/) | Experiment records, figures, and qualitative examples |
| [TRAINING_PLAN.md](docs/project-notes/TRAINING_PLAN.md) and [PROGRESS.md](docs/project-notes/PROGRESS.md) | Experimental protocol, scope, and development history |

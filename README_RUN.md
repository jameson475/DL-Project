# 本地运行：数据准备 + Grounding DINO 伪标签（WP0–WP2）

所有命令都在项目根目录（本文件所在目录）下运行。

## 0. 环境（约 10 分钟）
```bash
# 1) 先按你的平台装 PyTorch（CUDA 版请到 https://pytorch.org 选对应命令）
# 2) 其余依赖
pip install -r requirements.txt
# 3) 检查设备，生成 configs/hw.yaml
python -m src.common.device
python -m pytest -q tests          # 应该显示 18 passed
```
第一次运行 Grounding DINO 会自动从 HuggingFace 下载约 700 MB 权重。

## 1. 放数据
把 Drive 上的 `COMS4995/Data/standardized_images-*.zip` 下载下来，解压后把所有 `img_*.JPG` 放进 `data/raw/`（子文件夹也行）。

## 2. A1：转正 + 1600 副本 + EXIF（约 10 分钟）
```bash
python -m src.prepare_images
```
- 输出：`data/images/`（原分辨率）、`data/images_1600/`、`data/meta_raw.csv`。
- 看一下 `results/a1_check.jpg`：5 张随机图方向都正，就继续。
- 日志最后一行会打印缺时间 / 缺 GPS 的数量，应该接近 0。

## 3. B1：Grounding DINO（A1 完成后马上开始，不用等 A2/A3）
先试跑 5 张，看预览图：
```bash
python -m src.gdino_infer --limit 5
```
打开 `results/b1_preview/`，确认绿框对得上商品（预览阈值 0.2）。没问题就全量跑：
```bash
python -m src.gdino_infer --resume
```
- 输出：`data/preds/gdino_raw/<stem>.json`，日志在 `logs/gdino_raw.log`。
- 可以随时 Ctrl-C 中断，再用 `--resume` 接着跑。
- 每张图 = 1 次整图 + 9 次切块推理。参考耗时：4 核 CPU 50–85 s/张（约 570 张要 8–12 小时）；带独显的笔记本预计 2–5 s/张（30–50 分钟）。
- 显存不够（OOM）时会自动改成逐块推理；还不够就加 `--batch 1`，仍然不行就加 `--no-fp16`。
- Mac（MPS）：脚本会自动设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`。

## 4. A2：审查（和 B1 同时做）
```bash
python -m src.audit
```
- 打开 `results/audit_contact_sheet*.jpg`：**每行是一个货架段**，红框是自动标出的问题图（重复、模糊、过暗或过亮）。自动候选列表在 `data/exclude_suggested.txt`。
- 👤 **需要你做**：新建 `data/exclude.txt`，每行写一个要剔除的 stem（如 `img_00029`），`#` 后面可以写原因。试点里需要按内容剔除的有：
  - 风景、停车场、店外招牌、餐馆易拉宝
  - 百货商店（玩具、行李箱、厨具）——除非你们决定留作域外测试
  - 活海鲜缸、散装肉（不是 SKU 商品）
  - 自动候选里真正有问题的图（`blur` 候选不一定都要删，看一眼再决定）

## 5. A3：切分
```bash
python -m src.make_splits                 # 默认 --mode block
```
- **block 模式（默认，推荐）**：每家大店（≥40 张）按拍摄时间切成连续的三块 train → val → test，切点落在货架段边界、目标比例附近最大的时间间隔处；小店和没有时间的图进 train。每家店内只有 2 个交界，相邻照片很少跨集合。
- **session 模式**：`python -m src.make_splits --mode session --seg-gap-s 20`，即 TRAINING_PLAN A3 的做法（随机分配货架段）。连续拍摄时会产生很多店内交界。
- 可选的 `data/ood.txt`：列出的图标为 `split=ood`，不参与切分（例如百货商店，留作域外测试）。`data/exclude.txt` 里的图标为 `split=excluded`。
- 打开 `results/sessions.md` 检查：最后有各店 train/val/test 数量和"店内交界数"。
- 👤 可选：建 `data/store_names.csv` 给店铺起名后重跑：
  ```
  store,name
  store05,99 Ranch
  ```

## 6. 跑完后发给我（Claude）
1. `data/meta.csv`、`results/sessions.md`、`data/exclude.txt`
2. `data/preds/gdino_raw/` 整个文件夹（打成 zip，大约几十 MB）
3. `logs/gdino_raw.log` 的最后 20 行（含平均耗时，后面 E2 速度对比要用）

放到 Drive 的 `COMS4995/` 下面就行。

## 7. WP3：导出标注包（约 1 分钟）
```bash
python -m src.export_for_annotation
```
- 从 val 抽 8 张、test 抽 28 张（每个货架段至少 1 张，同一段里按时间均匀取），**只按时间挑，不看检测结果**。
- 预标注 = GDINO 原始框 + B2 过滤（阈值 0.15，见 `configs/gdino.yaml` 的 `annotation_prelabel_thr`）。
- 输出 `annotation_pack/`：`val/`、`test_A/`、`test_B/`、`test_C/`，每个包里有 `images/`（1600 px 副本）、
  `prelabels_<包名>.json`（导入 CVAT 用）、`preview/`（画好预标注的图，可以先翻一下）；`selection.csv` 是选图清单。
- test 分成 3 包，按预标注框数平衡工作量，三人各标一包。
- 怎么标、CVAT 怎么导入导出：看 `ANNOTATION_GUIDE.md`。标完之后用 `src.merge_coco` 合并、`src.check_gt` 检查。

## 8. WP4：选阈值 + E1（约 15 秒，CPU 即可）
需要 `data/annotations/{val,test}_gt.json`（WP3 合并结果）和 `data/preds/gdino_raw/`。
```bash
python -m src.run_e1            # val 上扫阈值 -> 锁定 configs/gdino.yaml 的 pseudo_thr / max_area_frac -> test 上出 E1
python -m src.eval_det --gt data/annotations/test_gt.json --pred-dir data/preds/gdino_raw --thr 0.25   # 单次评估
```
- 指标：IoU 0.5 贪心匹配的 P/R/F1；pycocotools 的 mAP@0.5、mAP@0.5:0.95（maxDets 1000）。
- 输出 `results/e1/`：`E1_report.md`、`val_sweep.csv`、`test_thr.csv`、`test_ablation.csv`（切块 vs 整图）、
  `test_per_image.csv`、`pr_curve.png/.csv`、`viz/`（最好/最差各 3 张，绿 TP、红 FP、黄 FN）。
- `pseudo_thr` 锁定后再跑会拒绝改动；只有 val_gt 变了才用 `--force`。WP5 的 YOLO 伪标签读这个值。
- YOLO 等已经过滤好的检测器：`python -m src.eval_det --gt ... --pred-dir data/preds/yolov8n --no-filter`。

## 9. WP7：crop + SKU 候选（约 10 分钟）+ 人工 SKU 标注
需要 `data/images_1600/`、`data/meta.csv`、`data/preds/gdino_raw/`、`data/annotations/test_gt.json`。
```bash
python -m src.make_crops              # data/crops/{gt,pseudo}/ + data/crops/index.csv
python -m src.propose_sku_clusters    # data/sku_candidates/index.html、gt_by_image.html、sku_tool.html（点选标注）
# 人工：打开 sku_tool.html 点选 SKU，导出 sku_selection.json（SKU_LABELING_GUIDE.md 第三节）
python -m src.build_sku_index --json ~/Downloads/sku_selection.json   # data/sku/ + sku_labels.csv + results/sku_stats.md
```
- crop 从 `images_1600` 裁（`--src images` 改用原图），长边最大 384 px；`index.csv` 里的框是原图像素。
- GT crop 来自 28 张 test 标注图；伪标签 crop 来自其他 train/val/test 照片，阈值是锁定的 pseudo_thr（0.25）。
- 候选不是全局聚类：以 GT crop 分组为锚，在**同一家店**的其他照片里找最像的 crop（`--any-store` 取消同店限制）。

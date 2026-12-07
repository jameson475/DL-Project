# TRAINING_PLAN.md — 超市货架商品检测与检索（COMS W4995 Final Project）

> 本文件是给 coding agent（Claude Code）的执行规格。按阶段顺序执行；每个阶段有【输入】【输出】【做法】【验收】。
> 标有 🛑 HUMAN 的步骤必须停下来，告诉用户需要做什么，等用户确认后再继续。
>
> **12/6 更新：先读下面的「当前状态与范围」。它和后文冲突时，以它为准。** 标为「不做」的内容一律不要实现，也不要顺手做。

---

## ★ 当前状态与范围（12/6 更新，以此为准）

### 进度
| WP | 状态 | 关键结果 / 和原计划不同的地方 |
|---|---|---|
| WP0 公共代码 | ✅ 完成 | `src/common/{io,boxes,device,postprocess}.py`；`python -m pytest -q tests` 应为 30 passed |
| WP1 数据准备 | ✅ 完成 | 576 张。split 用 `make_splits --mode block`（每家店按时间切成连续块）：train 299 / val 64 / test 61；store04 作为 OOD（`split=ood`），不进 train/val/test；剔除图在 `data/exclude.txt` |
| WP2 GDINO 伪标签 | ✅ 完成 | prompt `product . package . bottle . box . bag . jar . can .`；**3×3 切块** + 整图；原始输出阈值 0.08。每个框带 `source`（tile/full），所以**没有单独的 `gdino_full/` 目录**，不切块的结果用 `filter_boxes(..., cfg={"use_sources": ["full"]}, sources=...)` 得到。B2 多了一步组框抑制（`boxes.group_suppress_mask`） |
| WP3 人工标注 | ✅ 完成 | 预标注阈值 0.15（不是 0.25）；在 1600 px 副本上标，`merge_coco.py` 换算回原图。val 8 张 / 375 框，test 28 张 / 969 框。用时按每包 30 分钟估算（`results/annotation_time.txt`） |
| WP4 E1 | ✅ 完成 | **pseudo_thr = 0.25、max_area_frac = 0.30，已锁定**（`configs/gdino.yaml`，不要再改）。test @0.25：P 0.721 / R 0.470 / F1 0.569；只用整图：F1 0.687，0.8 s/张（切块 6.9 s/张）。结果在 `results/e1/`（`E1_report.md`、`test_ablation.csv` 等），不是 `results/E1.json` |
| WP5 YOLO 蒸馏 | ✅ 完成 | 只训 YOLOv8n，伪标签 0.25；conf 0.52（val 上选，`configs/yolo.yaml`）。test：P 0.818 / R 0.430 / F1 0.564 / AP50 0.593（`results/E2.json`） |
| WP6 速度基准 | ✅ 完成 | T4、batch 1、FP32、50 张：YOLOv8n 606 ms，GDINO 整图 1050 ms，切块 6299 ms（`results/E2_speed.json`） |
| WP7 crop + SKU 标注 | ✅ 完成 | **20 个可用 SKU、87 张 crop、35 组 (query, target)**，人工 30 分钟。交付在 Drive `COMS4995/WP7/`：`crops.zip`（WP8 必须用这份，crop 编号要一致）、`sku_labels.csv`、`sku_stats.md`、`sku.zip`、`sku_selection_v2.json`。crop 从 `images_1600` 裁；候选以 GT crop 为锚、只在同一家店的其他照片里找（见 §12 WP7） |
| WP8 E5 | ✅ 完成 | Hit@1：CLIP 71.4%，DINOv2-S 88.6%，DINOv2-B 77.1%（`results/E5.json`） |
| WP9 E8 | ✅ 完成 | DINOv2-S；Hit@1：GT 框 88.6%，YOLOv8n 65.7%，GDINO 切块 60.0%；CPU 延迟 0.78 s vs 20.7 s（`results/E8.json`、`results/e8_live/`） |
| WP10 E6 | ❌ 不做 | |
| WP11 汇总出图 | ✅ 完成 | `python -m src.summarize` → `results/summary.md` + `results/figures/`（300 dpi，人物打码） |

### 不做的内容（时间不够，全部按不做处理）
- YOLOv8s（E2 只有 v8n）
- 用其他阈值（如 0.15）生成伪标签再训一个模型（伪标签阈值消融）
- self-training（学生预测再合并伪标签训第二轮）
- 切图训练 YOLO（直接用 `images_1600` 整图训练；显存不够先降 batch，再降 imgsz）
- E4（不裁剪的滑窗检索基线）
- E6 / WP10（DINOv2 微调）
- Colab notebook（只有本地确实训不动时才做）
- E3、E7、文本 query（原来就不做）

### 报告里必须如实写的几点（来自 WP4、WP7）
1. val 和 test 差距大：val 选出 0.25，但 test 上 0.15 最好（F1 0.682 vs 0.569）。原因是 val 只有 8 张、3 个货架段，基本是酒瓶和牛奶盒，GDINO 分数高；test 有 14 个货架段，泡面袋、海鲜托盘、玩具等分数低。**不允许因此改阈值**，0.15 只能作为事后分析（oracle）写。
2. 3×3 切块不划算：只用整图 F1 和 mAP 都更高，还快约 9 倍。
3. （来自 WP7）每个 SKU 只有 2 张照片：query 来自同一货架的相邻照片，所以 E5 测的是"同一货架换个角度找回同一商品"，不是跨门店检索。target 图里的同款由人工选择，漏选的部分借助 DINOv2 相似度列表补全、经人工确认（27 张）。

### 剩下的执行顺序
1. WP5（YOLOv8n 训练）和 WP7（crop + 候选簇导出 → 人工 SKU 标注）可以同时开始。
2. WP6（等 WP5 的权重）和 WP8（等 WP7 的 SKU 标签）。
3. WP9（等 WP5 + WP8）。
4. WP11。

分工由 Jie 决定，agent 不要自行分配。

---

## 0. 项目范围（已从原 proposal 缩减为两个目标）

**Objective 1 — 无人工训练标注的货架检测（Label-free shelf detection）**
Grounding DINO（零样本老师）→ 伪标签 → 蒸馏成 YOLOv8 单类检测器；在人工修正的 test 子集上比较老师/学生的精度与速度。

**Objective 2 — 细粒度商品检索与端到端定位**
比较 CLIP 与 DINOv2 冻结特征的检索效果；接上最佳检测器做端到端评估。

| ID | 实验 | 优先级 |
|---|---|---|
| E1 | Grounding DINO 不同 box threshold 下的 P/R/mAP | 必做 |
| E2 | Grounding DINO vs YOLOv8n 精度 + 速度 | 必做（YOLOv8s **不做**） |
| E5 | CLIP ViT-B/32 vs DINOv2-S/14 vs DINOv2-B/14 冻结特征检索 | 必做 |
| E8 | 最佳检测器 + 最佳特征 端到端 | 必做 |
| E4 | 检索：detect-then-crop vs 不裁剪滑窗 | **不做**（12/6） |
| E6 | DINOv2-S 解冻最后 2 个 block + triplet 微调 | **不做**（12/6） |
| — | E3（人工标注 train 对比）、E7（ArcFace）、文本 query | **不做** |

**原则**
- 所有中间结果（转换后图片、检测框、crop、特征）都缓存到磁盘；如果缓存已存在就跳过，除非传 `--force`。
- 每个实验的结果写成 `results/<exp_id>.json`，最后由一个脚本汇总成表。
- 固定随机种子 `42`。所有阈值在 val 上确定后锁定，**之后才能**在 test 上评估。
- 不删除、不覆盖 `data/raw/` 里的任何文件。

---

## 1. 环境

### 1.1 设备检测
写 `src/device.py`：依次检测 `cuda` → `mps` → `cpu`，并打印设备名和显存。后面所有脚本都用它来选设备。
- 如果是 MPS：在运行时设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
- 根据设备选择档位（写进 `configs/hw.yaml`，由脚本自动生成，用户可以改）：

| 档位 | 条件 | YOLO imgsz | YOLO batch |
|---|---|---|---|
| high | CUDA ≥ 8GB | 1024 | -1 (auto) |
| mid | CUDA 4–8GB 或 MPS | 640 | 8 |
| low | CPU | 640 | 4 |

（12/6：YOLOv8s 不做，原来的「训练 v8s」一列已删除。）

### 1.2 依赖
`requirements.txt`：
```
torch torchvision        # 用户按自己的平台安装；不要在脚本里强制重装
transformers>=4.40
open_clip_torch
ultralytics>=8.1
pillow pillow-heif
numpy pandas tqdm pyyaml
pycocotools
faiss-cpu
umap-learn scikit-learn matplotlib
```

### 1.3 目录结构
```
project/
  configs/            # hw.yaml, gdino.yaml, yolo.yaml, retrieval.yaml
  data/
    raw/              # 解压后的 standardized_images JPG（只读）
    images/           # 转换后的 JPG（原分辨率，方向已校正）
    images_1600/      # 长边 1600 的副本（YOLO 训练和推理用）
    meta.csv          # 每张图片的元数据 + split
    pseudo/           # Grounding DINO 原始输出（低阈值），每张图一个 json
    annotations/      # 人工修正的 COCO json（val_gt.json, test_gt.json）
    yolo/             # YOLO 格式数据集
    crops/            # 商品 crop
    sku/              # SKU 标注（按文件夹组织）
    features/         # 缓存的特征 .npy
  src/
  results/            # 每个实验的 json + 图
  runs/               # ultralytics 训练输出
```

---

## 2. 阶段 A：数据准备

### A1 读入标准化 JPG
【输入】用户已经把图片转成 JPG，并保留了 EXIF：Google Drive `COMS4995/Data/standardized_images/`（文件名 `img_00001.JPG` …，约 570 张；同一目录下有打包好的 `standardized_images-*.zip`）。用户下载并解压到 `data/raw/`。**不需要再做 HEIC 转换。**
【做法】`src/prepare_images.py`
- 遍历 `data/raw/*.JPG|*.jpg`，stem 统一转成小写（如 `img_00001`）。
- 检查 EXIF Orientation：如果 ≠ 1，用 `ImageOps.exif_transpose` 转正后再写入；如果 = 1，直接复制（不重新编码，保留画质）。输出到 `data/images/<stem>.jpg`。
- 生成长边 1600 的副本，放到 `data/images_1600/<stem>.jpg`。
- 读取 EXIF 的 `DateTimeOriginal`、GPS（lat/lon，如果有）、相机型号、原始宽高。缺失的字段留空，并在日志里统计缺失数量。
【输出】`data/images/*.jpg`，`data/images_1600/*.jpg`，`data/meta_raw.csv`（字段见 §11）
【验收】输出的图片数量 = 输入数量；随机抽 5 张保存成 `results/a1_check.jpg` 拼图，确认方向正确。

### A2 审查与过滤
【做法】`src/audit.py`
- 自动标记：模糊（Laplacian 方差 < 阈值，取最低的 5% 作为候选）、过曝或欠曝（亮度均值的极端值）。
- 生成 `results/audit_contact_sheet.jpg`：把候选问题图片拼成缩略图，供用户确认。
- 🛑 HUMAN：让用户看拼图，确认要删除的文件列表（写进 `data/exclude.txt`）。
【输出】`meta.csv` 增加 `keep` 列

### A3 划分 split（按店 / 按拍摄 session，避免泄漏）
【做法】`src/make_splits.py`
- session 定义：按拍摄时间排序，相邻两张间隔 > 20 分钟就切开（如果有 GPS，再结合距离 > 300m 切开）。
- 以 session 为单位分组划分 70/10/20（train/val/test），尽量让图片数量接近这个比例，种子 42。
- 打印每个 split 的 session 数和图片数。
- 🛑 HUMAN：给用户看 session 列表（每个 session 的时间范围、张数、一张缩略图），让用户确认或手动指定店名。
【输出】`meta.csv`：file, session, store, split, keep

**验收**：任何 session 不跨 split；test 约 110 张。

---

## 3. 阶段 B：Grounding DINO 伪标签（Objective 1 / E1）

### B1 推理
> 12/6：已完成。实际用 3×3 切块、prompt 加了 `package`、原始阈值 0.08，见文首「当前状态」。
> **B1 只依赖 A1**，不需要等 A2/A3。A1 一完成就对全部图片跑，A2/A3 可以同时进行；被 A2 剔除的图片之后在下游过滤掉即可。
【做法】`src/gdino_infer.py`（支持 `--limit N` 先试跑 5 张，`--resume` 跳过已有输出的图片）
- 模型：`IDEA-Research/grounding-dino-tiny`（HF transformers，`AutoProcessor` + `AutoModelForZeroShotObjectDetection`）。
- prompt：`"product . bottle . box . can . bag . jar ."`（小写，每个词后面加 ` .`）。所有类别最后都合并成单类 `product`。
- **切块**：对原分辨率图片做 2×2 切块，重叠 20%，再加一次整图推理；各块坐标映射回原图后，做 class-agnostic NMS（IoU 0.5）。
- 用**低阈值**（box 0.15，text 0.15）保存全部输出，后面调阈值不用重跑。
- 注意：不同 transformers 版本的 `post_process_grounded_object_detection` 参数名不一样（`box_threshold` / `threshold`），要先检查已安装的版本。
- 可选 fp16（仅 CUDA）。OOM 时自动退回不切块，并记录日志。
- 对**全部 keep=True 的图片**推理，记录每张图的推理耗时。
【输出】`data/preds/gdino_raw/<stem>.json`（即 `data/pseudo/`），格式见 §11，额外保留 `phrases` 字段（原图坐标）

### B2 后处理函数（在 `src/postprocess.py` 里，后面所有地方都复用）
`filter_boxes(boxes, scores, cfg)`：
1. score ≥ `box_thr`
2. 去掉面积 < 图像面积 0.05% 的框
3. 去掉面积 > 图像面积 30% 的框（整排货架或整个货柜）
4. 去掉长宽比 > 8 或 < 1/8 的框（价签条、货架边）
5. class-agnostic NMS IoU 0.5
6. 每张图最多保留 500 个框

### B3 🛑 HUMAN：人工修正 val / test 标注
> 12/6：已完成。预标注阈值实际用 0.15，test 抽了 28 张。
【做法】`src/export_for_annotation.py`
- 从 val 抽 **8 张**，从 test 抽 **25–30 张**（每个 session 都要覆盖到），用 box_thr=0.25 预标注，导出成 COCO json（类别 `product`），供导入 CVAT 或 Label Studio。
- 生成 `ANNOTATION_GUIDE.md` 给用户，规则如下：
  - 每个可见的商品正面都单独画一个框；被遮挡超过 70% 的不标。
  - 价签、货架边、空位不标。
  - 补上漏掉的框，删掉错误的框，修正偏差明显的框。
  - 记录标注用时（写进 `results/annotation_time.txt`）。
- 用户把修正好的 COCO json 放到 `data/annotations/val_gt.json`、`test_gt.json`，之后再继续。

### B4 阈值选择（只用 val）
> 12/6：已完成。实际扫描 {0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30} × max_area {0.15, 0.30}，锁定 pseudo_thr 0.25、max_area_frac 0.30。
- 在 val_gt 上扫 box_thr ∈ {0.15, 0.20, 0.25, 0.30, 0.35, 0.40}，计算 P/R/F1（IoU 0.5）。
- 选 F1 最高的阈值作为 `pseudo_thr`，写进 `configs/gdino.yaml` 并**锁定**。

### B5 E1 评估（test）
> 12/6：已完成（`src/eval_det.py`、`src/run_e1.py`，输出在 `results/e1/`）。
【做法】`src/eval_det.py`（通用的检测评估，后面 YOLO 也用）
- 指标：在固定阈值下的 Precision、Recall（IoU 0.5，贪心匹配）；用 pycocotools 算 mAP@0.5 和 mAP@0.5:0.95（单类）。
- 在 E1 中，对上面全部阈值报告 test 指标，并画 PR 曲线（`results/e1_pr.png`）。
- 额外报告：不切块 vs 切块的对比（mAP 和耗时），这是一个有价值的小 ablation。
【输出】`results/E1.json`、`results/e1_pr.png`、`results/e1_examples/`（3 个成功案例、3 个失败案例，在图上画出 TP/FP/FN）

---

## 4. 阶段 C：YOLO 蒸馏（Objective 1 / E2）

### C1 构建 YOLO 数据集
【做法】`src/build_yolo_dataset.py`
- train：用 `pseudo_thr` 过滤后的 Grounding DINO 伪标签（train split 全部图片）。
- val：用 val split 的伪标签（训练时用于 early stopping）。**test 不进 YOLO 数据集。**
- 图片使用 `images_1600/`，框坐标按比例缩放后转成 YOLO 归一化格式。
- 生成 `data/yolo/dataset.yaml`：`nc: 1`，`names: [product]`。
- 打印统计：每张图平均框数、框尺寸分布。

### C2 训练
```bash
yolo detect train model=yolov8n.pt data=data/yolo/dataset.yaml \
  imgsz=<hw.imgsz> batch=<hw.batch> epochs=80 patience=20 \
  device=<dev> seed=42 project=runs name=v8n_pseudo close_mosaic=10
```
- 预测或评估时设 `max_det=500`。
- 伪标签阈值用锁定的 `pseudo_thr`（0.25），max_area_frac 0.30。**只训这一个模型。**
- 用 `images_1600` 整图训练，不切图。
- MPS 如果训练报错：退回 CPU 并告诉用户；本地确实训不动时再考虑 Colab（那时才写 notebook）。

### C3 E2 评估
- 在 **test_gt** 上用 `src/eval_det.py --no-filter` 评估 YOLOv8n（conf 阈值在 val_gt 上按 F1 选），和 E1 里锁定阈值下的 Grounding DINO（切块、只用整图两行）放在一起比较。
- **速度**（`src/benchmark_speed.py`）：同一台机器，batch=1，先 warmup 10 次，再对 test 的 50 张图取平均延迟（含预处理和后处理），分别报告：GDINO 整图、GDINO 切块、YOLOv8n。同时报告参数量和权重文件大小。
【输出】`results/E2.json`、`results/e2_speed_vs_map.png`（x 轴：延迟，对数坐标；y 轴：mAP@0.5）、`results/e2_examples/`

**验收**：YOLOv8n 训练完成；test mAP 和速度都已记录。学生模型比老师差不算失败，要如实报告并分析原因。

---

## 5. 阶段 D：SKU 标注与冻结特征检索（Objective 2 / E5）

### D1 生成 crop
【做法】`src/make_crops.py`
- **GT crop**：test_gt 里的所有框 → `data/crops/gt/<stem>__<idx>.jpg`
- **伪标签 crop**：其他所有图片在 `pseudo_thr` 下的框 → `data/crops/pseudo/<stem>__<idx>.jpg`（用作 query 的候选来源）
- crop 时向外扩 5% 的边距；短边 < 32px 的跳过。
- 生成 `data/crops/index.csv`：crop_id, file, stem, split, source(gt/pseudo), x1,y1,x2,y2

### D2 🛑 HUMAN：SKU 标注（用文件夹组织）
【做法】`src/propose_sku_clusters.py`
- 用 DINOv2-S 抽取所有 crop 的特征，做层次聚类或 agglomerative 聚类（cosine 距离，阈值大约 0.25，可调），**只保留**跨越 ≥ 3 张不同照片的簇。
- 把候选簇导出到 `data/sku_candidates/<cluster_id>/`（文件名保留 crop_id）。
- 生成 `SKU_LABELING_GUIDE.md` 给用户：
  1. 浏览候选文件夹，挑出 **40–60 个 SKU**（时间紧时 20–30 个也可以）（优先选同品牌有多种口味或尺寸的，难度高也更有分析价值）。
  2. 把选中的文件夹移到 `data/sku/<sku_name>/`；把不属于这个 SKU 的图片移出去；如果漏了同 SKU 的图片就补进来。
  3. **关键规则**：对每张被用作 target 的 test GT 图，图里这个 SKU 的**所有**实例都要标上（否则会被误当成负例）。
  4. 每个 SKU 至少有：1 个来自 test GT 图的实例，加上 1 个来自**另一张照片**的实例（用作 query）。
- 用户完成后，脚本 `src/build_sku_index.py` 生成 `data/sku_labels.csv`（crop_id, sku），并检查每个 SKU 是否满足上面的条件，打印不满足的。

### D3 检索评估协议（`src/eval_retrieval.py`，E5/E6/E8 都复用）
- **Query**：SKU 为 s、来自照片 A 的一个 crop。
- **Target**：包含 s 的一张 test GT 图 B，B ≠ A。
- **Gallery**：B 中的**全部** GT crop（没有 SKU 标签的 crop 视为负例）。
- 枚举所有合法的 (query, target) 对。
- 指标：Hit@1、Hit@5（top-K 中有任意一个 crop 是 s 就算命中）、mAP（每个 query 在 gallery 排序上的 AP，取平均）。
- 另外单独统计**同品牌混淆**：top-1 错误中，错选的是同品牌商品的比例（`data/sku_brand.csv` 由用户填写 sku→brand，可选）。

### D4 E5：冻结特征对比
【做法】`src/extract_features.py --model {clip_b32, dinov2_s, dinov2_b}`
- CLIP：`open_clip` `ViT-B-32` / `openai`，用 image encoder 的输出。
- DINOv2：`facebook/dinov2-small`、`facebook/dinov2-base`，用 CLS token（CLS 拼接 patch mean 的 ablation 不做）。
- 预处理：按各模型自带的方式；crop 先保持比例 pad 成正方形再 resize，避免细长商品被压扁。
- L2 归一化后，算 cosine 相似度。
- 特征缓存到 `data/features/<model>/<crop_id>.npy`（或合并成一个 npz）。
【输出】`results/E5.json`（三个模型 × Hit@1/Hit@5/mAP）、`results/e5_confusions/`（每个模型的 top-1 失败案例：query、错选的 crop、正确的 crop 三联图）

### D5（不做，12/6）E4：不裁剪的基线
> 不要实现本节。
- 在 target 图 B 上做多尺度滑窗（窗口边长为图像短边的 1/8、1/6、1/4，步长取窗口的一半），用 E5 最好的模型抽特征并排序。
- 命中条件：top-K 窗口中有一个和 s 的某个 GT 框 IoU ≥ 0.5。报告 Hit@1/Hit@5，和 crop 的方案对比。

---

## 6. 阶段 E：端到端（E8）

【做法】`src/eval_e2e.py`
- 对每个 (query, target B)：用检测器在 B 上检测（YOLO 最好的那个，以及 GDINO，作对照）→ crop → 用 E5 最好的特征模型抽特征 → 排序。
- **Top-1 定位准确率**：排第一的框和 B 中任意一个 SKU=s 的 GT 框 IoU ≥ 0.5。同时报告 Hit@5（同样的 IoU 条件）。
- 再报告一个上界：用 GT 框代替检测框（就是 E5 的结果），量化检测误差带来的损失。
- 记录端到端的单张延迟（检测 + 特征 + 排序）。
【输出】`results/E8.json`、`results/e8_demo/`（5 张可视化：query 小图 + 货架图上画出 top-1 / top-5 框）

---

## 7. 阶段 F（不做，12/6）：Metric learning 微调（E6）

> 不要实现本节。

只有在 E1、E2、E5、E8 全部完成后才做。
- 训练数据：只用 **train/val split** 照片里带 SKU 标签的 crop；test 照片的 crop 绝不能参与训练。如果 train 中的 SKU 实例太少（< 20 个 SKU 有 ≥ 2 个实例），就跳过 E6，并在报告中说明原因。
- 模型：DINOv2-S，冻结除最后 2 个 transformer block 之外的全部参数，加投影头 Linear(384→256) + L2 归一化。
- 损失：triplet，margin 0.2，batch-hard mining；PK 采样 P=16，K=4。
- 增强：RandomResizedCrop(scale 0.7–1)、ColorJitter(0.3,0.3,0.3)、RandomPerspective(0.2)。
- 优化器：AdamW，backbone lr 1e-5，head lr 1e-3，最多 30 epoch，在 val 的 Hit@1 上 early stopping（patience 5）。
- 用 D3 的协议在 test 上评估，和冻结的 DINOv2-S 比较。
- 生成微调前后的 UMAP 图（`results/e6_umap_before.png` / `after.png`，只画 test SKU，按 SKU 着色）。
【输出】`results/E6.json`

---

## 8. 汇总与出图

`src/summarize.py`：读取 `results/E*.json`，生成：
- `results/summary.md`：每个实验一张表（Markdown），可以直接贴进报告。
- `results/figures/`：E1 PR 曲线、E2 速度-精度图、E5 柱状图、E8 示例、失败案例拼图。
- 所有图片中如果有人，用 `src/blur_people.py` 打码（用 YOLOv8n 的 COCO `person` 类检测后做高斯模糊）。

---

## 9. 执行顺序与时间预算（今天 12/3，presentation 在 12/8–12/14 那一周）

> 12/6：下表是 12/3 的原计划，已过时。剩下的顺序看文首「当前状态与范围」。

| 日期 | Agent 做 | 用户做（🛑） |
|---|---|---|
| 12/3 晚 | §1 环境，A1–A3，B1 伪标签（挂后台跑一晚） | 确认 audit 和 session |
| 12/4 上午 | B2，B3 导出 | **先**修 val 8 张（约 1 小时） |
| 12/4 下午 | B4 锁阈值 → C1、C2 立刻挂后台训练 YOLO；B5（E1，等 test_gt） | 修 test 25–30 张（可以 3 人分着修） |
| 12/5 | C3（E2），D1，D2 候选簇 | SKU 文件夹标注（40–60 个） |
| 12/6 | D3–D4（E5），D5（E4，可选），E8 | 检查失败案例 |
| 12/7 | E6（可选），§8 汇总出图 | 选 presentation 用图 |
| 12/8 起 | — | slides / 视频 / report |

**12/6 已砍**：E6、E4、YOLOv8s。E1（含切块 vs 整图）已完成；E2(v8n)、E5、E8 不能砍。

---

## 10. 给 agent 的规则
- 每完成一个阶段，在 `PROGRESS.md` 追加一条：完成了什么，关键数字，遇到的问题。
- 长时间任务（推理、训练）要输出进度条，并写日志到 `logs/`；能挂后台的就挂后台，期间准备下一阶段的代码。
- 不要为了让结果好看而在 test 上调参。任何阈值或超参都只在 val 上选。
- 遇到 OOM：先降 batch → 再降 imgsz → 再关闭切块，每次降级都写进 `PROGRESS.md`。
- 遇到 🛑 HUMAN 步骤：停下来，用简短的清单告诉用户要做什么、文件放在哪、做完后回复什么，然后等待。

---

## 11. 数据接口约定（各任务包之间只通过这些文件交接，格式不得擅自改）

| 文件 | 生产者 | 格式 |
|---|---|---|
| `data/meta_raw.csv` | WP1 | `stem,file,width,height,datetime,lat,lon,camera` |
| `data/meta.csv` | WP1 | 上面的字段 + `session,store,split,keep`（split ∈ train/val/test；keep ∈ 0/1） |
| `data/preds/<detector>/<stem>.json` | WP2、WP5 | `{"stem":str,"width":int,"height":int,"boxes":[[x1,y1,x2,y2],...],"scores":[...],"time_s":float}`；**原图像素坐标**，xyxy。`<detector>` 例如 `gdino_raw`（低阈值原始输出）、`gdino_tiled`、`yolov8n` |
| `data/pseudo/` | WP2 | 指向 `data/preds/gdino_raw/`（软链接或直接用同一目录） |
| `data/annotations/{val,test}_gt.json` | WP3（人工） | COCO 格式；`images[].file_name = "<stem>.jpg"`，宽高为原图尺寸；单类别 `{"id":1,"name":"product"}`；bbox 为 xywh 原图像素 |
| `configs/gdino.yaml` | WP4 | `prompt, box_thr, text_thr, tile, nms_iou, pseudo_thr(锁定)` |
| `data/crops/index.csv` | WP7 | `crop_id,file,stem,split,source(gt/pseudo),x1,y1,x2,y2`；crop_id = `<stem>__<source>__<idx>` |
| `data/sku_labels.csv` | WP7（人工 + 脚本） | `crop_id,sku,brand`（brand 可以为空） |
| `data/features/<model>/feats.npy` + `ids.txt` | WP8 | N×D float32，已 L2 归一化；`ids.txt` 每行一个 crop_id，顺序与矩阵行对应 |
| `results/<EXP>.json` | 各 WP | `{"exp":"E2","config":{...},"metrics":{...},"device":"...","timestamp":"..."}` |

公共代码放在 `src/common/`：`io.py`（读写上面这些格式）、`boxes.py`（IoU、NMS、坐标转换）、`device.py`、`postprocess.py`。**WP0 先把它们写好**，其他 WP 都 import 这里，不要各写一套。

**假数据（让下游不用等标签）**：WP0 生成 `data/sample/`：10 张图片、随机生成的 preds json、用 preds 拷贝出来的假 `test_gt.json`、3 个假 SKU 的 `sku_labels.csv`。所有脚本都支持 `--data-root data/sample`，先在假数据上跑通，真数据到位后只改路径。

**协作规则**
- 每个 WP 只修改自己的脚本和输出目录；要改 `src/common/` 时，先告诉 WP0 的负责人。
- 用 git，每个 WP 一个分支；合并进 main 之前必须在 `data/sample` 上跑通。
- `data/`、`runs/` 不进 git（写进 `.gitignore`），大文件通过 Drive 共享；`configs/` 和 `results/*.json` 要提交到 git。

---

## 12. 任务包（Work Packages）——可直接分配给不同人 / agent

### 依赖关系与并行车道
```
WP0 公共代码 ─┬─> WP1 数据准备 ──> WP2 GDINO 伪标签 ──> WP3 人工修正标注 🛑
              │                                              │
              │        ┌─────────────── 检测线 ──────────────┤
              │        │  WP4 E1 评估+锁阈值 ──> WP5 YOLO 蒸馏 ──> WP6 速度基准
              │        │                                      │
              │        └─────────────── 检索线 ──────────────┤
              │           WP7 crop + SKU 标注 🛑 ──> WP8 E5 检索 ──> WP9 E8 端到端
              │                                                           │
              └──────────────────────────────────────> WP10 E6（不做） ── WP11 汇总出图
```
- **关键路径**：WP1 → WP2 → WP3（人工）→ WP4 → WP5 → WP9 → WP11。
- **人工标注的顺序**：WP3 里**先修 val 的 8 张**，WP4 就能马上锁定 pseudo_thr，YOLO 也能尽早开始训练；**再修 test 的 25–30 张**，修 test 的同时 YOLO 在后台训练。
- 在上游没完成之前，每个 WP 都可以先**用 mock 数据写代码和测试**：用 `--limit 5` 跑出 5 张图的 GDINO 结果，或者按 §11 的格式手写一个 2–3 张图的假 GT。上游一完成就直接接上真数据。
- 建议使用 git：每个 WP 一个分支，完成后合进 `main`，并在 `PROGRESS.md` 记录。

---

### WP0 公共代码与环境（约 1 小时，最先做）
- **依赖**：无
- **交付**：`requirements.txt`、`src/common/{io,boxes,device,postprocess}.py`、`configs/hw.yaml`（自动生成）、`tests/test_common.py`（IoU、NMS、COCO↔xyxy 转换的单元测试）
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §1、§3 B2 和 §11。实现 WP0：建立目录结构，编写 requirements.txt 和 src/common 下的四个模块，严格遵守 §11 的文件格式；device.py 要按 §1.1 自动生成 configs/hw.yaml；为 boxes.py 和 io.py 写 pytest 单元测试并确保通过。完成后在 PROGRESS.md 记录。

### WP1 数据准备（约 1–2 小时，其中人工确认约 15 分钟）
- **依赖**：WP0；用户已把 standardized_images 解压到 `data/raw/`
- **交付**：`data/images/`、`data/images_1600/`、`data/meta.csv`、`results/audit_contact_sheet.jpg`、`results/sessions.md`
- **🛑 人工**：确认要剔除的图片（写进 `data/exclude.txt`）；确认 session → store 的对应关系
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §2（A1–A3）和 §11。实现 WP1：src/prepare_images.py、src/audit.py、src/make_splits.py。图片已经是带 EXIF 的 JPG，不需要转 HEIC。先跑 A1；A1 完成后立刻告诉我可以开始 WP2。A2 生成 audit 拼图，A3 按拍摄时间（和 GPS，如果有）切分 session，生成 results/sessions.md（每个 session：时间范围、张数、缩略图路径），然后停下来等我确认剔除列表和店名，再写入最终的 meta.csv。

### WP2 Grounding DINO 伪标签（代码约 1 小时 + 推理挂后台）
- **依赖**：WP1 的 A1（**不需要等** A2/A3）
- **交付**：`data/preds/gdino_raw/*.json`（全部图片，低阈值，切块 + 整图）（12/6：没有单独的 `gdino_full/`，见文首「当前状态」）、`logs/gdino_infer.log`、`results/b1_preview/`（10 张画框预览图）
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §3 B1、B2 和 §11。实现 WP2：src/gdino_infer.py，使用 HF transformers 的 IDEA-Research/grounding-dino-tiny。先检查已安装的 transformers 版本对应的 post_process_grounded_object_detection 参数名。先用 --limit 5 试跑，把画框预览图给我看，确认坐标正确（框对得上商品）后，再对 data/images 的全部图片跑完整推理（切块 + 整图，低阈值 0.15），支持 --resume，记录每张图的耗时，最后输出 data/preds/gdino_raw。OOM 时按 §10 的规则降级并记录。另外用整图、不切块的方式再跑一份，输出到 data/preds/gdino_full，用于 ablation。

### WP3 人工修正标注（约 4–6 小时人工，可以几个人分着标）
- **依赖**：WP1 完成（需要 split）+ WP2 完成
- **交付**：`data/annotations/val_gt.json`（8 张）、`data/annotations/test_gt.json`（25–30 张）、`results/annotation_time.txt`
- **分工提示**：test 图片可以按 session 分给多人各标一部分，最后用 `src/merge_coco.py` 合并（agent 负责写这个合并脚本，并检查 image id / annotation id 不冲突）。
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §3 B3 和 §11。实现 WP3 的工具部分：src/export_for_annotation.py（从 val 抽 8 张、从 test 抽 25–30 张，覆盖所有 session，用 box_thr=0.25 + B2 过滤后的 GDINO 结果作为预标注，导出成可以导入 CVAT 的 COCO json，并把对应图片单独复制到 annotation_pack/ 方便上传）、ANNOTATION_GUIDE.md（标注规则和 CVAT 导入导出步骤）、src/merge_coco.py、src/check_gt.py（检查格式、坐标越界、空图片、每张图的框数统计）。完成后停下来，告诉我标注包在哪里。

### WP4 E1：阈值选择 + 老师评估（约 1–2 小时） ✅ 已完成
- **依赖**：WP3
- **交付**：`src/eval_det.py`（通用检测评估，读 §11 格式的 preds + COCO GT）、锁定好的 `configs/gdino.yaml`、`results/E1.json`、`results/e1_pr.png`、`results/e1_examples/`
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §3 B4、B5 和 §11。实现 WP4：src/eval_det.py（P/R/F1 用 IoU 0.5 贪心匹配；mAP@0.5 和 mAP@0.5:0.95 用 pycocotools；输入是任意 data/preds/<detector>/ 目录 + 一个 COCO GT 文件）。在 val_gt 上扫描 box_thr，选 F1 最高的阈值写进 configs/gdino.yaml 作为 pseudo_thr 并锁定；然后在 test_gt 上报告全部阈值的结果、PR 曲线、切块 vs 不切块的对比，以及 3 个成功、3 个失败的可视化案例（TP 绿、FP 红、FN 黄）。不允许用 test 选阈值。

### WP5 E2：YOLO 蒸馏（代码约 1 小时 + 训练挂后台 1–3 小时）
- **依赖**：WP4（已完成，pseudo_thr 0.25 已锁定），可以直接开始。
- **交付**：`data/yolo/`、`runs/v8n_pseudo/`、`data/preds/yolov8n/*.json`（test 上的预测，§11 格式）、`results/E2.json`
- **不做**：YOLOv8s、其他阈值的伪标签、切图训练、Colab notebook（除非本地训不动）
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §4 和 §11。实现 WP5：src/build_yolo_dataset.py（train 用 train split 的伪标签，val 用 val split 的伪标签，test 不进入数据集；图片用 images_1600 并按比例缩放坐标）；按 configs/hw.yaml 的档位训练 YOLOv8n（只训 v8n，伪标签阈值用锁定的 pseudo_thr）；训练结束后在 val_gt 上按 F1 选 conf 阈值，再对 test 图片预测，把结果按 §11 格式写到 data/preds/yolov8n/（坐标换算回原图）；用 src/eval_det.py --no-filter 在 test_gt 上评估，和 E1 锁定阈值下的 GDINO（切块、只用整图）放在同一张表里。

### WP6 速度基准（约 1 小时）
- **依赖**：WP2 的代码 + WP5 的权重
- **交付**：`src/benchmark_speed.py`、`results/E2_speed.json`、`results/e2_speed_vs_map.png`
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §4 C3。实现 WP6：在同一台机器上，batch=1，warmup 10 次，对 test 的 50 张图测平均延迟和 p90 延迟（包含预处理和后处理），对象包括 GDINO 整图、GDINO 切块、YOLOv8n；同时报告参数量和权重文件大小。把结果和 E1/E2 的 mAP 合起来画速度-精度图（x 轴为对数坐标）。

### WP7 crop 生成 + SKU 标注（代码约 1–2 小时 + 人工约 3–4 小时） ✅ 已完成（12/7，人工 30 分钟）
> 12/7 实现和下面原文的不同：(1) crop 从 `images_1600` 裁，长边最大 384 px，`index.csv` 的框仍是原图像素；(2) 候选不做全局聚类：试跑发现同一商品在不同照片间的 DINOv2 相似度（0.6–0.8）和不同商品但包装风格相似的相似度差不多，全局聚类只会把同一张照片里的同款聚在一起。改为以 GT crop 分组为锚、在同一家店的其他照片里取最像的 40 个 crop，交给人挑；(3) `build_sku_index` 额外列出 target 图里可能漏标的同款 GT crop。用法见 `SKU_LABELING_GUIDE.md`。
- **依赖**：WP3（GT crop 需要 test_gt）+ WP2（query 候选用的伪标签 crop）。**可以提前**：在伪标签 crop 上先把聚类和候选文件夹导出的流程跑通。
- **交付**：`data/crops/`、`data/crops/index.csv`、`data/sku_candidates/`、`SKU_LABELING_GUIDE.md`、（人工完成后）`data/sku/`、`data/sku_labels.csv`、`results/sku_stats.md`
- **🛑 人工**：从候选簇中挑出 40–60 个 SKU 并修正（规则见 §5 D2）
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §5 D1、D2 和 §11。实现 WP7：src/make_crops.py（GT crop 来自 test_gt；伪标签 crop 来自其他图片，阈值用 pseudo_thr；四周扩 5% 边距，短边 < 32px 的跳过）；src/propose_sku_clusters.py（用 DINOv2-S 抽特征，cosine 距离做 agglomerative 聚类，只保留跨越 ≥3 张不同照片的簇，按簇导出到 data/sku_candidates/<cluster_id>/，并生成一个 index.html 方便浏览）；SKU_LABELING_GUIDE.md；src/build_sku_index.py（读取 data/sku/<sku>/ 文件夹，生成 sku_labels.csv，并检查每个 SKU 是否满足：在至少一张 test GT 图中出现，且另外有一张照片可以提供 query；输出不满足的 SKU 列表）。导出候选后停下来，等我标注完成。

### WP8 E5 冻结特征检索（约 2–3 小时；E4 不做）
- **依赖**：WP7。**可以提前**：把特征抽取和检索评估代码写好，用伪标签 crop 加上自己造的 3 个小 SKU 测试跑通。
- **交付**：`src/extract_features.py`、`src/eval_retrieval.py`（E5/E6/E8 共用）、`data/features/{clip_b32,dinov2_s,dinov2_b}/`、`results/E5.json`、`results/e5_confusions/`
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §5 D3–D4 和 §11。实现 WP8：src/extract_features.py（支持 clip_b32 / dinov2_s / dinov2_b，crop 先保持比例 pad 成正方形，输出 L2 归一化后的特征，按 §11 格式缓存）；src/eval_retrieval.py（严格按照 D3 协议：query 来自照片 A，target 是包含该 SKU 的 test GT 图 B，B≠A，gallery 是 B 中的全部 GT crop；指标为 Hit@1、Hit@5、mAP，以及同品牌混淆率；接口设计成可以接收任意的“框来源 + 特征模型”，方便 WP9 复用）。跑 E5 三个模型，并输出失败案例三联图。不做 E4。

### WP9 E8 端到端（约 1–2 小时）
- **依赖**：WP5（YOLO 在 test 上的预测）+ WP8
- **交付**：`src/eval_e2e.py`、`results/E8.json`、`results/e8_demo/`
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §6。实现 WP9：复用 eval_retrieval.py，把 gallery 换成检测器在 target 图上的预测框（分别用最好的 YOLO 和锁定阈值下的 GDINO），特征用 E5 最好的模型；指标为 Top-1 定位准确率（top-1 框与该 SKU 任一 GT 框 IoU ≥ 0.5）和 Hit@5，并把 GT 框的结果（即 E5）作为上界一起报告；测端到端单张延迟；输出 5 张 demo 可视化。

### WP10 E6 metric learning ❌ 不做（12/6）
> 不要实现。以下保留原文仅供参考。
- **依赖**：WP8；train/val 照片中要有足够多带 SKU 标签的 crop（不够就按 §7 的条件跳过）
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §7。先检查 train/val 照片中 SKU 实例的数量是否满足条件，不满足就写进 PROGRESS.md 并停止；满足则实现 src/train_metric.py，按 §7 的配置训练，用 eval_retrieval.py 在 test 上评估，并输出微调前后的 UMAP 图。

### WP11 汇总与出图（约 1–2 小时）
- **依赖**：所有已完成的 WP。E1 的结果在 `results/e1/`（`E1_report.md`、`test_thr.csv`、`test_ablation.csv`、`pr_curve.png`），不是 `results/E1.json`；E4、E6、v8s 在表里直接写「不做」。
- **给 agent 的指令**：
  > 阅读 TRAINING_PLAN.md 的 §8。实现 src/summarize.py 和 src/blur_people.py，读取 results/E*.json，生成 results/summary.md（每个实验一张 Markdown 表）和 results/figures/（报告和 presentation 用图，统一风格、300dpi、图中人物打码）。缺失的实验在表中标注“未完成”，不要报错。

### 分工
由 Jie 决定，agent 不要自行分配。剩下的车道：检测（WP5 → WP6）、检索（WP7 → WP8）、汇合（WP9 → WP11）。

### 通用指令模板（任何 WP 都可以用）
```
阅读 TRAINING_PLAN.md（先看文首「当前状态与范围」，再看 §0、§10、§11 和 §12 中 WP<编号> 的部分）。你负责 WP<编号>。
只做 WP<编号> 列出的内容，标为「不做」的一律不做，严格遵守 §11 的文件格式，使用 src/common/ 中的函数。
如果前置依赖的真实数据还没准备好，先在 data/sample 上开发并跑通。
每完成一步就更新 PROGRESS.md；遇到 🛑 HUMAN 步骤时停下来，告诉我需要做什么。
```

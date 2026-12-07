# WP7 运行说明（给本地 coding agent）

> 读者：在 Jie 的 Mac 上执行 WP7 的 coding agent。
> 先读 `TRAINING_PLAN.md` 文首的「当前状态与范围」，再读本文件。本文件只覆盖 WP7。

## 0. 背景（一段话）
WP7 的目标是给 E5 / E8 检索实验准备 **SKU 标签**：
1. 把商品框裁成小图（crop）；
2. 用 DINOv2-S 生成"可能是同一商品"的候选；
3. **由人**整理成 `data/sku/<品牌>__<商品>/` 文件夹；
4. 脚本把文件夹转成 `data/sku_labels.csv` 并做检查。

代码已经写好并测过（分支 `wp7`），只是还没在全量数据上跑过。**你的工作是把它跑起来、核对输出、协助人工标注前后的检查，不是重写代码。**

## 1. 规则
- **不要修改** `src/common/`、`configs/gdino.yaml`（`pseudo_thr: 0.25` 已锁定）和 WP0–WP4 的脚本。
- 只有确定是 WP7 脚本的 bug 时，才修改 `src/make_crops.py`、`src/propose_sku_clusters.py`、`src/build_sku_index.py`。改完要跑 `python -m pytest -q tests`，并把改了什么、为什么告诉 Jie。
- **不要替人判断 SKU**：哪些 crop 是同一个商品，只能由人决定。你可以帮忙建文件夹、复制 Jie 指定的文件、跑检查、解释报告，但不能自己挑 crop 组成 SKU。
- 不要提交 `data/` 下的任何东西到 git（`.gitignore` 已经排除）。
- 标为「不做」的内容（E4、E6、YOLOv8s 等）一律不做。

## 2. 准备（只做一次）

### 2.1 获取代码
```bash
cd ~
git clone https://github.com/jameson475/DL-Project.git
cd DL-Project
git checkout wp7
```
repo 是 private。如果 clone 要求登录，停下来让 Jie 用 `jameson475` 账号登录 GitHub（浏览器或 `gh auth login`）。

如果 `~/DL-Project` 已经存在，就 `cd ~/DL-Project && git fetch origin && git checkout wp7 && git pull`。

### 2.2 准备数据（从 Google Drive 下载，约 20 分钟）
数据不在 repo 里。请 Jie 从 Drive 下载下面 4 个文件（默认在 `~/Downloads`），然后在 repo 根目录建一个真的 `data/` 文件夹（不要用软链接）：

| 文件 | Drive 位置 | 放到哪里 |
|---|---|---|
| 原始照片 zip（约 1.5 GB） | `COMS4995/Data/standardized_images-*.zip` | 解压进 `data/raw/` |
| `meta.csv` | `COMS4995/WP0-2/meta.csv` | `data/meta.csv`（block 切分的最终版，不要重新跑 make_splits） |
| `gdino_raw.zip` | `COMS4995/WP0-2/gdino_raw.zip` | 在 `data/preds/` 里解压 → `data/preds/gdino_raw/`（577 个 json） |
| `annotations_gt.zip` | `COMS4995/WP4/annotations_gt.zip` | 在 `data/` 里解压 → `data/annotations/{val,test}_gt.json` |

```bash
cd ~/DL-Project
[ -L data ] && rm data                      # 如果之前建过 data 软链接，先删掉（只删链接）
mkdir -p data/raw data/preds
unzip ~/Downloads/standardized_images-*.zip -d data/raw
python -m src.prepare_images                # 生成 data/images/ 和 data/images_1600/，约 10 分钟
cp ~/Downloads/meta.csv data/meta.csv
unzip ~/Downloads/gdino_raw.zip -d data/preds
unzip ~/Downloads/annotations_gt.zip -d data
```
硬盘需要约 5 GB。`prepare_images` 不会改 `data/raw/`，也不会碰 `meta.csv`。

检查：

| 路径 | 应该是 |
|---|---|
| `data/meta.csv` | 576 行 + 表头；`split` 列有 train/val/test/ood/excluded |
| `data/images_1600/` | 576 张 jpg（文件名小写，如 `img_00001.jpg`） |
| `data/preds/gdino_raw/` | 每张图一个 json |
| `data/annotations/test_gt.json` | test 人工标注：28 张图，969 个框 |

### 2.3 环境检查
用之前跑 GDINO 的 Python 环境（已装 torch、transformers、scipy、pillow、tqdm、pyyaml）：
```bash
python -m pytest -q tests          # 应为 18 passed
python -m src.common.device        # 打印 mps 或 cpu
```

## 3. 第一步：裁 crop（约 1–3 分钟）
```bash
python -m src.make_crops
```
**预期输出**（数字是大约值）：
```
[crops] gt ~950 (from 28 test GT images), pseudo ~8000–9500 (thr 0.25); skipped ... -> data/crops/index.csv
```
**检查**：
- 不应出现 `WARNING ... images missing`。如果出现，说明 `images_1600` 不全，把缺的图片名告诉 Jie。
- `data/crops/gt/` 和 `data/crops/pseudo/` 里有 jpg，随便打开几张，应该是单个商品。
- 文件名格式：`img_00542__gt__8.jpg`、`img_00106__pseudo__29.jpg`。

## 4. 第二步：生成 SKU 候选（Mac 上约 3–10 分钟）
```bash
python -m src.propose_sku_clusters
```
- 第一次运行会从 HuggingFace 下载 `facebook/dinov2-small`（约 90 MB）。
- 特征缓存在 `data/sku_candidates/_feats/`，重跑会直接复用。

**预期输出**：
```
[sku] ~9000–10000 crops (~950 GT); 150 candidates -> data/sku_candidates/index.html, click tool -> data/sku_candidates/sku_tool.html
```
**检查**：
- `data/sku_candidates/c001/ … c150/` 存在，每个里面有 `gt__*.jpg`（目标）和 `nbXX_0.xx__*.jpg`（邻居，数字是相似度）。
- 用浏览器打开 `data/sku_candidates/index.html` 和 `gt_by_image.html`，图片都能显示。
- 正常现象：DINOv2 会把包装风格相似的**不同**商品也排得很靠前（相似度 0.8+）。这不是 bug，人工挑选时会去掉。

可调参数（只在 Jie 要求时改）：
- `--k 40`：每个候选的邻居数；
- `--min-sim 0.5`：邻居的最低相似度；
- `--group-dist 0.15`：GT crop 分组的松紧；
- `--max-candidates 150`；
- `--any-store`：也在别的店里找邻居。

**跑完这一步后停下来**，告诉 Jie：候选已生成，请打开 `data/sku_candidates/sku_tool.html`，按 `SKU_LABELING_GUIDE.md` 第三节点选 SKU。

## 5. 第三步：人工整理 SKU（Jie / 组员，20 个 SKU 约 30 分钟以内）
完全按 `SKU_LABELING_GUIDE.md` 第三节来。用点选网页：

```bash
open data/sku_candidates/sku_tool.html        # Windows: start data\sku_candidates\sku_tool.html
```
（如果 `sku_tool.html` 不存在：`python -m src.sku_tool`，几秒钟，用已缓存的特征。）

要点：
- 点图片选中同一款商品，写 SKU 名字（`品牌__商品`，全小写，两个下划线），点"保存为 SKU"。
- 同一个商品、同一个口味和规格才算同一个 SKU。
- target 图里这个商品的**每一个**都要选上（卡片里 ③ 那一行）。
- 目标 30 个左右可用 SKU，最少 20 个。
- 做完点"导出 sku_selection.json"（存到 Downloads）。

**哪些图片是同一个 SKU 必须由人判断，你（agent）不能替人选、不能自动生成 sku_selection.json。** 你可以做的：打开网页、解释报告、合并几个人导出的 json（用网页的"导入"）、跑第 6 步。

## 6. 第四步：检查（每导出一次跑一次）
```bash
python -m src.build_sku_index --json ~/Downloads/sku_selection.json
```
- 先把 json 里的 SKU 写成 `data/sku/<sku>/` 文件夹（图片复制进去；在网页里被移到别的 SKU 的图会从旧文件夹删掉），再检查。
- 输出 `data/sku_labels.csv`（`crop_id,sku,brand`）和 `results/sku_stats.md`。
- 有 ERROR 时退出码为 1：SKU 名字不合法、crop 编号不存在、或同一个 crop 出现在两个 SKU 里。把 ERROR 原文告诉 Jie。
- 把报告里的三项转述给 Jie：
  1. usable SKUs 的数量；
  2. Not usable 列表和原因（缺 target 还是缺 query）；
  3. Possibly missed instances：target 图里可能漏选的同款，请人回网页确认，是同款就加进去再导出。

完成标准：
- 没有 ERROR；
- usable SKU ≥ 20（目标约 30）；
- Possibly missed instances 都已经被人看过。

## 7. 交回
请 Jie 上传到 Google Drive `COMS4995/WP7/`（没有就新建这个文件夹）：
- `sku_selection.json`：网页导出的点选结果
- `sku.zip`：整个 `data/sku/`
- `sku_labels.csv`
- `results/sku_stats.md`
- `crops.zip`：整个 `data/crops/`（WP8 要用同样的 crop 编号）
- SKU 标注用时（分钟）

代码没改就不用提交。改了的话提交到 `wp7` 分支，commit 信息写清楚改了什么，不要加任何 Co-Authored-By 行，然后 `git push`。

## 8. 常见问题
| 现象 | 处理 |
|---|---|
| `pseudo_thr is not locked yet` | `configs/gdino.yaml` 不是最新的，确认在 `wp7` 分支上 |
| `FileNotFoundError: .../annotations/test_gt.json` | 没解压 `annotations_gt.zip`（2.2） |
| `images missing` 警告 | `images_1600` 不全：确认照片都在 `data/raw/`，再跑 `python -m src.prepare_images`（只补缺的） |
| DINOv2 下载失败 | 检查网络，或者请 Jie 手动下载；不要换成别的模型 |
| MPS 报错 | 设置 `PYTORCH_ENABLE_MPS_FALLBACK=1` 后重跑；还不行就用 CPU（慢一些，大约 10–20 分钟） |
| 网页里图片不显示 | 网页要留在 `data/sku_candidates/` 里打开（它用相对路径读 `data/crops/`） |
| 换了浏览器 / 进度没了 | 进度存在浏览器里；在旧浏览器导出 json，新浏览器里点“导入” |
| `build_sku_index`：`no crop_id in file name` | 文件被改名了，文件名里要保留 `img_xxxxx__gt__N` 或 `img_xxxxx__pseudo__N` |

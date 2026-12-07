# SKU 标注说明（WP7）

E5 / E8 要回答的问题是：给一张商品小图（query），能不能在另一张货架照片（target）里找到同一个商品。
所以我们要人工整理出一批 **SKU 文件夹**：每个文件夹放同一个商品的所有 crop。

**目标：30 个左右可用的 SKU，最少 20 个。** 预计 2–3 小时，可以几个人分着做。

---

## 一、先跑脚本（在有全部图片的电脑上，约 10 分钟）

需要：`data/images_1600/`、`data/meta.csv`、`data/preds/gdino_raw/`、`data/annotations/test_gt.json`（在 Drive `COMS4995/WP4/annotations_gt.zip` 里）。

```bash
python -m src.make_crops              # 裁 crop -> data/crops/{gt,pseudo}/ 和 data/crops/index.csv
python -m src.propose_sku_clusters    # 候选 -> data/sku_candidates/index.html（第一次会下载约 90 MB 的 DINOv2-S）
```

- **GT crop**（`__gt__`）：28 张 test 标注图里的每个框，可以当 target。
- **伪标签 crop**（`__pseudo__`）：其他照片里 GDINO 在 0.25 阈值下的框，可以当 query。
- 每个候选 `c001`、`c002` …… = 一组长得一样的 GT crop（橙色框）+ 同一家店其他照片里最像的 crop（按相似度排序，数字是相似度）。

> 注意：DINOv2 会把**包装风格相似但不是同一个商品**的东西也排得很靠前（比如各种彩色零食袋，相似度 0.8 以上也很常见）。
> 候选只是帮你缩小范围，**每一张都要自己看**。

---

## 二、什么算同一个 SKU

- **同一个商品、同一个口味或规格**才算同一个 SKU。
  - 同品牌不同口味（比如辣味和原味）= **不同** SKU。
  - 同一商品的大包装和小包装 = **不同** SKU。
- 同一个商品，拍摄角度不同、有反光、部分被挡住，都算同一个 SKU。
- 被挡住或切掉一大半、认不出是哪个口味的 crop，**不要放进去**。

**优先选**：
- 在两三张不同照片里都出现的商品；
- 同品牌有好几种口味或规格并排放的商品。这种难度高，分析时更有价值，可以每种口味各做一个 SKU。

---

## 三、操作步骤（每个 SKU）

1. 用浏览器打开 `data/sku_candidates/index.html`，从上往下看候选。
2. 找到一个候选：橙色的 GT crop 是同一个商品，而且后面的邻居里有**其他照片**中的同一个商品。
3. 新建文件夹 `data/sku/<品牌>__<商品>/`。
   - 全小写，不要空格，品牌和商品之间用**两个下划线**，例如 `nissin__cup_noodle_seafood`、`horizon__organic_milk_half_gallon`。
   - 不知道品牌就只写商品名，例如 `duck_eggs_6pk`。
4. 从候选文件夹 `data/sku_candidates/c0xx/` 把属于这个商品的文件**复制**进去：
   - 是这个商品的 GT crop（`gt__...jpg`）；
   - 是这个商品的邻居（`nb..._0.xx__...jpg`）。
   - 文件名不用改，脚本会从文件名里认出 crop 编号。
5. **关键规则：target 图里这个商品的每一个都要放进来。** 打开 `data/sku_candidates/gt_by_image.html`，找到这张 test 图（例如 `img_00542`），把同一个商品的**所有** crop 都找出来，从 `data/crops/gt/` 复制进文件夹。
   - 漏掉的那个会被当成"错误答案"，检索结果就不公平了。
6. 每个 SKU 至少要有：
   - 1 个 GT crop（来自 test 标注图，当 target）；
   - 1 个**来自另一张照片**的 crop（当 query）。
7. 同一个 crop 只能放在一个 SKU 文件夹里。

如果同一个商品分散在好几个候选里，把它们复制进同一个文件夹就行。

---

## 四、检查（每做完几个就跑一次）

```bash
python -m src.build_sku_index
```

- 生成 `data/sku_labels.csv`，报告在 `results/sku_stats.md`。
- 报告里看三样：
  1. **usable SKUs** 有多少个，目标 30 个左右。
  2. **Not usable**：缺 target（没有 GT crop），或者缺 query（所有 crop 都来自 target 图本身）。补上或删掉这个文件夹。
  3. **Possibly missed instances**：target 图里没放进来、但长得很像的 GT crop。逐个看一眼：是同一个商品就复制进去，不是就不用管。
- 有 ERROR（比如一个 crop 在两个 SKU 里）时，脚本会报错，改完再跑。

---

## 五、几个人分着做

- 按 **test 图所在的店**分最省事：橙色 GT crop 的文件名里有图片编号，看 `data/meta.csv` 的 `store` 列就知道是哪家店。
  不同的店基本不会有同一个 SKU，不会撞车。
- 每个人在自己电脑上建 `data/sku/`，最后把所有文件夹合到一起，再跑一次 `build_sku_index`。如果两个人做了同一个商品，把两个文件夹合并成一个。

---

## 六、交回

放到 Drive `COMS4995/WP7/`：
- `sku.zip`：整个 `data/sku/` 文件夹
- `sku_labels.csv`、`sku_stats.md`
- `crops.zip`：整个 `data/crops/` 文件夹（WP8 抽特征要用，crop 编号必须一致）
- 用时（分钟），写进报告的人工成本

# SKU 标注说明（WP7）

E5 / E8 要回答的问题是：给一张商品小图（query），能不能在另一张货架照片（target）里找到同一个商品。
所以我们要人工整理出一批 **SKU 文件夹**：每个文件夹放同一个商品的所有 crop。

**目标：30 个左右可用的 SKU，最少 20 个。** 用点选网页，20 个 SKU 预计 30 分钟以内，也可以几个人分着做。

---

## 一、先跑脚本（在有全部图片的电脑上，约 10 分钟）

需要：`data/images_1600/`、`data/meta.csv`、`data/preds/gdino_raw/`、`data/annotations/test_gt.json`（在 Drive `COMS4995/WP4/annotations_gt.zip` 里）。

```bash
python -m src.make_crops              # 裁 crop -> data/crops/{gt,pseudo}/ 和 data/crops/index.csv
python -m src.propose_sku_clusters    # 候选 -> data/sku_candidates/index.html 和点选网页 sku_tool.html（第一次会下载约 90 MB 的 DINOv2-S）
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

## 三、操作步骤：点选网页（推荐）

`python -m src.propose_sku_clusters` 跑完后会多一个 `data/sku_candidates/sku_tool.html`（只想重新生成网页、不重算特征：`python -m src.sku_tool`）。用浏览器打开它。

每个候选一张卡片，分三行：
- ① 橙色框 = 目标：test 标注图里的这个商品；
- ② 其他照片里最像的 crop，数字是相似度。包装像的不同商品也会很高，要逐个看；
- ③ 点开"目标图里的其他商品"：同一张 test 图里所有的 GT crop。

每个 SKU 的操作：
1. **点图片**选中（绿框 + ✓），再点一次取消。鼠标停在图上，右下角显示大图。
2. 选中：① 里是这个商品的、② 里是这个商品的、③ 里是这个商品的**全部**。
   - **关键规则：target 图里这个商品的每一个都要选上**（③ 就是为这个准备的）。漏掉的那个会被当成"错误答案"，检索结果就不公平了。
3. 在输入框写 SKU 名字，点"保存为 SKU"。
   - 全小写，不要空格，品牌和商品之间用**两个下划线**，例如 `nissin__cup_noodle_seafood`；不知道品牌就只写商品名，例如 `duck_eggs_6pk`。
   - 同一个商品分散在好几个候选里：在另一张卡片里选好，写**同一个名字**保存，会合并进去。
4. 不想要的候选点"跳过"；勾选上方"隐藏已处理"只看没处理的。
5. 每个 SKU 至少要有 1 张橙色目标图 + 1 张来自**另一张照片**的图，否则网页会提醒"不能用"。
6. 同一个 crop 只能在一个 SKU 里：已在别的 SKU 里的图会变淡，并写着"已在 xxx"；再选它保存会问你要不要移过来。

进度自动存在浏览器里（同一个浏览器关掉再开还在）。顶栏显示已保存和可用的 SKU 数，下面一排是已保存的 SKU，✕ 可以删除。

做完（或做一部分）点"**导出 sku_selection.json**"，然后：

```bash
python -m src.build_sku_index --json ~/Downloads/sku_selection.json
```

它会自动建 `data/sku/<名字>/` 文件夹并把图片放进去，再做第四节的检查。可以反复导出、反复跑。

几个人分着做：每人导出自己的 json，一个人用"导入"把别人的 json 合进来（同名 SKU 会合并），再导出一份总的。

### 手动方式（不用网页时）

在 `data/sku/<名字>/` 里放 crop 图片：从 `data/sku_candidates/c0xx/` 或 `data/crops/gt/` **复制**进去，文件名不用改（脚本从文件名里认出 crop 编号）。`data/sku_candidates/gt_by_image.html` 列出每张 test 图的全部 GT crop。网页导出的和手动建的文件夹可以混用。

---

## 四、检查（每做完几个就跑一次）

```bash
python -m src.build_sku_index --json ~/Downloads/sku_selection.json   # 用网页时；手动建文件夹就不加 --json
```

- 生成 `data/sku_labels.csv`，报告在 `results/sku_stats.md`。
- 报告里看三样：
  1. **usable SKUs** 有多少个，目标 30 个左右。
  2. **Not usable**：缺 target（没有 GT crop），或者缺 query（所有 crop 都来自 target 图本身）。补上或删掉这个文件夹。
  3. **Possibly missed instances**：target 图里没放进来、但长得很像的 GT crop。逐个看一眼：是同一个商品就回网页里加上（同名保存）再导出，不是就不用管。
- 有 ERROR（比如一个 crop 在两个 SKU 里）时，脚本会报错，改完再跑。

---

## 五、几个人分着做

- 按 **test 图所在的店**分最省事：橙色 GT crop 的文件名里有图片编号，看 `data/meta.csv` 的 `store` 列就知道是哪家店。
  不同的店基本不会有同一个 SKU，不会撞车。
- 每个人在自己电脑上建 `data/sku/`，最后把所有文件夹合到一起，再跑一次 `build_sku_index`。如果两个人做了同一个商品，把两个文件夹合并成一个。

---

## 六、交回

放到 Drive `COMS4995/WP7/`：
- `sku_selection.json`：网页导出的点选结果
- `sku.zip`：整个 `data/sku/` 文件夹
- `sku_labels.csv`、`sku_stats.md`
- `crops.zip`：整个 `data/crops/` 文件夹（WP8 抽特征要用，crop 编号必须一致）
- 用时（分钟），写进报告的人工成本

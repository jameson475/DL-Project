"""WP7: a click-to-select page for making SKU labels (replaces copying files by hand).

python -m src.sku_tool            # -> data/sku_candidates/sku_tool.html (seconds; reuses the cached DINOv2-S features)

Open the page in a browser. Per candidate: click the crops that are the same product (target GT crops, crops from
other photos, and other GT crops of the target image), type a SKU name, "保存". Progress is kept in the browser
(localStorage). "导出" downloads sku_selection.json; then
    python -m src.build_sku_index --json ~/Downloads/sku_selection.json
writes data/sku/<sku>/ folders + data/sku_labels.csv and runs the usual checks.
The page only records what a person clicks: it never selects anything by itself.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.io import read_csv

PAGE = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>SKU 标注</title><style>
:root{--ink:#191919;--ink2:#666;--sel:#0a9d3a;--gt:#f47230;--bg:#f4f4f4}
*{box-sizing:border-box} body{font:14px system-ui,-apple-system,sans-serif;margin:0;color:var(--ink);background:#fff}
#bar{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
#bar b{font-size:16px} button{font:inherit;padding:5px 12px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
button.primary{background:var(--sel);border-color:var(--sel);color:#fff} button:disabled{opacity:.4;cursor:default}
main{padding:8px 16px 80px;max-width:1500px} .card{border:1px solid #ddd;border-radius:8px;padding:10px 12px;margin:14px 0}
.card.saved{border-color:var(--sel);background:#f3fbf5} .card.skipped{opacity:.45}
.card h2{font-size:15px;margin:0 0 4px;display:flex;gap:10px;align-items:baseline} .card h2 span{font-weight:400;color:var(--ink2);font-size:13px}
.lab{color:var(--ink2);font-size:12px;margin:8px 0 3px} .row{display:flex;flex-wrap:wrap;gap:6px}
.t{position:relative;width:118px;cursor:pointer;border:3px solid transparent;border-radius:4px;background:var(--bg)}
.t img{width:112px;height:112px;object-fit:contain;display:block} .t.gt{border-color:var(--gt)}
.t.on{border-color:var(--sel);box-shadow:0 0 0 2px var(--sel)} .t.on::after{content:"✓";position:absolute;top:2px;right:6px;color:#fff;background:var(--sel);border-radius:50%;width:20px;height:20px;text-align:center;line-height:20px;font-weight:700}
.t.used{opacity:.35} .t small{display:block;font-size:10px;color:var(--ink2);padding:1px 3px;word-break:break-all;line-height:1.2}
.ctl{display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap} .ctl input{font:inherit;padding:5px 8px;width:300px;border:1px solid #bbb;border-radius:6px}
.msg{font-size:12px;color:#b3261e} .ok{color:var(--sel)}
#prev{position:fixed;right:12px;bottom:12px;width:340px;height:340px;background:#fff;border:1px solid #ccc;border-radius:8px;display:none;z-index:9;padding:6px}
#prev img{width:100%;height:100%;object-fit:contain} details{margin-top:4px} summary{cursor:pointer;color:var(--ink2);font-size:12px}
#list{font-size:12px;color:var(--ink2);max-width:100%} #list span{display:inline-block;margin:2px 6px 2px 0;padding:1px 6px;border:1px solid #ccc;border-radius:10px}
#list span.bad{border-color:#e0a0a0} #list a{color:#b3261e;cursor:pointer;margin-left:4px}
</style></head><body>
<div id="bar"><b>SKU 标注</b><span id="stat"></span>
<button class="primary" onclick="exportJson()">导出 sku_selection.json</button>
<label><button onclick="document.getElementById('imp').click()">导入</button><input id="imp" type="file" accept=".json" hidden onchange="importJson(this)"></label>
<label><input type="checkbox" id="hide" onchange="render()"> 隐藏已处理</label>
<span style="color:#666;font-size:12px">点图片=选中/取消；鼠标停在图片上看大图；橙色框=目标（test 标注图）</span>
<div id="list"></div></div>
<main id="main"></main><div id="prev"><img></div>
<script>
const D = __DATA__;
const KEY = "sku_tool_v1:" + D.key;
let S = JSON.parse(localStorage.getItem(KEY) || '{"skus":{},"done":{}}');
const sel = {};                       // card id -> Set(crop ids)
const save = () => localStorage.setItem(KEY, JSON.stringify(S));
const owner = () => { const o = {}; for (const [k, v] of Object.entries(S.skus)) v.forEach(c => o[c] = k); return o; };
const stemOf = c => D.crops[c].s, isGt = c => D.crops[c].g;
function usable(ids) {               // a GT crop (target) + a crop from another photo (query)
  const gtStems = new Set(ids.filter(isGt).map(stemOf));
  return [...gtStems].some(b => ids.some(c => stemOf(c) !== b));
}
function stat() {
  const n = Object.keys(S.skus).length, u = Object.values(S.skus).filter(usable).length;
  document.getElementById("stat").innerHTML = `已保存 <b>${n}</b> 个 SKU，<b class="ok">${u}</b> 个可用（目标 ≥ 20）`;
  document.getElementById("list").innerHTML = Object.entries(S.skus).map(([k, v]) =>
    `<span class="${usable(v) ? "" : "bad"}" title="${v.join("\n")}">${k} (${v.length})<a onclick="delSku('${k}')">✕</a></span>`).join("");
}
function delSku(k) { if (confirm(`删除 SKU ${k}？`)) { delete S.skus[k]; save(); render(); } }
function thumb(card, c, extra) {
  const o = owner()[c], on = sel[card] && sel[card].has(c), cr = D.crops[c];
  return `<div class="t ${cr.g ? "gt" : ""} ${on ? "on" : ""} ${o && !on ? "used" : ""}" data-card="${card}" data-c="${c}"
    onclick="tog(this)" onmouseenter="pv('${cr.f}')" onmouseleave="pv()"><img loading="lazy" src="${cr.f}">
    <small>${extra || ""}${c}${o ? " ·已在 " + o : ""}</small></div>`;
}
function tog(el) {
  const card = el.dataset.card, c = el.dataset.c;
  sel[card] = sel[card] || new Set();
  sel[card].has(c) ? sel[card].delete(c) : sel[card].add(c);
  el.classList.toggle("on");
}
function pv(f) { const p = document.getElementById("prev"); if (!f) { p.style.display = "none"; return; } p.firstChild.src = f; p.style.display = "block"; }
function saveCard(id) {
  const ids = [...(sel[id] || [])], inp = document.getElementById("n_" + id), m = document.getElementById("m_" + id);
  const name = inp.value.trim().toLowerCase().replace(/\s+/g, "_").replace(/[^a-z0-9_\-]/g, "");
  if (!name) { m.textContent = "请输入 SKU 名字（例如 brand__product）"; return; }
  if (!ids.length) { m.textContent = "还没有选中任何图片"; return; }
  const o = owner(), clash = ids.filter(c => o[c] && o[c] !== name);
  if (clash.length && !confirm(`${clash.length} 张图已经在别的 SKU 里（${[...new Set(clash.map(c => o[c]))].join(", ")}），要移到 ${name} 吗？`)) return;
  if (S.skus[name] && !confirm(`SKU ${name} 已存在，把这些图合并进去？`)) return;
  const merged = [...new Set([...(S.skus[name] || []), ...ids])].sort();
  if (!usable(merged) && !confirm("这个 SKU 现在还不能用：需要至少 1 张橙色目标图 + 1 张来自其他照片的图。仍然保存？")) return;
  for (const c of clash) S.skus[o[c]] = S.skus[o[c]].filter(x => x !== c);
  for (const k of Object.keys(S.skus)) if (!S.skus[k].length) delete S.skus[k];
  S.skus[name] = merged;
  S.done[id] = "saved"; sel[id] = new Set(); save(); render();
}
function skip(id) { S.done[id] = S.done[id] === "skipped" ? undefined : "skipped"; save(); render(); }
function render() {
  const hide = document.getElementById("hide").checked;
  document.getElementById("main").innerHTML = D.cands.filter(k => !(hide && S.done[k.id])).map(k => `
  <div class="card ${S.done[k.id] || ""}" id="${k.id}"><h2>${k.id}<span>目标图 ${k.targets.join(", ")} · ${S.done[k.id] === "saved" ? "已保存" : S.done[k.id] === "skipped" ? "已跳过" : ""}</span></h2>
  <div class="lab">① 目标（test 标注图里的这个商品）——是同一款的点选</div><div class="row">${k.gt.map(c => thumb(k.id, c)).join("")}</div>
  <div class="lab">② 其他照片里最像的（数字=相似度，包装像的不同商品也会很高，逐个看）</div><div class="row">${k.nb.map(([c, s]) => thumb(k.id, c, s.toFixed(2) + " ")).join("")}</div>
  <details><summary>③ 目标图里的其他商品（${k.others.length}）——同一款的也必须选上</summary><div class="row">${k.others.map(c => thumb(k.id, c)).join("")}</div></details>
  <div class="ctl"><input id="n_${k.id}" placeholder="SKU 名字，例如 kimchi_brand__radish_kimchi"><button class="primary" onclick="saveCard('${k.id}')">保存为 SKU</button>
  <button onclick="skip('${k.id}')">${S.done[k.id] === "skipped" ? "取消跳过" : "跳过"}</button><span class="msg" id="m_${k.id}"></span></div></div>`).join("");
  stat();
}
function exportJson() {
  const b = new Blob([JSON.stringify({skus: S.skus}, null, 1)], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "sku_selection.json"; a.click();
}
function importJson(inp) {
  const f = inp.files[0]; if (!f) return;
  f.text().then(t => { const j = JSON.parse(t); for (const [k, v] of Object.entries(j.skus || {})) S.skus[k] = [...new Set([...(S.skus[k] || []), ...v])].sort(); save(); render(); inp.value = ""; });
}
render();
</script></body></html>"""


def build_data(rows, cands, key):
    """rows: crops/index.csv rows; cands: output of propose_sku_clusters.candidates (row indices)."""
    gt_by_img = defaultdict(list)
    for r in rows:
        if r["source"] == "gt":
            gt_by_img[r["stem"]].append(r["crop_id"])
    used, out = set(), []
    for n, c in enumerate(cands, 1):
        gt = [rows[i]["crop_id"] for i in c["gt"]]
        targets = sorted({rows[i]["stem"] for i in c["gt"]})
        nb = [(rows[i]["crop_id"], round(s, 3)) for i, s in c["nb"]]
        others = [x for t in targets for x in sorted(gt_by_img[t], key=lambda x: int(x.rsplit("__", 1)[1])) if x not in gt]
        out.append({"id": f"c{n:03d}", "targets": targets, "gt": gt, "nb": nb, "others": others})
        used.update(gt, (x for x, _ in nb), others)
    crops = {r["crop_id"]: {"f": "../" + r["file"], "s": r["stem"], "g": r["source"] == "gt"} for r in rows if r["crop_id"] in used}
    return {"key": key, "cands": out, "crops": crops}


def write_tool(out_dir, rows, cands):
    data = build_data(rows, cands, key=str(len(rows)))
    p = Path(out_dir) / "sku_tool.html"
    p.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)))
    return p


def main():
    from src.propose_sku_clusters import candidates
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--group-dist", type=float, default=0.15)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--min-sim", type=float, default=0.5)
    ap.add_argument("--max-candidates", type=int, default=150)
    ap.add_argument("--any-store", action="store_true")
    a = ap.parse_args()
    root = Path(a.data_root)
    rows = read_csv(root / "crops" / "index.csv")
    cache = root / "sku_candidates" / "_feats"
    ids = (cache / "ids.txt").read_text().split() if (cache / "ids.txt").exists() else None
    if ids != [r["crop_id"] for r in rows]:
        raise SystemExit("feature cache missing or out of date: run python -m src.propose_sku_clusters first")
    F = np.load(cache / "dinov2_s.npy")
    store = None if a.any_store else {r["stem"]: r["store"] for r in read_csv(root / "meta.csv")}
    cands = candidates(rows, F, a.group_dist, a.k, a.min_sim, store=store)[: a.max_candidates]
    p = write_tool(root / "sku_candidates", rows, cands)
    print(f"[sku_tool] {len(cands)} candidates -> {p}  (open it in a browser)")


if __name__ == "__main__":
    main()

"""WP11: one summary of every experiment + report figures (TRAINING_PLAN §4 F).

python -m src.summarize [--results results] [--no-blur]

Reads (anything missing is marked "not available" in the tables, never an error):
  results/e1/{test_ablation.csv,pr_curve.csv}         E1  teacher (Grounding DINO) on the 28 test GT images
  results/E2.json, results/E2_speed.json             E2  YOLOv8n student vs teacher; speed on a T4 (WP6)
  results/E5.json                                    E5  frozen-feature retrieval on the 35 SKU pairs
  results/E8.json, results/e8_live/E8.json           E8  end-to-end detection + retrieval (cached / live CPU)
  results/annotation_time.txt, data-free WP7 numbers  human cost
Writes results/summary.md and results/figures/*.png (300 dpi, one style; people blurred in photo figures).
"""
import argparse, csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
from PIL import Image  # noqa: E402

# reference categorical palette (light), validated for 3 series: blue, orange, aqua; text inks
C = ["#257de0", "#f47230", "#00b894"]
# colour follows the entity in every figure: student blue, teacher full image orange, teacher tiled aqua,
# GT-box reference neutral grey
COL = {"yolov8n": C[0], "gdino_full": C[1], "gdino_tiled": C[2], "gdino_raw": C[2], "full": C[1], "tiled": C[2],
       "gt_reference": "#8a8a8a"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NA = "not available"
ENC = {"clip_b32": "CLIP ViT-B/32", "dinov2_s": "DINOv2-S/14", "dinov2_b": "DINOv2-B/14"}
DONT = "not done (out of scope)"
# WP7 numbers (sku_stats.md v2 on Drive COMS4995/WP7/v2_rule3_fixed; PROGRESS 12/7)
WP7 = {"skus": 20, "crops": 87, "pairs": 35, "minutes": 30}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
        "lines.linewidth": 2,
    })


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def cload(p):
    try:
        return list(csv.DictReader(open(p)))
    except OSError:
        return None


def pct(x, n=1):
    return NA if x is None else f"{100 * x:.{n}f}%"


def f3(x):
    return NA if x is None else f"{x:.3f}"


def table(head, rows, left=1):
    """Markdown table; the first `left` columns are text (left-aligned), the rest numbers (right-aligned)."""
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i < left else "---:" for i in range(len(head))) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


# ---------------------------------------------------------------- experiments
def e1(R, F):
    abl = cload(R / "e1" / "test_ablation.csv")
    L = ["## E1 — Grounding DINO teacher on the test GT", ""]
    if not abl:
        return L + [f"_{NA}_ (run `python -m src.run_e1`)", ""], None
    name = {"tiled": "3×3 tiles + full image", "full": "full image only"}
    L += ["28 test images / 969 human-corrected boxes; IoU 0.5. Each setting uses its own threshold chosen on the "
          "8 val images. AP is computed on all boxes ≥ 0.10. s/img measured on the Mac (MPS) during WP2.", ""]
    L += table(["Setting", "Thr (val)", "P", "R", "F1", "AP50", "AP50:95", "boxes/img", "s/img"],
               [[name.get(r["setting"], r["setting"]), r["box_thr"], f3(float(r["precision"])), f3(float(r["recall"])),
                 f3(float(r["f1"])), f3(float(r["ap50_at_min_thr"])), f3(float(r["map_at_min_thr"])),
                 r["boxes_per_img"], r["sec_per_img"]] for r in abl])
    thr = {r["setting"]: float(r["box_thr"]) for r in abl}
    L += ["", "- Pseudo-labels for E2 use the tiled setting at the locked **0.25** (chosen on val). On test, 0.15 "
          "would have been better (F1 0.682); reported as an oracle only, not used.",
          "- Tiling does not pay off here: full image only has higher F1 and AP and is ~9× faster.", ""]

    pr = cload(R / "e1" / "pr_curve.csv")
    fig = None
    if pr:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        for i, src in enumerate(["tiled", "full"]):
            pts = sorted(((float(r["recall"]), float(r["precision"]), float(r["box_thr"])) for r in pr
                          if r["sources"] == src), key=lambda p: -p[2])        # trace the curve by threshold
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COL[src], label=name[src])
            op = min(pts, key=lambda p: abs(p[2] - thr.get(src, -1)))
            ax.plot(op[0], op[1], "o", ms=7, color=COL[src], mec="white", mew=1.5, zorder=3)
            ax.annotate(f"val-chosen thr {op[2]:g}", (op[0], op[1]), xytext=(8, 8) if src == "full" else (-8, -16),
                        textcoords="offset points", ha="left" if src == "full" else "right", fontsize=8, color=INK)
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1),
               title="E1 · Teacher precision–recall on test (IoU 0.5)")
        ax.legend(loc="lower left")
        fig.savefig(F / "fig1_e1_pr.png")
        plt.close(fig)
        fig = "fig1_e1_pr.png"
    return L, fig


def e2(R, F):
    d, sp = jload(R / "E2.json"), jload(R / "E2_speed.json")
    L = ["## E2 — YOLOv8n student vs teacher (WP5) and speed (WP6)", ""]
    if not d:
        return L + [f"_{NA}_", ""], None
    M = d["metrics"]["models"]
    S = (sp or {}).get("metrics", {})
    hw = (sp or d).get("device", {}).get("hardware", "?")
    name = {"yolov8n": "YOLOv8n (student)", "gdino_full": "GDINO full image", "gdino_tiled": "GDINO 3×3 tiles + full"}
    rows = []
    for k in ["yolov8n", "gdino_full", "gdino_tiled"]:
        m, s = M.get(k), S.get(k, {})
        if not m:
            continue
        rows.append([name[k], m["conf"], f3(m["precision"]), f3(m["recall"]), f3(m["f1"]), f3(m["ap50"]), f3(m["map"]),
                     f"{s['parameters'] / 1e6:.1f} M" if s.get("parameters") else NA,
                     f"{s['weight_file_bytes'] / 1e6:.1f} MB" if s.get("weight_file_bytes") else NA,
                     f"{s['mean_ms']:.0f} / {s['p90_ms']:.0f}" if s.get("mean_ms") else NA])
    L += [f"Same 28 test images. Conf = operating threshold chosen on val. Latency: batch 1, FP32, {hw}, 50 test "
          "images, including JPEG decode, pre- and post-processing.", ""]
    L += table(["Model", "Conf (val)", "P", "R", "F1", "AP50", "AP50:95", "Params", "Weights", "Mean / p90 ms"], rows)
    L += ["", "- YOLOv8s: " + DONT + ".",
          "- AP floors differ: YOLO AP uses boxes ≥ 0.001, teacher AP boxes ≥ 0.10 (the WP4 setting); a lower floor can "
          "only add to AP, so the AP comparison may favour YOLO. P/R/F1 at the operating thresholds are directly "
          "comparable.",
          ""]
    y, g = M.get("yolov8n"), M.get("gdino_full")
    if y and g and S.get("yolov8n", {}).get("parameters") and S.get("gdino_full", {}).get("parameters"):
        L[-1:] = [f"- Student vs full-image teacher: {S['gdino_full']['parameters'] / S['yolov8n']['parameters']:.0f}× "
                  f"fewer parameters, {S['gdino_full']['mean_ms'] / S['yolov8n']['mean_ms']:.1f}× lower mean latency, "
                  f"AP50 {y['ap50']:.3f} vs {g['ap50']:.3f}, recall {y['recall']:.3f} vs {g['recall']:.3f} at the "
                  "val-chosen thresholds.", ""]

    fig = None
    pts = [(k, S[k]["mean_ms"], M[k]["ap50"]) for k in ["yolov8n", "gdino_full", "gdino_tiled"] if k in S and k in M]
    if pts:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        off = {"yolov8n": (0, -14, "center", "top"), "gdino_full": (0, 12, "center", "bottom"),
               "gdino_tiled": (0, -14, "center", "top")}
        for k, ms, ap in pts:
            ax.plot(ms, ap, "o", ms=9, color=COL[k], mec="white", mew=1.5, zorder=3)
            dx, dy, ha, va = off[k]
            ax.annotate(f"{name[k]}\n{S[k]['parameters'] / 1e6:.1f} M params", (ms, ap), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=va, fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set(xlabel=f"Mean latency per image (ms, log scale, {hw})", ylabel="AP50 on test",
               xlim=(min(p[1] for p in pts) / 2, max(p[1] for p in pts) * 2), ylim=(0, 0.8),
               title="E2 · Speed vs accuracy")
        fig.savefig(F / "fig2_e2_speed_accuracy.png")
        plt.close(fig)
        fig = "fig2_e2_speed_accuracy.png"
    return L, fig


def e5(R, F):
    d = jload(R / "E5.json")
    L = ["## E5 — Frozen-feature product retrieval (WP8)", ""]
    if not d:
        return L + [f"_{NA}_", ""], None
    name = ENC
    M = d["metrics"]
    L += [f"{WP7['pairs']} (query, target) pairs over {WP7['skus']} SKUs; the gallery is every GT crop of the target "
          "photo; cosine similarity of L2-normalised embeddings, no training.", ""]
    L += table(["Encoder", "Hit@1", "Hit@5", "mAP", "top-1 errors"],
               [[name.get(k, k), f"{pct(m['Hit@1'])} ({round(m['Hit@1'] * m['n_pairs'])}/{m['n_pairs']})",
                 pct(m["Hit@5"]), pct(m["mAP"]), m.get("top1_errors", NA)] for k, m in M.items()])
    L += ["", "- E4 (sliding-window baseline without detection) and E6 (DINOv2 fine-tuning): " + DONT + ".",
          "- Queries come from the neighbouring photo of the same shelf, so this measures re-finding a product from "
          "another view of the same shelf, not cross-store retrieval. With 35 pairs one pair is 2.9 points.", ""]
    keys = [k for k in ["clip_b32", "dinov2_s", "dinov2_b"] if k in M]
    mets = ["Hit@1", "Hit@5", "mAP"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    w = 0.26
    for i, k in enumerate(keys):
        xs = [j + (i - 1) * w for j in range(len(mets))]
        vals = [M[k][m] for m in mets]
        ax.bar(xs, vals, w, color=C[i], edgecolor="white", linewidth=1.5, label=name[k])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{100 * v:.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(mets)), mets)
    ax.set(ylim=(0, 1.08), ylabel="Score (%)", title=f"E5 · Retrieval with frozen features ({WP7['pairs']} pairs)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.savefig(F / "fig3_e5_retrieval.png")
    plt.close(fig)
    return L, "fig3_e5_retrieval.png"


def e8(R, F):
    d, live = jload(R / "E8.json"), jload(R / "e8_live" / "E8.json")
    L = ["## E8 — End-to-end: detect on the shelf photo, then retrieve (WP9)", ""]
    d = d or live
    if not d:
        return L + [f"_{NA}_", ""], None
    c, M = d["config"], d["metrics"]
    LM = (live or {}).get("metrics", {})
    name = {"gt_reference": "GT boxes (upper bound)", "yolov8n": f"YOLOv8n @ {c.get('yolo_conf')}",
            "gdino_raw": f"GDINO tiles + full @ {c.get('gdino_conf')}"}
    L += [f"Retrieval encoder {ENC.get(c.get('model'), c.get('model'))} (picked after looking at E5 on test → exploratory). The detector's "
          "boxes on the target photo form the gallery; a hit needs IoU ≥ 0.5 with a box of the query's SKU. "
          "Latency: live run on CPU, per (query, shelf photo), detection + crop + encode + rank, query feature "
          "precomputed.", ""]
    rows = []
    for k in ["gt_reference", "yolov8n", "gdino_raw"]:
        m = M.get(k)
        if not m:
            continue
        lm = LM.get(k, {})
        lat = f"{lm['mean_latency_s']:.2f} / {lm['p90_latency_s']:.2f}" if lm.get("mean_latency_s") else "—"
        rows.append([name[k], pct(m["Hit@1"]), pct(m["Hit@5"]), m.get("empty_galleries", "—"), lat])
    L += table(["Detector", "Hit@1", "Hit@5", "empty galleries", "Mean / p90 s (CPU)"], rows)
    if live and any(abs(live["metrics"][k]["Hit@1"] - M[k]["Hit@1"]) > 1e-9 for k in M if k in live["metrics"]):
        L += ["", "- Note: the live run's hit rates differ from the cached run."]
    if "yolov8n" in M and "gdino_raw" in M:
        L += ["", f"- Going from GT boxes to detected boxes costs {100 * (M['gt_reference']['Hit@1'] - M['yolov8n']['Hit@1']):.1f} "
              f"Hit@1 points with YOLOv8n and {100 * (M['gt_reference']['Hit@1'] - M['gdino_raw']['Hit@1']):.1f} with the "
              "teacher: detection, not retrieval, is the bottleneck."]
    L += ["- GDINO here is the pseudo-label setting (tiles + full image, 0.25). E1 shows the full-image setting "
          "would be both more accurate and much faster; it was not run end-to-end.",
          "- CPU latency (E8) and T4 latency (E2) come from different machines; do not compare them across tables.", ""]

    keys = [k for k in ["gt_reference", "yolov8n", "gdino_raw"] if k in M]
    mets = ["Hit@1", "Hit@5"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    w = 0.26
    short = {"gt_reference": "GT boxes", "yolov8n": "YOLOv8n", "gdino_raw": "GDINO (tiles + full)"}
    for i, k in enumerate(keys):
        xs = [j + (i - 1) * w for j in range(len(mets))]
        vals = [M[k][m] for m in mets]
        ax.bar(xs, vals, w, color=COL[k], edgecolor="white", linewidth=1.5, label=short[k])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, f"{100 * v:.0f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(mets)), mets)
    ax.set(ylim=(0, 1.08), ylabel="Score (%)", title="E8 · End-to-end retrieval (DINOv2-S features)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.savefig(F / "fig4_e8_end_to_end.png")
    plt.close(fig)
    return L, "fig4_e8_end_to_end.png"


def montage(paths, out, model, cols=2, width=1400):
    """Grid of images (people blurred first). -> number of people blurred, or None without a blur model."""
    ims, n = [], None
    for p in paths:
        im = Image.open(p).convert("RGB")
        if model is not None:
            from src.blur_people import blur_image
            im, k = blur_image(im, model)
            n = (n or 0) + k
        ims.append(im)
    cw = width // cols
    tiles = [im.resize((cw, round(im.height * cw / im.width))) for im in ims]
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    H = sum(max(t.height for t in r) for r in rows)
    sheet, y = Image.new("RGB", (width, H), "white"), 0
    for r in rows:
        for j, t in enumerate(r):
            sheet.paste(t, (j * cw, y))
        y += max(t.height for t in r)
    sheet.save(out, dpi=(300, 300))
    return n


def human_cost(R):
    rows = cload(R / "annotation_time.txt")
    L = ["## Human cost", ""]
    det = sum(int(r["minutes"]) for r in rows) if rows else None
    n_img = sum(int(r["n_images"]) for r in rows) if rows else None
    L += table(["Task", "Amount", "Minutes"],
               [["Box correction (WP3, val + test)", f"{n_img} images" if n_img else NA, det if det else NA],
                ["SKU labeling (WP7)", f"{WP7['skus']} SKUs / {WP7['crops']} crops", WP7["minutes"]]])
    L += ["", "Box correction times are estimates of 30 min per pack (`results/annotation_time.txt`). No box of the "
          "299 training images was drawn by hand: they are teacher pseudo-labels.", ""]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-blur", action="store_true", help="skip person blurring (needs ultralytics + yolov8n.pt)")
    a = ap.parse_args()
    R = Path(a.results)
    F = R / "figures"
    F.mkdir(parents=True, exist_ok=True)
    style()

    model = None
    if not a.no_blur:
        from src.blur_people import load_model
        model = load_model()

    secs, figs = [], []
    for fn in (e1, e2, e5, e8):
        L, fig = fn(R, F)
        secs.append(L)
        if fig:
            figs.append(fig)
    for src, out, cap in [(R / "e8_demo", "fig5_e8_examples.jpg", "E8 examples (query left; top-5 boxes, orange = top-1)"),
                          (R / "e5_confusions", "fig6_e5_failures.jpg", "E5 top-1 failures")]:
        paths = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:6] if src.is_dir() else []
        if paths:
            n = montage(paths, F / out, model)
            figs.append(out)
            print(f"[summary] {out}: {len(paths)} images, " + ("people not blurred (--no-blur)" if n is None else f"{n} person(s) blurred"))
        else:
            secs.append([f"- {cap}: {NA} (no images in {src})", ""])

    E1 = cload(R / "e1" / "test_ablation.csv") or []
    E2 = (jload(R / "E2.json") or {}).get("metrics", {}).get("models", {})
    E5 = (jload(R / "E5.json") or {}).get("metrics", {})
    E8 = (jload(R / "E8.json") or {}).get("metrics", {})
    best5 = max(E5.items(), key=lambda kv: kv[1]["Hit@1"]) if E5 else None
    full = next((r for r in E1 if r["setting"] == "full"), None)
    ov = [["E1 teacher detection", "done" if E1 else NA,
           f"F1 {float(full['f1']):.3f} (full image @ {full['box_thr']})" if full else ""],
          ["E2 YOLOv8n student", "done" if E2 else NA,
           f"F1 {E2['yolov8n']['f1']:.3f}, AP50 {E2['yolov8n']['ap50']:.3f}" if "yolov8n" in E2 else ""],
          ["E2 YOLOv8s", DONT, ""], ["E3 / E7 / text queries", DONT, ""],
          ["E4 sliding-window retrieval", DONT, ""],
          ["E5 frozen retrieval", "done" if E5 else NA,
           f"best Hit@1 {pct(best5[1]['Hit@1'])} ({ENC.get(best5[0], best5[0])})" if best5 else ""],
          ["E6 DINOv2 fine-tuning", DONT, ""],
          ["E8 end-to-end", "done" if E8 else NA,
           f"Hit@1 YOLOv8n {pct(E8['yolov8n']['Hit@1'])} vs GT boxes {pct(E8['gt_reference']['Hit@1'])}"
           if "yolov8n" in E8 else ""]]
    L = ["# Results summary", "", "Generated by `python -m src.summarize` from the files in `results/`. "
         "Figures: `results/figures/` (300 dpi).", ""]
    L += table(["Experiment", "Status", "Headline"], ov, left=3) + [""]
    for s in secs:
        L += s
    L += human_cost(R)
    L += ["## Figures", ""] + [f"- `figures/{f}`" for f in figs] + [""]
    (R / "summary.md").write_text("\n".join(L))
    print(f"[summary] {R / 'summary.md'}; {len(figs)} figures in {F}")


if __name__ == "__main__":
    main()

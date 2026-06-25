#!/usr/bin/env python
"""Illustration figures for the project walkthrough — clean, high-DPI, no text
overflow, no busy gridlines. Labels are numeric / short Latin (Arabic captions
live in the HTML). Outputs -> artifacts/research/reports/figures/ar_*.png
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "research" / "reports" / "figures"
BLUE, GREEN, GOLD, RED, INK, GREY, PURP = "#2f6fb0", "#3a8a52", "#bf922a", "#b04a4a", "#1f2733", "#9aa3b2", "#8a5ab0"
plt.rcParams.update({"font.size": 11, "figure.dpi": 200, "savefig.bbox": "tight",
                     "savefig.facecolor": "white", "axes.axisbelow": True})


def box(ax, x, y, w, h, t, fc, ec=None, fs=10, tc=INK, va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.10",
                                fc=fc, ec=ec or INK, lw=1.4))
    ax.text(x + w / 2, y + (h - 0.18 if va == "top" else h / 2), t, ha="center",
            va=("top" if va == "top" else "center"), fontsize=fs, color=tc, linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, c=INK):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.8, color=c))


def clean(ax, ylog=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="y", which="major", alpha=0.22, lw=0.8)
    if ylog:
        ax.grid(False, which="minor")


# ---------------- illustrative example ----------------
def fig_example():
    fig, ax = plt.subplots(figsize=(9.0, 2.9)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4)
    box(ax, 0.3, 1.1, 2.6, 1.8, "Drug A\n+\nDrug B", "#e9f1fb", BLUE, 12)
    box(ax, 4.3, 0.9, 3.0, 2.2, "DDI model\n(this project)", "#eaf6ee", GREEN, 11.5)
    arrow(ax, 3.0, 2.0, 4.3, 2.0)
    box(ax, 8.7, 0.5, 3.0, 3.0,
        "ranked side effects\n\nHemorrhage   0.81\nHypotension  0.44\nArrhythmia   0.30\n…  (of 12,725)",
        "#fdf6e6", GOLD, 9.5)
    arrow(ax, 7.3, 2.0, 8.7, 2.0)
    ax.set_title("How it works: a drug pair in → a ranked list of side effects out", fontsize=12, weight="bold")
    fig.savefig(OUT / "ar_example.png"); plt.close(fig)


# ---------------- real example from the data ----------------
def fig_real_example():
    fig, ax = plt.subplots(figsize=(10.0, 4.4)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 6.4)
    ax.set_title("A real pair from TWOSIDES: Aspirin + Simvastatin", fontsize=13, weight="bold")
    box(ax, 0.3, 2.5, 2.6, 1.6, "Aspirin\n+\nSimvastatin", "#e9f1fb", BLUE, 12)
    arrow(ax, 2.9, 3.3, 3.7, 3.3)
    box(ax, 3.8, 3.55, 4.6, 2.5,
        "COMMON\n\n•  Diarrhoea\n•  Application-site rash\n•  Chronic fatigue", "#eaf2fb", BLUE, 10.5, va="top")
    box(ax, 3.8, 0.5, 4.6, 2.7,
        "SERIOUS-RARE\n\n•  Spinal epidural haemorrhage\n•  Coronary artery haemorrhage\n•  Subacute hepatic failure",
        "#fbeceb", RED, 10.5, va="top")
    box(ax, 9.0, 3.55, 3.7, 2.5, "the field\nDELETES these\n(frequent only)", "#eef3f9", GREY, 10.5, GREY)
    box(ax, 9.0, 0.5, 3.7, 2.7, "WE KEEP these\n— the whole point\n(rare + serious)", "#eafaef", GREEN, 11, GREEN)
    arrow(ax, 8.4, 4.8, 9.0, 4.8, GREY); arrow(ax, 8.4, 1.85, 9.0, 1.85, GREEN)
    ax.text(6.5, -0.15, "Co-reported in FAERS (TWOSIDES) — real associations, not all proven causation.",
            ha="center", fontsize=9, color=GREY, style="italic")
    fig.savefig(OUT / "ar_real_example.png"); plt.close(fig)


# ---------------- architecture ----------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(10.0, 5.4)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 8.2)
    ax.set_title("Model architecture: from two drugs to 12,725 side-effect scores", fontsize=13, weight="bold")
    mods = [("graph (128) · frozen GINE", "#e9f1fb"), ("id  (64)", "#eef7f0"),
            ("name  (64)", "#fdf6e6"), ("category  (16)", "#f3eef8")]
    for i, (t, c) in enumerate(mods):
        box(ax, 0.3, 6.0 - i * 1.3, 3.0, 1.0, t, c, fs=9.5)
    ax.text(1.8, 7.35, "Drug A — 4 layers", ha="center", fontsize=10, style="italic", color=BLUE)
    box(ax, 4.1, 4.2, 2.0, 1.4, "fuse →\nr1 (128)", "#eaf6ee", GREEN, 10)
    for i in range(4):
        arrow(ax, 3.3, 6.5 - i * 1.3, 4.1, 4.9)
    box(ax, 4.1, 1.3, 2.0, 1.4, "Drug B →\nr2 (128)", "#eaf6ee", GREEN, 10)
    box(ax, 6.7, 2.6, 2.9, 1.9, "pair feature\n[r1, r2,\n|r1−r2|, r1·r2]\n= 512", "#fdf6e6", GOLD, 9.5)
    arrow(ax, 6.1, 4.9, 6.7, 4.0); arrow(ax, 6.1, 2.0, 6.7, 3.1)
    box(ax, 10.0, 4.0, 2.8, 1.1, "single head\n512→256→12,725", "#fbeceb", RED, 9)
    box(ax, 10.0, 2.4, 2.8, 1.2, "OR 4 layer-heads\n(common/mid/\nrare/serious_rare)", "#fbeceb", RED, 8.6)
    arrow(ax, 9.6, 3.6, 10.0, 4.5); arrow(ax, 9.6, 3.3, 10.0, 3.0)
    fig.savefig(OUT / "ar_architecture.png"); plt.close(fig)


# ---------------- GINE encoder ----------------
def fig_gnn():
    fig, ax = plt.subplots(figsize=(10.4, 3.7)); ax.axis("off"); ax.set_xlim(0, 13.5); ax.set_ylim(0, 5)
    ax.set_title("Inside the GINE encoder: a molecule graph → one 128-d vector", fontsize=12.5, weight="bold")
    pos = {0: (1.5, 2.7), 1: (2.5, 3.6), 2: (3.5, 2.7), 3: (2.5, 1.7), 4: (0.5, 3.5), 5: (0.5, 1.8)}
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (0, 5)]:
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color=GREY, lw=2.6, zorder=1)
    for x, y in pos.values():
        ax.add_patch(Circle((x, y), 0.26, color=BLUE, zorder=2, ec="white", lw=1.6))
    ax.text(2.0, 0.55, "molecule (atoms = nodes, bonds = edges)\n77 atom + 14 bond features", ha="center", fontsize=9)
    arrow(ax, 4.1, 2.7, 5.3, 2.7)
    box(ax, 5.3, 1.9, 2.7, 1.5, "4× message\npassing\n(GINEConv)", "#eaf6ee", GREEN, 10)
    arrow(ax, 8.1, 2.7, 9.1, 2.7)
    box(ax, 9.1, 1.9, 2.4, 1.5, "pool\nmean + max\n+ sum", "#fdf6e6", GOLD, 10)
    arrow(ax, 11.6, 2.7, 12.1, 2.7)
    box(ax, 11.9, 2.05, 1.5, 1.2, "128-d\nvector", "#e9f1fb", BLUE, 9.5)
    ax.text(7.0, 0.2, "Pretrained on DrugBank, then frozen.", ha="center", fontsize=9.5, color=PURP, style="italic")
    fig.savefig(OUT / "ar_gnn.png"); plt.close(fig)


# ---------------- data overview ----------------
def fig_data():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    seg = [("graph / small-molecule", 1499, GREEN), ("unmapped", 178, "#c98a3a"),
           ("biologic", 99, RED), ("combination", 62, PURP), ("inorganic", 58, BLUE), ("vaccine", 20, "#5a8a8a")]
    left = 0
    for nm, v, c in seg:
        a1.barh(0, v, left=left, height=0.55, color=c, edgecolor="white", label=f"{nm}  ({v})")
        if v >= 150:
            a1.text(left + v / 2, 0, str(v), ha="center", va="center", color="white", fontsize=10, weight="bold")
        left += v
    a1.set_xlim(0, 1916); a1.set_ylim(-0.6, 0.6); a1.set_yticks([]); a1.set_xlabel("number of drugs")
    a1.set_title("1,916 drugs — all kept (no-drop)\n1,499 graph + 417 non-graph", fontsize=11)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=9, frameon=False)
    for s in ("top", "right", "left"):
        a1.spines[s].set_visible(False)
    lay = ["common", "mid", "rare", "serious_rare"]; cnt = [4684, 1967, 4879, 1195]
    a2.bar(lay, cnt, color=[BLUE, "#5a86b8", GOLD, RED])
    for i, c in enumerate(cnt):
        a2.text(i, c + 95, f"{c:,}", ha="center", fontsize=10)
    a2.set_ylabel("# side-effect labels"); a2.set_ylim(0, 5650)
    a2.set_title("12,725 side-effect labels → 4 layers", fontsize=11)
    a2.tick_params(axis="x", labelsize=9.5); clean(a2)
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(OUT / "ar_data.png"); plt.close(fig)


# ---------------- layers ----------------
def fig_layers():
    fig, ax = plt.subplots(figsize=(10.4, 5.0)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 9)
    ax.set_title("The 4 layers (a partition of the 12,725 labels) + a real example each",
                 fontsize=12.5, weight="bold")
    rows = [("common", "4,684 labels", "freq ≥ 200", "Diarrhoea, Nausea", BLUE, "#eaf2fb"),
            ("mid", "1,967 labels", "freq 50–199", "Application-site rash", "#5a86b8", "#eef3fa"),
            ("rare", "4,879 labels", "freq < 50 (not serious)", "Splinter haemorrhages", GOLD, "#fdf6e6"),
            ("serious_rare", "1,195 labels", "rare AND serious/fatal", "Spinal epidural haemorrhage", RED, "#fbeceb")]
    for i, (nm, cnt, freq, ex, c, fc) in enumerate(rows):
        y = 7.1 - i * 1.8
        box(ax, 0.3, y, 3.0, 1.5, f"{nm}\n{cnt}", fc, c, 11, c)
        box(ax, 3.6, y, 3.4, 1.5, f"frequency\n{freq}", "#f7f9fc", GREY, 9.5)
        box(ax, 7.3, y, 5.4, 1.5, f"example:\n{ex}", "#ffffff", GREY, 10)
    ax.text(6.5, 0.15, "Each layer is scored on its own — the rare/serious tail can't hide behind common labels.",
            ha="center", fontsize=9.5, color=INK, style="italic")
    fig.savefig(OUT / "ar_layers.png"); plt.close(fig)


# ---------------- metrics: AP is lift over chance ----------------
def fig_metrics():
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    lay = ["common", "mid", "rare", "serious_rare"]
    base = [0.0429, 0.000786, 0.0000824, 0.0000821]
    ap = [0.710, 0.141, 0.051, 0.067]
    x = np.arange(len(lay)); w = 0.38
    ax.bar(x - w / 2, base, w, color=GREY, label="random / chance (base rate)")
    ax.bar(x + w / 2, ap, w, color=GREEN, label="our model (AP)")
    ax.set_yscale("log"); ax.set_ylim(3e-5, 3.0)
    for i in range(len(lay)):
        ax.text(i + w / 2, ap[i] * 1.55, f"{ap[i]/base[i]:.0f}×", ha="center", fontsize=10.5,
                color=GREEN, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lay, fontsize=10); ax.set_ylabel("score (log scale)")
    ax.set_title("AP is not accuracy — it is the model's lift over chance (Warm)", fontsize=12, weight="bold")
    ax.legend(fontsize=9.5, loc="upper right"); clean(ax, ylog=True)
    fig.savefig(OUT / "ar_metrics.png"); plt.close(fig)


# ---------------- results per layer ----------------
def fig_results():
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    lay = ["common", "mid", "rare", "serious_rare"]
    cold = [0.334, 0.0020, 0.0002, 0.0002]; warm = [0.710, 0.141, 0.051, 0.067]
    x = np.arange(len(lay)); w = 0.38
    ax.bar(x - w / 2, warm, w, color=GREEN, label="Warm (seen drugs)")
    ax.bar(x + w / 2, cold, w, color=BLUE, label="Cold (unseen drugs)")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.6)
    ax.set_xticks(x); ax.set_xticklabels(lay, fontsize=10); ax.set_ylabel("micro-AP (log scale)")
    ax.set_title("Results per layer: strong on seen drugs, the tail collapses on unseen drugs", fontsize=11.5, weight="bold")
    for i, (wv, cv) in enumerate(zip(warm, cold)):
        ax.text(i - w / 2, wv * 1.35, f"{wv:.2f}" if wv >= .01 else f"{wv:.4f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, cv * 1.35, f"{cv:.2f}" if cv >= .01 else f"{cv:.4f}", ha="center", fontsize=8.5)
    ax.legend(fontsize=9.5, loc="upper right"); clean(ax, ylog=True)
    fig.savefig(OUT / "ar_results.png"); plt.close(fig)


# ---------------- benchmark ----------------
def fig_benchmark():
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    groups = ["Decagon 2018", "Ours — Warm", "Ours — Cold"]
    auroc = [0.872, 0.988, 0.956]; ap = [0.832, 0.702, 0.337]
    x = np.arange(len(groups)); w = 0.38
    ax.bar(x - w / 2, auroc, w, color=BLUE, label="AUROC")
    ax.bar(x + w / 2, ap, w, color=GOLD, label="AP / AUPRC")
    for i in range(len(groups)):
        ax.text(i - w / 2, auroc[i] + .012, f"{auroc[i]:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, ap[i] + .012, f"{ap[i]:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.1); ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=10)
    ax.set_title("NOT a fair head-to-head — different labels & negative sampling\n(compare AUROC; AUPRC scales are different)",
                 fontsize=11, weight="bold")
    ax.legend(fontsize=9.5, loc="upper left"); clean(ax)
    for i, note in enumerate(["964 labels · balanced neg.\nseen drugs",
                              "12,725 labels · full imbalance\nseen drugs",
                              "12,725 labels · full imbalance\nUNSEEN drugs"]):
        ax.text(i, -0.165, note, ha="center", fontsize=8, color=GREY, transform=ax.get_xaxis_transform())
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(OUT / "ar_benchmark.png"); plt.close(fig)


# ---------------- FAIR benchmark (same protocol) ----------------
def fig_fair_benchmark():
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    groups = ["Decagon\n2018", "Ours\n(same protocol)", "tensor\nSOTA"]
    auroc = [0.872, 0.900, 0.98]; auprc = [0.832, 0.908, 0.97]
    x = np.arange(3); w = 0.38
    bars1 = ax.bar(x - w / 2, auroc, w, color=BLUE, label="macro-AUROC")
    bars2 = ax.bar(x + w / 2, auprc, w, color=GOLD, label="macro-AUPRC")
    ax.bar(x[1] - w / 2, auroc[1], w, color=GREEN); ax.bar(x[1] + w / 2, auprc[1], w, color="#5fae74")
    for i in range(3):
        ax.text(i - w / 2, auroc[i] + .008, f"{auroc[i]:.3f}", ha="center", fontsize=9.5)
        ax.text(i + w / 2, auprc[i] + .008, f"{auprc[i]:.3f}", ha="center", fontsize=9.5)
    ax.set_ylim(0.7, 1.05); ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylabel("score"); ax.legend(fontsize=9.5, loc="lower left")
    ax.set_title("Fair head-to-head (SAME protocol: 964 frequent labels, balanced 1:1, seen drugs)",
                 fontsize=11, weight="bold")
    ax.annotate("we BEAT Decagon", xy=(1, 0.908), xytext=(0.30, 0.965), fontsize=10, color=GREEN,
                weight="bold", arrowprops=dict(arrowstyle="->", color=GREEN))
    clean(ax)
    fig.savefig(OUT / "ar_fair_benchmark.png"); plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_example, fig_real_example, fig_architecture, fig_gnn, fig_data,
              fig_layers, fig_metrics, fig_results, fig_benchmark, fig_fair_benchmark):
        f(); print("wrote", f.__name__.replace("fig_", "ar_") + ".png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

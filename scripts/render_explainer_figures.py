#!/usr/bin/env python
"""Illustration figures for the Arabic project walkthrough. Labels are numeric /
short Latin (Arabic shaping libs unavailable); Arabic captions live in the HTML.
Outputs -> artifacts/research/reports/figures/ar_*.png
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "research" / "reports" / "figures"
BLUE, GREEN, GOLD, RED, INK, GREY = "#2f6fb0", "#3a8a52", "#bf922a", "#b04a4a", "#1f2733", "#9aa3b2"
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})


def box(ax, x, y, w, h, t, fc, ec=None, fs=9, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec or INK, lw=1.3))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, x1, y1, x2, y2, c=INK):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.3, color=c))


def fig_example():
    fig, ax = plt.subplots(figsize=(8.6, 3.0)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4)
    box(ax, 0.2, 1.2, 2.4, 1.6, "Drug A\n+\nDrug B", "#e9f1fb", BLUE, 11)
    box(ax, 4.2, 1.0, 3.0, 2.0, "DDI model\n(this project)", "#eaf6ee", GREEN, 11)
    arrow(ax, 2.6, 2.0, 4.2, 2.0)
    se = ["Hemorrhage  0.81", "Hypotension 0.44", "Arrhythmia  0.30", "...  (of 12,725)"]
    box(ax, 8.6, 0.6, 3.2, 2.8, "ranked side effects\n\n" + "\n".join(se), "#fdf6e6", GOLD, 9)
    arrow(ax, 7.2, 2.0, 8.6, 2.0)
    ax.set_title("How it works: a drug pair in → a ranked list of possible side effects out", fontsize=11)
    fig.savefig(OUT / "ar_example.png"); plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(9.0, 5.2)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 8)
    ax.set_title("Model architecture: from two drugs to 12,725 side-effect scores", fontsize=12, weight="bold")
    mods = [("graph  (128)\nfrozen GINE", "#e9f1fb"), ("id  (64)", "#eef7f0"),
            ("name  (64)", "#fdf6e6"), ("category (16)", "#f3eef8")]
    for i, (t, c) in enumerate(mods):
        box(ax, 0.3, 6.0 - i * 1.25, 2.5, 0.95, t, c, fs=8.5)
    ax.text(1.55, 7.25, "Drug A — 4 layers", ha="center", fontsize=9, style="italic", color=BLUE)
    box(ax, 3.5, 4.2, 1.8, 1.3, "fuse →\nr1 (128)", "#eaf6ee", GREEN, 9)
    for i in range(4):
        arrow(ax, 2.8, 6.47 - i * 1.25, 3.5, 4.85)
    box(ax, 3.5, 1.4, 1.8, 1.3, "Drug B →\nr2 (128)", "#eaf6ee", GREEN, 9)
    box(ax, 6.0, 2.7, 2.6, 1.7, "pair feature\n[r1, r2,\n|r1−r2|, r1·r2]\n= 512", "#fdf6e6", GOLD, 8.6)
    arrow(ax, 5.3, 4.85, 6.0, 3.9); arrow(ax, 5.3, 2.05, 6.0, 3.2)
    box(ax, 9.0, 4.1, 2.7, 1.0, "single head\n512→256→12,725", "#fbeceb", RED, 8.4)
    box(ax, 9.0, 2.6, 2.7, 1.1, "OR 4 layer-heads\ncommon/mid/rare/\nserious_rare", "#fbeceb", RED, 8.0)
    arrow(ax, 8.6, 3.7, 9.0, 4.6); arrow(ax, 8.6, 3.4, 9.0, 3.1)
    ax.text(10.35, 1.9, "→ 12,725 scores", ha="center", fontsize=9, style="italic")
    fig.savefig(OUT / "ar_architecture.png"); plt.close(fig)


def fig_data():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9))
    # drugs donut
    sizes = [1499, 178, 99, 62, 58, 20]
    labels = ["graph\n1499", "unmapped 178", "biologic 99", "combo 62", "inorganic 58", "vaccine 20"]
    cols = [GREEN, "#c98a3a", RED, "#8a5ab0", BLUE, "#5a8a8a"]
    a1.pie(sizes, labels=labels, colors=cols, startangle=90, counterclock=False,
           wedgeprops=dict(width=0.42, edgecolor="white"), textprops={"fontsize": 8})
    a1.set_title("1,916 drugs — all kept (no-drop)\n1,499 with a molecular graph + 417 non-graph", fontsize=9.5)
    # layers bar
    lay = ["common", "mid", "rare", "serious_rare"]; cnt = [4684, 1967, 4879, 1195]
    bcol = [BLUE, "#5a86b8", GOLD, RED]
    a2.bar(lay, cnt, color=bcol)
    for i, c in enumerate(cnt):
        a2.text(i, c + 80, f"{c:,}", ha="center", fontsize=9)
    a2.set_ylabel("# side-effect labels"); a2.set_ylim(0, 5600)
    a2.set_title("12,725 side-effect labels → 4 layers", fontsize=9.5)
    a2.tick_params(axis="x", labelsize=8.5)
    fig.savefig(OUT / "ar_data.png"); plt.close(fig)


def fig_results():
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    lay = ["common", "mid", "rare", "serious_rare"]
    cold = [0.334, 0.0015, 0.0002, 0.0002]; warm = [0.709, 0.127, 0.039, 0.049]
    x = np.arange(len(lay)); w = 0.38
    ax.bar(x - w / 2, warm, w, color=GREEN, label="Warm (seen drugs)")
    ax.bar(x + w / 2, cold, w, color=BLUE, label="Cold (unseen drugs)")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.2)
    ax.set_xticks(x); ax.set_xticklabels(lay, fontsize=9)
    ax.set_ylabel("micro-AP (log scale)")
    ax.set_title("Results per layer: strong on seen drugs, the tail collapses on unseen drugs", fontsize=10.5)
    for i, (wv, cv) in enumerate(zip(warm, cold)):
        ax.text(i - w / 2, wv * 1.25, f"{wv:.2f}" if wv >= .01 else f"{wv:.4f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, cv * 1.25, f"{cv:.2f}" if cv >= .01 else f"{cv:.4f}", ha="center", fontsize=7.5)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=.3, which="both")
    fig.savefig(OUT / "ar_results.png"); plt.close(fig)


def fig_benchmark():
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    groups = ["Decagon 2018", "Ours — Warm", "Ours — Cold"]
    auroc = [0.872, 0.988, 0.956]; ap = [0.832, 0.702, 0.337]
    x = np.arange(len(groups)); w = 0.38
    ax.bar(x - w / 2, auroc, w, color=BLUE, label="AUROC")
    ax.bar(x + w / 2, ap, w, color=GOLD, label="AP / AUPRC")
    for i in range(len(groups)):
        ax.text(i - w / 2, auroc[i] + .01, f"{auroc[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, ap[i] + .01, f"{ap[i]:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.12); ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_title("vs the field — note the label count & sampling differ", fontsize=10.5)
    ax.legend(fontsize=9, loc="upper right")
    ax.text(0, -0.16, "964 labels\nbalanced neg.\nseen drugs", ha="center", fontsize=7.5, color=GREY, transform=ax.get_xaxis_transform())
    ax.text(1, -0.16, "12,725 labels\nfull imbalance\nseen drugs", ha="center", fontsize=7.5, color=GREY, transform=ax.get_xaxis_transform())
    ax.text(2, -0.16, "12,725 labels\nfull imbalance\nUNSEEN drugs", ha="center", fontsize=7.5, color=GREY, transform=ax.get_xaxis_transform())
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(OUT / "ar_benchmark.png"); plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_example(); fig_architecture(); fig_data(); fig_results(); fig_benchmark()
    for f in ["ar_example", "ar_architecture", "ar_data", "ar_results", "ar_benchmark"]:
        print("wrote", (OUT / (f + ".png")).name)
    return 0


if __name__ == "__main__":
    sys.exit(main())

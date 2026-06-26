#!/usr/bin/env python
"""Two clean *illustration* figures (diagrams, not data plots) for the IEEE paper:
  fig_paper_arch.png   — multi-modal no-drop architecture + frequency-stratified heads
  fig_paper_layers.png — the 4 frequency layers (partition of the 12,725 side effects)
Numbers are the committed ones (label_layer_summary.json). 200 DPI, text kept inside
the shapes, no overlap. Outputs -> artifacts/research/reports/figures/
"""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "research" / "reports" / "figures"
BLUE, SLATE, GOLD, RED, INK, GREY, GREEN, PURP = \
    "#2f6fb0", "#5a86b8", "#bf922a", "#b04a4a", "#1f2733", "#9aa3b2", "#3a8a52", "#7a5aa6"
plt.rcParams.update({"font.size": 11, "figure.dpi": 200, "savefig.bbox": "tight",
                     "savefig.facecolor": "white"})


def box(ax, x, y, w, h, t, fc, ec=None, fs=10, tc=INK, va="center", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec or INK, lw=1.4))
    ty = y + (h - 0.16 if va == "top" else h / 2)
    ax.text(x + w / 2, ty, t, ha="center", va=("top" if va == "top" else "center"),
            fontsize=fs, color=tc, linespacing=1.45, weight=weight)


def arrow(ax, x1, y1, x2, y2, c=INK, style="-|>", lw=1.8, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15,
                                 lw=lw, color=c, linestyle=ls, shrinkA=0, shrinkB=0))


# ----------------------------------------------------------------- architecture
def fig_arch():
    fig, ax = plt.subplots(figsize=(12.0, 6.6)); ax.axis("off")
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 8.4)
    ax.set_title("Multi-modal no-drop architecture with frequency-stratified heads",
                 fontsize=14, weight="bold", pad=12)

    box(ax, 0.2, 5.05, 1.7, 1.0, "Drug A", "#e9f1fb", BLUE, 11)
    box(ax, 0.2, 2.05, 1.7, 1.0, "Drug B", "#e9f1fb", BLUE, 11)

    enc = ("Multi-modal encoder  (shared)\n\n"
           "• GINE graph  → 128   (frozen)\n"
           "• RxNorm-id   → 64\n"
           "• name tokens → 64   (EmbeddingBag)\n"
           "• category    → 16\n"
           "• modality flags\n\n"
           "fuse  →  drug vector r (128)\n"
           "non-graph drug: graph slot = 0")
    box(ax, 2.4, 2.05, 4.0, 4.0, enc, "#eef7f0", GREEN, 9.6, va="top")
    arrow(ax, 1.9, 5.55, 2.4, 4.7); arrow(ax, 1.9, 2.55, 2.4, 3.4)

    box(ax, 6.9, 3.05, 2.5, 2.0, "pair feature\n\n[ r1, r2,\n|r1−r2|, r1·r2 ]\n\n= 512",
        "#fdf6e6", GOLD, 9.8, va="center")
    arrow(ax, 6.4, 4.05, 6.9, 4.05)

    box(ax, 9.9, 3.55, 2.0, 1.3, "shared MLP\n512 → 256", "#eef2f8", SLATE, 10)
    arrow(ax, 9.4, 4.05, 9.9, 4.2)

    heads = [("Common head", BLUE, "#e9f1fb"), ("Mid head", SLATE, "#eef3fa"),
             ("Rare head", GOLD, "#fdf6e6"), ("Serious-rare head", RED, "#fbeceb")]
    hx, hw, hh = 12.2, 2.05, 0.82
    hy = [6.45, 5.30, 4.15, 3.00]
    ax.text(hx + hw / 2, 7.45, "Stratified per-layer heads\n(decoupled)", ha="center",
            fontsize=9.5, style="italic", color=INK, linespacing=1.3)
    for (t, ec, fc), y in zip(heads, hy):
        box(ax, hx, y, hw, hh, t, fc, ec, 9.2, ec, weight="bold")
        arrow(ax, 11.9, 4.2, hx, y + hh / 2, GREY, lw=1.2)
    # transfer-init down the stack
    arrow(ax, hx - 0.18, hy[0] + hh / 2, hx - 0.18, hy[-1] + hh / 2, GREEN, style="-|>", lw=1.6, ls=(0, (4, 2)))
    ax.text(hx - 0.32, (hy[0] + hy[-1]) / 2 + 0.4, "transfer\ninit", ha="right", va="center",
            fontsize=8.4, color=GREEN, weight="bold", linespacing=1.2)

    box(ax, 9.3, 0.65, 4.8, 1.05,
        "scatter → score for every one of 12,725 side-effect labels  (no label dropped)",
        "#f3f6fa", INK, 9.6)
    arrow(ax, hx + hw / 2, 3.0, hx + hw / 2 - 1.0, 1.7, INK, lw=1.4)
    fig.savefig(OUT / "fig_paper_arch.png"); plt.close(fig)


# --------------------------------------------------------------------- layers
def fig_layers():
    fig, ax = plt.subplots(figsize=(12.0, 6.8)); ax.axis("off")
    ax.set_xlim(0, 14.6); ax.set_ylim(0, 8.0)
    ax.set_title("The four frequency layers — a partition of all 12,725 side-effect labels",
                 fontsize=14, weight="bold", pad=10)

    # pyramid: base = common (98.9% of reports), apex = serious-rare (the fatal few)
    cx, y0, y1 = 3.5, 0.7, 6.3
    H = y1 - y0
    bands = [  # bottom -> top : (name, colour)
        ("common", BLUE), ("mid", SLATE), ("rare", GOLD), ("serious_rare", RED)]

    def hw(y):
        return 3.05 + (0.55 - 3.05) * ((y - y0) / H)

    cards = [
        ("COMMON", "4,684 labels  ·  freq ≥ 200", "98.87% of all reports",
         "e.g. Nausea, Diarrhoea", BLUE, "#e9f1fb"),
        ("MID", "1,967 labels  ·  freq 50–199", "0.85% of reports",
         "e.g. Application-site rash", SLATE, "#eef3fa"),
        ("RARE", "4,879 labels  ·  freq < 50", "0.23% of reports  (not serious)",
         "e.g. Splinter haemorrhages", GOLD, "#fdf6e6"),
        ("SERIOUS-RARE  — the fatal few", "1,195 labels  ·  freq < 50",
         "0.05% of reports  ·  serious / severe / fatal",
         "e.g. Spinal epidural haemorrhage", RED, "#fbeceb"),
    ]
    cyx = 6.8  # right cards x
    for i, (nm, col) in enumerate(bands):
        ya, yb = y0 + i * H / 4, y0 + (i + 1) * H / 4
        poly = [(cx - hw(ya), ya), (cx + hw(ya), ya), (cx + hw(yb), yb), (cx - hw(yb), yb)]
        ax.add_patch(Polygon(poly, closed=True, fc=cards[i][5], ec=col, lw=1.8))
        ax.text(cx, (ya + yb) / 2, nm if i < 3 else "serious\nrare", ha="center", va="center",
                fontsize=10 if i < 3 else 9, color=col, weight="bold", linespacing=1.1)
        # right card aligned to band centre + leader line
        title, l1, l2, ex, ec, fc = cards[i]
        ymid = (ya + yb) / 2
        ax.add_patch(FancyBboxPatch((cyx, ymid - 0.62), 7.4, 1.24,
                     boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
        ax.text(cyx + 0.24, ymid + 0.44, title, ha="left", va="center", fontsize=9.6,
                color=ec, weight="bold")
        ax.text(cyx + 0.24, ymid - 0.16, f"{l1}\n{l2}\n{ex}", ha="left", va="center",
                fontsize=8.7, color=INK, linespacing=1.4)
        arrow(ax, cx + hw(ymid) + 0.05, ymid, cyx, ymid, GREY, lw=1.1)

    # frequency-cut bracket on the pyramid
    ycut = y0 + H / 4  # top of the common band
    ax.plot([cx - 3.4, cx + 3.4], [ycut, ycut], color=RED, lw=1.6, ls=(0, (5, 3)))
    ax.text(cx, ycut - 0.28, "frequency cut at ≥ 200 keeps only this base band",
            ha="center", va="top", fontsize=8.6, color=RED, style="italic")
    ax.annotate("a ≥200 cut DELETES the\ntop 3 bands — 8,041 labels,\nincluding ALL 1,195 serious-rare",
                xy=(cx, (ycut + y1) / 2), xytext=(0.15, 7.0),
                fontsize=9.2, color=RED, weight="bold", linespacing=1.25,
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6))
    fig.savefig(OUT / "fig_paper_layers.png"); plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_arch(); print("wrote fig_paper_arch.png")
    fig_layers(); print("wrote fig_paper_layers.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

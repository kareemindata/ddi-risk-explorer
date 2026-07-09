#!/usr/bin/env python
"""Architecture diagram of the layered DDI model (the frequency-stratified
invention) + the fifth ENZYME layer. Pure matplotlib, no results needed.

  shared no-drop multi-modal drug representation (graph + id + name + category)
        -> pair representation [r1, r2, |r1-r2|, r1*r2]
        -> PARALLEL per-layer heads (decoupling, Kang 2020; NOT a cascade):
             enzyme · common · mid · rare · serious_rare
        -> transfer: a data-rich trunk (common OR enzyme) seeds the tail heads.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "artifacts" / "research" / "enzyme_layered" / "figures"


def box(ax, x, y, w, h, text, fc, ec="#333", fs=9, tc="#111"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, wrap=True)


def arrow(ax, x1, y1, x2, y2, color="#444", style="-|>", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle="arc3,rad=0.0"))


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")

    # modalities
    mods = ["molecular\ngraph (GINE)", "RxNorm id", "name tokens", "category"]
    for i, m in enumerate(mods):
        box(ax, 0.3 + i * 1.5, 6.0, 1.35, 0.7, m, "#eef3fb", fs=8)
    ax.text(3.3, 6.95, "shared no-drop multi-modal drug representation (missing-modality flags → no drug dropped)",
            ha="center", fontsize=9, style="italic", color="#333")

    # fuse -> drug rep -> pair rep
    box(ax, 2.1, 5.0, 2.4, 0.6, "fuse → drug rep (per drug)", "#dfeae0", fs=9)
    for i in range(4):
        arrow(ax, 0.97 + i * 1.5, 6.0, 3.3, 5.6)
    box(ax, 1.9, 4.0, 2.8, 0.6, "pair rep  [r1, r2, |r1−r2|, r1·r2]", "#dfeae0", fs=9)
    arrow(ax, 3.3, 5.0, 3.3, 4.6)

    # parallel heads
    layers = [("enzyme\n(mechanism)", "#f6d9d5"), ("common\n≥200", "#dbe6f6"),
              ("mid\n50–199", "#dbe6f6"), ("rare\n10–49", "#e8dff2"),
              ("serious_rare\nrare∧severe", "#f2d7e0")]
    hx0, hy, hw = 0.55, 2.2, 2.05
    centers = []
    for i, (name, fc) in enumerate(layers):
        x = hx0 + i * (hw + 0.18)
        box(ax, x, hy, hw, 0.95, name, fc, fs=9)
        centers.append(x + hw / 2)
        arrow(ax, 3.3, 4.0, x + hw / 2, hy + 0.95)
    ax.text(6.0, 3.35, "PARALLEL per-layer heads — decoupling (Kang 2020), NOT a cascade → band errors don't compound",
            ha="center", fontsize=8.5, style="italic", color="#333")

    # targets row
    box(ax, hx0, 1.15, hw, 0.6, "CYP mechanism\nflag (weak)", "#faf0ee", fs=7.5)
    for i in range(1, 5):
        x = hx0 + i * (hw + 0.18)
        box(ax, x, 1.15, hw, 0.6, "TWOSIDES labels\n(gold, no-drop)", "#eef2ee", fs=7.5)
    for c in centers:
        arrow(ax, c, 2.2, c, 1.75)

    # transfer arrows: common trunk -> rare/serious_rare ; enzyme trunk -> rare/serious_rare
    arrow(ax, centers[1], hy + 0.48, centers[3], hy + 0.48, color="#1f77b4", lw=2.0, style="-|>")
    arrow(ax, centers[1], hy + 0.30, centers[4], hy + 0.30, color="#1f77b4", lw=2.0, style="-|>")
    arrow(ax, centers[0], hy + 0.66, centers[3], hy + 0.66, color="#d62728", lw=2.0, ls=(0, (4, 2)), style="-|>")
    arrow(ax, centers[0], hy + 0.80, centers[4], hy + 0.80, color="#d62728", lw=2.0, ls=(0, (4, 2)), style="-|>")
    ax.text(9.9, 0.55, "transfer (warm-start trunk; final head left fresh → no bias leak):", fontsize=8, ha="right", color="#333")
    ax.plot([10.0, 10.4], [0.35, 0.35], color="#1f77b4", lw=2.0)
    ax.text(10.5, 0.35, "common → tail (frequency transfer)", fontsize=8, va="center", color="#1f77b4")
    ax.plot([10.0, 10.4], [0.12, 0.12], color="#d62728", lw=2.0, ls=(0, (4, 2)))
    ax.text(10.5, 0.12, "enzyme → tail (mechanism transfer)", fontsize=8, va="center", color="#d62728")

    ax.set_title("Layered DDI framework + enzyme layer — shared representation, parallel frequency/mechanism heads, rich→tail transfer",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = FIG / "layered_enzyme_architecture.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

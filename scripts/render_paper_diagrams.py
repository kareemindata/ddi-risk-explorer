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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle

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
    fig, ax = plt.subplots(figsize=(12.0, 6.2)); ax.axis("off")
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 7.9)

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
    fig, ax = plt.subplots(figsize=(12.0, 6.4)); ax.axis("off")
    ax.set_xlim(0, 14.6); ax.set_ylim(0, 7.5)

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


# --------------------------------------------------------- delete vs no-drop
def fig_nodrop():
    fig, ax = plt.subplots(figsize=(12.4, 5.0)); ax.axis("off")
    ax.set_xlim(0, 15.2); ax.set_ylim(0, 7.0)
    ax.text(0.3, 6.55, "Field standard  —  delete low-frequency labels", fontsize=11.5,
            weight="bold", color=GREY)
    box(ax, 0.4, 4.7, 2.6, 1.4, "TWOSIDES\n12,725 labels", "#eef2f8", SLATE, 9.6)
    arrow(ax, 3.0, 5.4, 3.8, 5.4, GREY)
    box(ax, 3.8, 4.7, 2.4, 1.4, "frequency cut\nkeep freq ≥ 200", "#f1f1f1", GREY, 9.4, GREY)
    arrow(ax, 6.2, 5.4, 7.0, 5.4, GREY)
    box(ax, 7.0, 4.7, 2.5, 1.4, "4,684\nfrequent labels", "#eef2f8", SLATE, 9.6)
    arrow(ax, 9.5, 5.4, 10.3, 5.4, GREY)
    box(ax, 10.3, 4.55, 4.5, 1.7, "serious / severe / fatal tail\nDELETED\n(0 serious-rare evaluated)",
        "#f4e9e9", RED, 9.8, RED, weight="bold")

    ax.text(0.3, 3.35, "Ours  —  no-drop  +  severity triage", fontsize=11.5, weight="bold", color=GREEN)
    box(ax, 0.4, 1.5, 2.6, 1.4, "TWOSIDES\n12,725 labels", "#e9f1fb", BLUE, 9.6)
    arrow(ax, 3.0, 2.2, 3.8, 2.2, GREEN)
    box(ax, 3.8, 1.5, 2.4, 1.4, "keep ALL\n211,989 pairs", "#eafaef", GREEN, 9.4, GREEN)
    arrow(ax, 6.2, 2.2, 7.0, 2.2, GREEN)
    box(ax, 7.0, 1.5, 2.5, 1.4, "multi-modal\nno-drop model", "#eafaef", GREEN, 9.6, GREEN)
    arrow(ax, 9.5, 2.2, 10.3, 2.2, GREEN)
    box(ax, 10.3, 1.35, 4.5, 1.75, "all 12,725 labels kept\nincl. 1,195 serious-rare,\ntriaged by severity",
        "#eafaef", GREEN, 9.8, GREEN, weight="bold")
    fig.savefig(OUT / "fig_paper_nodrop.png"); plt.close(fig)


# ----------------------------------------------------- cold vs warm split
def _circles(ax, x0, y0, n, color, cols=3, dx=0.66, dy=0.62):
    for k in range(n):
        r, c = divmod(k, cols)
        ax.add_patch(Circle((x0 + c * dx, y0 - r * dy), 0.2, color=color, ec="white", lw=1.3, zorder=3))


def fig_split():
    fig, ax = plt.subplots(figsize=(12.6, 4.9)); ax.axis("off")
    ax.set_xlim(0, 15.6); ax.set_ylim(0, 6.4)
    # COLD (left)
    ax.text(3.6, 5.95, "COLD-drug split (inductive) — the realistic regime", ha="center",
            fontsize=10.8, weight="bold", color=BLUE)
    box(ax, 0.5, 3.35, 3.3, 2.0, "", "#eef4fb", BLUE)
    ax.text(2.15, 5.05, "Train drugs  (~85%)", ha="center", fontsize=9, color=BLUE, weight="bold")
    _circles(ax, 1.3, 4.45, 6, BLUE)
    box(ax, 0.5, 0.75, 3.3, 1.95, "", "#fbeceb", RED)
    ax.text(2.15, 2.4, "Test drugs  (~15%, UNSEEN)", ha="center", fontsize=9, color=RED, weight="bold")
    _circles(ax, 1.6, 1.8, 4, RED, cols=2)
    ax.text(4.05, 1.65, "a test pair joins two\nUNSEEN drugs  →\ngeneralize to brand-new drugs",
            ha="left", va="center", fontsize=8.7, color=INK, linespacing=1.35)
    # divider
    ax.plot([8.0, 8.0], [0.7, 5.6], color=GREY, lw=1.0, ls=(0, (4, 3)))
    # WARM (right)
    ax.text(11.8, 5.95, "WARM / random split (transductive) — sanity check only", ha="center",
            fontsize=10.8, weight="bold", color=GREY)
    box(ax, 8.7, 2.45, 3.7, 2.9, "", "#f2f4f7", GREY)
    ax.text(10.55, 5.05, "All drugs seen in training", ha="center", fontsize=9, color=INK, weight="bold")
    _circles(ax, 9.5, 4.45, 8, SLATE, cols=4)
    ax.text(12.7, 3.4, "a test pair is a\nNEW combination\nof SEEN drugs",
            ha="left", va="center", fontsize=8.7, color=INK, linespacing=1.35)
    ax.text(7.8, 0.18, "Cold split:  119,810 train  /  38,139 valid  /  54,040 test pairs   ·   1,916 drugs",
            ha="center", fontsize=8.8, color=INK, style="italic")
    fig.savefig(OUT / "fig_paper_split.png"); plt.close(fig)


# ----------------------------------------------------- GINE encoder
def fig_gnn():
    fig, ax = plt.subplots(figsize=(12.2, 3.7)); ax.axis("off")
    ax.set_xlim(0, 14.6); ax.set_ylim(0, 5.0)
    pos = {0: (1.7, 2.9), 1: (2.8, 3.9), 2: (3.9, 2.9), 3: (2.8, 1.9), 4: (0.6, 3.7), 5: (0.6, 2.0)}
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (0, 5)]:
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color=GREY, lw=2.6, zorder=1)
    for x, y in pos.values():
        ax.add_patch(Circle((x, y), 0.27, color=BLUE, zorder=2, ec="white", lw=1.6))
    ax.text(2.2, 0.55, "molecule\n(atoms = nodes, bonds = edges)\n77 atom + 14 bond features",
            ha="center", fontsize=9, linespacing=1.35)
    arrow(ax, 4.5, 2.9, 5.7, 2.9)
    box(ax, 5.7, 2.05, 2.9, 1.7, "4× message passing\n(GINEConv,\nedge-aware)", "#eef7f0", GREEN, 9.8)
    arrow(ax, 8.8, 2.9, 9.8, 2.9)
    box(ax, 9.8, 2.05, 2.5, 1.7, "pool\nmean + max + sum", "#fdf6e6", GOLD, 9.6)
    arrow(ax, 12.5, 2.9, 13.0, 2.9)
    box(ax, 12.8, 2.2, 1.6, 1.35, "128-d\nvector", "#e9f1fb", BLUE, 9.5)
    ax.text(7.3, 0.2, "Pretrained on DrugBank, then frozen.", ha="center", fontsize=9.6,
            color=PURP, style="italic")
    fig.savefig(OUT / "fig_paper_gnn.png"); plt.close(fig)


# ------------------------------------------- how the GNN works across layers
def fig_gnn_layers():
    fig, ax = plt.subplots(figsize=(12.8, 5.6)); ax.axis("off")
    ax.set_xlim(0, 13.8); ax.set_ylim(0, 6.4)
    NODES = {0: (1.35, 1.0), 1: (2.15, 1.65), 2: (2.95, 1.0), 3: (2.15, 0.35),
             4: (0.55, 1.6), 5: (0.55, 0.4)}
    EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (0, 5)]
    TARGET = 4
    panels = [(0.4, "after 1 layer  (1-hop)", {0, 4}, [(0, 4)]),
              (4.6, "after 2 layers  (2-hop)", {0, 1, 3, 4, 5}, [(1, 0), (3, 0), (5, 0)]),
              (8.8, "after 3 layers  (3-hop)", {0, 1, 2, 3, 4, 5}, [(2, 1), (2, 3)])]
    oy = 2.3

    def P(k, ox):
        return (NODES[k][0] + ox, NODES[k][1] + oy)

    for ox, label, reached, arrows in panels:
        for i, j in EDGES:
            x1, y1 = P(i, ox); x2, y2 = P(j, ox)
            ax.plot([x1, x2], [y1, y2], color="#c7ccd6", lw=2.2, zorder=1)
        for u, v in arrows:
            ax.add_patch(FancyArrowPatch(P(u, ox), P(v, ox), arrowstyle="-|>", mutation_scale=13,
                         lw=2.0, color=GREEN, shrinkA=7, shrinkB=9, zorder=2))
        for k, (x, y) in NODES.items():
            px, py = x + ox, y + oy
            if k == TARGET:
                ax.add_patch(Circle((px, py), 0.26, fc=RED, ec=RED, lw=1.6, zorder=3))
                ax.text(px, py, "v", ha="center", va="center", color="white", fontsize=10,
                        weight="bold", zorder=4)
            elif k in reached:
                ax.add_patch(Circle((px, py), 0.24, fc=GOLD, ec="white", lw=1.4, zorder=3))
            else:
                ax.add_patch(Circle((px, py), 0.22, fc="#d7dbe2", ec="white", lw=1.4, zorder=3))
        ax.text(ox + 1.75, oy + 2.2, label, ha="center", fontsize=10, weight="bold", color=INK)
    for x in (4.0, 8.2):
        ax.add_patch(FancyArrowPatch((x, oy + 1.0), (x + 0.5, oy + 1.0), arrowstyle="-|>",
                     mutation_scale=15, lw=1.8, color=INK))
    # legend (horizontal, top)
    ly = 5.7
    for x, c, t in [(0.6, RED, "target node v"), (3.7, GOLD, "info has reached v"),
                    (6.9, "#d7dbe2", "not yet reached")]:
        ax.add_patch(Circle((x, ly), 0.16, fc=c, ec="white", lw=1.2))
        ax.text(x + 0.3, ly, t, va="center", fontsize=8.8)
    ax.add_patch(FancyArrowPatch((9.7, ly), (10.15, ly), arrowstyle="-|>", mutation_scale=13,
                 lw=2.0, color=GREEN))
    ax.text(10.3, ly, "message along a bond", va="center", fontsize=8.8)
    # update-rule box
    box(ax, 0.7, 0.3, 12.4, 1.95,
        "GINEConv update — each layer, each node v:\n"
        r"$h_v \leftarrow \mathrm{MLP}\left((1+\epsilon)h_v + "
        r"\sum_{u \in N(v)} \mathrm{ReLU}(h_u + e_{uv})\right)$" "\n"
        "every atom mixes in its neighbours' vectors along the bond features;\n"
        "after 4 layers each atom encodes its 4-hop neighbourhood — then pooled to the 128-d drug vector.",
        "#f3f6fa", INK, 9.2)
    fig.savefig(OUT / "fig_paper_gnn_layers.png"); plt.close(fig)


# ----------------------------------- central multi-seed result (forest plot)
def fig_results():
    # exact values from rq5_multiseed_pairwise.csv  (Delta = 3B - ASL, 95% CI half-width)
    rows = [("Common", 0.0053, 0.0046, True, False),
            ("Mid", 0.0008, 0.0011, False, False),
            ("Rare", 0.0006, 0.0015, False, False),
            ("Extreme", 0.0003, 0.0004, False, False),
            ("Serious-rare", 0.0007, 0.0013, False, True),
            ("Macro", 0.0026, 0.0022, True, False),
            ("Micro", -0.0144, 0.0232, False, False),
            ("Recall@15", 0.0005, 0.0009, False, False),
            ("Precision@15", 0.0023, 0.0013, True, False)]
    fig, ax = plt.subplots(figsize=(11.4, 5.3))
    n = len(rows)
    ax.axvspan(-0.0007, 0.0007, color="#f0f1f3", zorder=0)  # subtle near-zero band
    ax.axvline(0, color=RED, lw=1.4, ls=(0, (5, 3)), zorder=1)
    for k, (label, d, ci, sig, hl) in enumerate(rows):
        y = n - k
        c = GREEN if sig else GREY
        ax.errorbar(d, y, xerr=ci, fmt="o", color=c, ecolor=c, elinewidth=2.4,
                    capsize=4, ms=7.5, zorder=3)
        ax.text(0.0135, y, f"{d:+.4f}  ± {ci:.4f}", va="center", ha="left",
                fontsize=8.4, color=INK)
    ax.axhline(n - 4.5, color="#d0d4da", lw=1.0, zorder=1)
    ax.set_yticks([n - k for k in range(n)])
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.3)
    for tick, (label, d, ci, sig, hl) in zip(ax.get_yticklabels(), rows):
        if hl:
            tick.set_color(RED); tick.set_fontweight("bold")
        elif sig:
            tick.set_fontweight("bold")
    ax.set_xlim(-0.045, 0.013); ax.set_ylim(0.4, n + 0.9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([-0.04, -0.03, -0.02, -0.01, 0, 0.01]); ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("paired difference   Δ = 3B − ASL   (average-precision units)", fontsize=9.6)
    ax.errorbar([], [], fmt="o", color=GREEN, label="CI excludes 0  (3B better)")
    ax.errorbar([], [], fmt="o", color=GREY, label="CI crosses 0  (unresolved)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False, fontsize=8.8)
    fig.savefig(OUT / "fig_paper_results.png", bbox_inches="tight"); plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_nodrop, fig_layers, fig_split, fig_arch, fig_gnn, fig_gnn_layers, fig_results):
        f(); print("wrote", f.__name__.replace("fig_", "fig_paper_") + ".png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

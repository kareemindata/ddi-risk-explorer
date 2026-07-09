#!/usr/bin/env python
"""Publication figures for the IEEE paper (300 dpi, IEEE column widths)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "axes.edgecolor": "#333333", "savefig.bbox": "tight"})
ACC, POS, CAU, LIM, GREY = "#1D5B7A", "#2E7D5B", "#9C6A22", "#A34237", "#8A94A2"


def fig_warm():
    bands = ["common", "mid", "rare", "serious-\nrare"]
    none = [0.879, 0.871, 0.743, 0.752]; tr = [0.882, 0.881, 0.842, 0.834]
    x = np.arange(len(bands)); w = 0.38
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.bar(x - w/2, none, w, label="isolation", color=GREY)
    ax.bar(x + w/2, tr, w, label="+ transfer", color=ACC)
    for i in (2, 3):
        ax.annotate(f"+{tr[i]-none[i]:.2f}\n$p$=.002", (x[i]+w/2, tr[i]), (x[i]+w/2, tr[i]+0.03),
                    ha="center", fontsize=6.5, color=POS, fontweight="bold")
    ax.axhline(0.5, ls=":", c=LIM, lw=0.8); ax.text(3.35, 0.505, "chance", fontsize=6, color=LIM, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(bands); ax.set_ylabel("macro-AUROC")
    ax.set_ylim(0.45, 0.95); ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_title("Warm transfer lifts the data-poor tail", fontsize=8.5, pad=6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_warm_transfer.png", dpi=300); plt.close(fig)


def fig_boundary():
    reg = ["warm\n(both known)", "S1\n(one new)", "cold\n(both new)"]
    rare = [0.842, 0.519, 0.516]; ser = [0.834, 0.526, 0.518]
    x = np.arange(len(reg)); w = 0.38
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.bar(x - w/2, rare, w, label="rare", color=ACC)
    ax.bar(x + w/2, ser, w, label="serious-rare", color=CAU)
    ax.axhline(0.5, ls=":", c=LIM, lw=0.8); ax.text(2.4, 0.505, "chance", fontsize=6, color=LIM)
    ax.set_xticks(x); ax.set_xticklabels(reg); ax.set_ylabel("macro-AUROC")
    ax.set_ylim(0.45, 0.92); ax.legend(frameon=False, fontsize=7)
    ax.set_title("The benefit is gated by drug familiarity", fontsize=8.5, pad=6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_boundary.png", dpi=300); plt.close(fig)


def fig_methods():
    m = ["neural", "id-drop\nfix", "struct\nk-NN", "target\nk-NN", "struct+\ntarget"]
    rare = [0.519, 0.503, 0.521, 0.513, 0.524]; ser = [0.526, 0.524, 0.524, 0.513, 0.526]
    x = np.arange(len(m))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(x, rare, "o-", color=ACC, lw=1.3, ms=4, label="rare")
    ax.plot(x, ser, "s-", color=CAU, lw=1.3, ms=4, label="serious-rare")
    ax.axhline(0.5, ls=":", c=LIM, lw=0.8); ax.text(0, 0.502, "chance", fontsize=6, color=LIM)
    ax.set_xticks(x); ax.set_xticklabels(m, fontsize=6.5); ax.set_ylabel("macro-AUROC")
    ax.set_ylim(0.48, 0.56); ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center")
    ax.set_title("Novel-drug tail: 4 methods converge at chance", fontsize=8.5, pad=6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_methods.png", dpi=300); plt.close(fig)


def fig_compare():
    groups = ["AUROC", "AP / AUPR"]
    prior = [0.843, 0.112]; micro = [0.879, 0.329]; macro = [0.562, 0.052]
    x = np.arange(2); w = 0.26
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.bar(x - w, prior, w, label="prior (common)", color=GREY)
    ax.bar(x, micro, w, label="ours micro (common)", color=ACC)
    ax.bar(x + w, macro, w, label="ours macro (all)", color=LIM)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel("score")
    ax.set_ylim(0, 1.0); ax.legend(frameon=False, fontsize=6.3, loc="upper right")
    ax.set_title("Cold-start: competitive, and honest", fontsize=8.5, pad=6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_compare.png", dpi=300); plt.close(fig)


def fig_arch():
    fig, ax = plt.subplots(figsize=(7.0, 2.7)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    def box(x, y, w, h, t, c, fc="white", fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                     ec=c, fc=fc, lw=1.1))
        ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=fs, color="#191D24")
    def arrow(x1, y1, x2, y2, c="#333333", style="-|>", cs=None, lw=1.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9,
                     lw=lw, color=c, connectionstyle=cs))
    box(1, 26, 12, 9, "Drug A\n+ Drug B", GREY)
    box(17, 24, 21, 13, "Shared multi-modal\nencoder\n(graph · id · name ·\ncategory)", ACC, "#EAF1F5", 7)
    box(42, 27.5, 12, 7, "pair\nrep.", ACC, "#EAF1F5", 7.5)
    arrow(13, 30.5, 17, 30.5); arrow(38, 30.5, 42, 31)
    heads = [("common", POS, 30), ("mid", GREY, 21.5), ("rare", ACC, 13), ("serious-rare", CAU, 4.5)]
    for name, c, y in heads:
        box(64, y, 15, 7, name + "\nhead", c, "white", 7)
        arrow(54, 31, 64, y + 3.5, "#B7BCC4", lw=0.8)
    # trunk transfer: two vertical green arrows just LEFT of the head column (clear of boxes)
    arrow(62.5, 30.5, 62.5, 17, POS, "-|>", lw=1.3)
    arrow(60.8, 30.5, 60.8, 8.5, POS, "-|>", lw=1.3)
    ax.text(55.5, 11.5, "trunk\ntransfer", fontsize=7, color=POS, va="center",
            ha="center", fontweight="bold")
    # evaluation
    box(85, 13, 14, 13, "per-band\nmacro-AUROC\nwarm · S1 · cold", "#333333", "white", 6.8)
    for _, _, y in heads:
        arrow(79, y + 3.5, 85, 19.5, "#CBD0D6", lw=0.7)
    ax.text(50, 39, "Frequency-stratified transfer architecture", ha="center", fontsize=9, fontweight="bold")
    fig.savefig(OUT / "fig_architecture.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    fig_arch(); fig_warm(); fig_boundary(); fig_methods(); fig_compare()
    print("figures written to", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(" ", p.name)

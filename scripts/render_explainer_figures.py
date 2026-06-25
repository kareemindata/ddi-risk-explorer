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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "research" / "reports" / "figures"
BLUE, GREEN, GOLD, RED, INK, GREY, PURP = "#2f6fb0", "#3a8a52", "#bf922a", "#b04a4a", "#1f2733", "#9aa3b2", "#8a5ab0"
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})


def box(ax, x, y, w, h, t, fc, ec=None, fs=9, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec or INK, lw=1.3))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, x1, y1, x2, y2, c=INK):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.5, color=c))


# ---------------- worked (illustrative) example ----------------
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


# ---------------- real example from the actual data ----------------
def fig_real_example():
    fig, ax = plt.subplots(figsize=(9.2, 4.2)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 6)
    ax.set_title("A REAL pair from TWOSIDES: Aspirin + Simvastatin (5,700 co-reported side effects)",
                 fontsize=11.5, weight="bold")
    box(ax, 0.3, 2.4, 2.4, 1.4, "Aspirin\n+\nSimvastatin", "#e9f1fb", BLUE, 11)
    arrow(ax, 2.7, 3.1, 3.6, 3.1)
    common = ["Diarrhoea", "Application-site rash", "Chronic fatigue"]
    serious = ["Spinal epidural haemorrhage", "Haemorrhage coronary artery", "Subacute hepatic failure"]
    box(ax, 3.7, 3.5, 3.9, 2.1, "COMMON  (band: common)\n\n• " + "\n• ".join(common), "#eaf2fb", BLUE, 9.2)
    box(ax, 3.7, 0.5, 3.9, 2.6, "SERIOUS-RARE  (rare/extreme + severe)\n\n• " + "\n• ".join(serious),
        "#fbeceb", RED, 9.2)
    box(ax, 8.2, 3.5, 3.5, 2.1, "the field DELETES\nthese (frequent only)", "#eef3f9", GREY, 9, GREY)
    box(ax, 8.2, 0.5, 3.5, 2.6, "WE KEEP these —\nthe whole point\n(rare + serious)", "#eafaef", GREEN, 9.4, GREEN)
    arrow(ax, 7.6, 4.55, 8.2, 4.55, GREY); arrow(ax, 7.6, 1.8, 8.2, 1.8, GREEN)
    ax.text(6, -0.15, "These are co-reported in FAERS (TWOSIDES) — real associations, not all proven causation.",
            ha="center", fontsize=8, color=GREY, style="italic")
    fig.savefig(OUT / "ar_real_example.png"); plt.close(fig)


# ---------------- architecture ----------------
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


# ---------------- GINE encoder (atoms -> message passing -> pool) ----------------
def fig_gnn():
    fig, ax = plt.subplots(figsize=(9.6, 3.6)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 5)
    ax.set_title("Inside the GINE encoder: a molecule graph → one 128-d vector", fontsize=11.5, weight="bold")
    pos = {0: (1.4, 2.6), 1: (2.3, 3.5), 2: (3.2, 2.6), 3: (2.3, 1.6), 4: (0.5, 3.4), 5: (0.5, 1.7)}
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (0, 5)]
    for i, j in edges:
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color=GREY, lw=2.4, zorder=1)
    for x, y in pos.values():
        ax.add_patch(Circle((x, y), 0.28, color=BLUE, zorder=2, ec="white", lw=1.5))
    ax.text(1.85, 0.7, "molecule\natoms = nodes · bonds = edges\n(77 atom + 14 bond features)",
            ha="center", fontsize=8)
    arrow(ax, 3.7, 2.6, 5.0, 2.6)
    box(ax, 5.0, 1.9, 2.5, 1.4, "4× message\npassing\n(GINEConv)", "#eaf6ee", GREEN, 9)
    arrow(ax, 7.5, 2.6, 8.5, 2.6)
    box(ax, 8.5, 1.9, 2.3, 1.4, "pool\nmean + max\n+ sum", "#fdf6e6", GOLD, 9)
    arrow(ax, 10.8, 2.6, 11.5, 2.6)
    box(ax, 11.3, 2.0, 1.5, 1.2, "128-d\nvector", "#e9f1fb", BLUE, 9)
    ax.text(6.5, 0.4, "Pretrained on DrugBank, then frozen.", ha="center", fontsize=8.5,
            color=PURP, style="italic")
    fig.savefig(OUT / "ar_gnn.png"); plt.close(fig)


# ---------------- data overview (FIXED: no overlapping donut labels) ----------------
def fig_data():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.0),
                                 gridspec_kw={"width_ratios": [1.15, 1]})
    seg = [("graph / small-molecule", 1499, GREEN), ("unmapped", 178, "#c98a3a"),
           ("biologic", 99, RED), ("combination", 62, PURP), ("inorganic", 58, BLUE),
           ("vaccine", 20, "#5a8a8a")]
    left = 0
    for nm, v, c in seg:
        a1.barh(0, v, left=left, height=0.5, color=c, edgecolor="white", label=f"{nm}  ({v})")
        if v >= 120:
            a1.text(left + v / 2, 0, str(v), ha="center", va="center", color="white", fontsize=9, weight="bold")
        left += v
    a1.set_xlim(0, 1916); a1.set_ylim(-0.6, 0.6); a1.set_yticks([]); a1.set_xlabel("number of drugs")
    a1.set_title("1,916 drugs — all kept (no-drop)\n1,499 graph + 417 non-graph", fontsize=10)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8, frameon=False)
    lay = ["common", "mid", "rare", "serious_rare"]; cnt = [4684, 1967, 4879, 1195]
    a2.bar(lay, cnt, color=[BLUE, "#5a86b8", GOLD, RED])
    for i, c in enumerate(cnt):
        a2.text(i, c + 90, f"{c:,}", ha="center", fontsize=9)
    a2.set_ylabel("# side-effect labels"); a2.set_ylim(0, 5600)
    a2.set_title("12,725 side-effect labels → 4 layers", fontsize=10)
    a2.tick_params(axis="x", labelsize=8.5)
    fig.subplots_adjust(wspace=0.3)
    fig.savefig(OUT / "ar_data.png"); plt.close(fig)


# ---------------- layers explained (with real example side effects) ----------------
def fig_layers():
    fig, ax = plt.subplots(figsize=(9.4, 4.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 9)
    ax.set_title("The 4 layers (a partition of the 12,725 labels) + a real example each",
                 fontsize=11.5, weight="bold")
    rows = [("common", 4684, "≥200", "Diarrhoea, Nausea", BLUE, "#eaf2fb"),
            ("mid", 1967, "50–199", "Application-site rash", "#5a86b8", "#eef3fa"),
            ("rare", 4879, "<50 (not serious)", "Splinter haemorrhages", GOLD, "#fdf6e6"),
            ("serious_rare", 1195, "<50 AND serious/fatal", "Spinal epidural haemorrhage", RED, "#fbeceb")]
    for i, (nm, cnt, freq, ex, c, fc) in enumerate(rows):
        y = 7.0 - i * 1.85
        box(ax, 0.3, y, 2.6, 1.45, f"{nm}\n{cnt:,} labels", fc, c, 10, c)
        box(ax, 3.2, y, 2.7, 1.45, f"frequency\n{freq}", "#f7f9fc", GREY, 8.6)
        box(ax, 6.1, y, 5.5, 1.45, f"example side effect:\n{ex}", "#ffffff", GREY, 9)
    ax.text(6, 0.15, "Each layer is scored on its own — so the rare/serious tail can't hide behind common labels.",
            ha="center", fontsize=8.5, color=INK, style="italic")
    fig.savefig(OUT / "ar_layers.png"); plt.close(fig)


# ---------------- metrics: AP is not accuracy — it's lift over chance ----------------
def fig_metrics():
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    lay = ["common", "mid", "rare", "serious_rare"]
    base = [0.0429, 0.000786, 0.0000824, 0.0000821]   # warm random baselines
    ap = [0.710, 0.141, 0.051, 0.067]                  # warm model AP (best per layer)
    x = np.arange(len(lay)); w = 0.38
    ax.bar(x - w / 2, base, w, color=GREY, label="random / chance (base rate)")
    ax.bar(x + w / 2, ap, w, color=GREEN, label="our model (AP)")
    ax.set_yscale("log"); ax.set_ylim(3e-5, 3.2)
    for i in range(len(lay)):
        ax.text(i + w / 2, ap[i] * 1.5, f"{ap[i]/base[i]:.0f}× chance", ha="center",
                fontsize=8.8, color=GREEN, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(lay, fontsize=9); ax.set_ylabel("score (log)")
    ax.set_title("AP is NOT accuracy — it is the model's LIFT over random (Warm split)", fontsize=11)
    ax.legend(fontsize=9, loc="lower left"); ax.grid(axis="y", alpha=.3, which="both")
    ax.text(0.5, 1.7, "serious_rare AP 0.067 looks small — but random ≈ 0.00008,\nso it is ~811× better than chance",
            ha="center", fontsize=8.6, color=RED,
            bbox=dict(boxstyle="round", fc="#fbeceb", ec=RED, alpha=.95))
    fig.savefig(OUT / "ar_metrics.png"); plt.close(fig)


# ---------------- results per layer (cold vs warm) ----------------
def fig_results():
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    lay = ["common", "mid", "rare", "serious_rare"]
    cold = [0.334, 0.0020, 0.0002, 0.0002]; warm = [0.710, 0.141, 0.051, 0.067]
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


# ---------------- benchmark ----------------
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
    for i, note in enumerate(["964 labels\nbalanced neg.\nseen drugs",
                              "12,725 labels\nfull imbalance\nseen drugs",
                              "12,725 labels\nfull imbalance\nUNSEEN drugs"]):
        ax.text(i, -0.16, note, ha="center", fontsize=7.5, color=GREY, transform=ax.get_xaxis_transform())
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(OUT / "ar_benchmark.png"); plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_example, fig_real_example, fig_architecture, fig_gnn, fig_data,
              fig_layers, fig_metrics, fig_results, fig_benchmark):
        f(); print("wrote", f.__name__.replace("fig_", "ar_") + ".png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

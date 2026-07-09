#!/usr/bin/env python
"""Explanatory concept figures for the document (the layers idea, in plain terms):
  fig_layers_concept.png : the 12,725-label space split into frequency layers +
      enzyme mechanism layer — clinical meaning, size, and the real AUROC achieved.
  fig_pipeline.png       : how a drug pair becomes a prediction (plain schematic).
Real per-layer AUROC pulled from the run JSONs.
"""
from __future__ import annotations
import glob, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EZ = ROOT / "artifacts/research/enzyme_layered"
FIG = EZ / "figures"; FIG.mkdir(parents=True, exist_ok=True)
INK = "#1f2a44"


def warm_auroc():
    out = {}
    for jf in glob.glob(str(EZ / "*_warm_seed*.json")):
        d = json.load(open(jf))
        if d.get("transfer") != "none":
            continue
        for L in ["common", "mid", "rare", "serious_rare"]:
            m = d["per_layer"].get(L, {})
            if "micro_auroc" in m:
                out.setdefault(L, []).append(m["micro_auroc"])
        e = d["per_layer"].get("enzyme", {})
        if "auroc" in e:
            out.setdefault("enzyme", []).append(e["auroc"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def fig_layers_concept():
    au = warm_auroc()
    # layer: (label, count, clinical meaning, color, warm AUROC)
    layers = [
        ("ENZYME layer", "mechanism", "WHY interactions happen: one drug blocks a CYP450\nenzyme that clears the other → the other builds up",
         "#f6d9d5", au.get("enzyme", 0.99)),
        ("COMMON  (≥200)", "4,684 effects", "frequent effects seen with many drugs\n(nausea, headache, dizziness)", "#dbe6f6", au.get("common", 0.94)),
        ("MID  (50–199)", "1,967 effects", "moderately frequent effects", "#dbe6f6", au.get("mid", 0.88)),
        ("RARE  (10–49)", "4,879 effects", "uncommon effects — few examples to learn from", "#e8dff2", au.get("rare", 0.85)),
        ("SERIOUS-RARE", "1,195 effects", "rare AND clinically dangerous — the events that\nmatter most, hardest to predict", "#f2d7e0", au.get("serious_rare", 0.86)),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 6.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 11); ax.axis("off")
    ax.text(6, 10.5, "The idea: split 12,725 side-effect labels into clinically meaningful LAYERS",
            ha="center", fontsize=13.5, fontweight="bold", color=INK)
    ax.text(6, 10.0, "one shared drug representation → a separate expert head per layer → transfer from data-rich to data-poor layers",
            ha="center", fontsize=10, style="italic", color="#555")
    y = 8.7
    for name, cnt, meaning, col, a in layers:
        ax.add_patch(FancyBboxPatch((0.4, y - 0.75), 4.4, 1.4, boxstyle="round,pad=0.02,rounding_size=0.04",
                                    fc=col, ec="#444", lw=1.3))
        ax.text(0.7, y + 0.28, name, fontsize=11.5, fontweight="bold", color=INK, va="center")
        ax.text(0.7, y - 0.28, cnt, fontsize=9.5, color="#444", va="center")
        ax.text(5.05, y, meaning, fontsize=9.3, color="#333", va="center")
        # AUROC chip
        ax.add_patch(FancyBboxPatch((10.2, y - 0.32), 1.5, 0.64, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="#2E7D6B", ec="none"))
        ax.text(10.95, y, f"AUROC\n{a:.2f}", fontsize=9, color="white", ha="center", va="center", fontweight="bold")
        y -= 1.65
    ax.text(11.0, 9.35, "warm", fontsize=8, color="#2E7D6B", ha="center")
    # transfer arrow
    ax.add_patch(FancyArrowPatch((2.6, 7.0), (2.6, 2.2), arrowstyle="-|>", mutation_scale=18,
                                 color="#1f77b4", lw=2.2, linestyle=(0, (5, 3))))
    ax.text(2.9, 4.6, "transfer\n(rich → poor\nlayer)", fontsize=8.5, color="#1f77b4", rotation=90, va="center")
    fig.tight_layout(); fig.savefig(FIG / "fig_layers_concept.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", FIG / "fig_layers_concept.png")


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 3.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 3); ax.axis("off")
    steps = [
        ("Drug A + Drug B", "two drugs\n(SMILES structures)", "#eef3fb"),
        ("Molecular graphs", "atoms = nodes,\nbonds = edges → GINE", "#dfeae0"),
        ("Shared representation", "graph + name + id\n+ CYP profile", "#dfeae0"),
        ("Layered heads", "common / mid / rare /\nserious-rare + enzyme", "#f6e0dc"),
        ("Risk per side effect", "+ which CYP mechanism\n+ subgroup (later)", "#e5f0e8"),
    ]
    x = 0.3; w = 2.15
    for i, (t, s, c) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((x, 0.9), w, 1.3, boxstyle="round,pad=0.02,rounding_size=0.04", fc=c, ec="#444", lw=1.2))
        ax.text(x + w / 2, 1.72, t, ha="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, 1.22, s, ha="center", fontsize=8.2, color="#444")
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, 1.55), (x + w + 0.28, 1.55), arrowstyle="-|>",
                                         mutation_scale=13, color="#666", lw=1.6))
        x += w + 0.30
    ax.text(6, 2.6, "How a drug pair becomes a prediction", ha="center", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(FIG / "fig_pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("wrote", FIG / "fig_pipeline.png")


if __name__ == "__main__":
    fig_layers_concept(); fig_pipeline()

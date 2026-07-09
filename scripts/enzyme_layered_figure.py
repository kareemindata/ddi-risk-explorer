#!/usr/bin/env python
"""Figures for the enzyme-layered experiment:
  fig1: tail micro-AP (rare / serious_rare) x transfer {none, common, enzyme}, warm+cold.
  fig2: the enzyme layer itself (structure->mechanism) micro-AP vs its random baseline.
Honest: AP on gold TWOSIDES labels for the tail; the enzyme target is the weak
mechanism flag (labelled as such).
Run after scripts/run_enzyme_layered.py.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EZ = ROOT / "artifacts" / "research" / "enzyme_layered"
FIG = EZ / "figures"
TRANSFERS = ["none", "common", "enzyme"]
COLORS = {"none": "#9e9e9e", "common": "#1f77b4", "enzyme": "#d62728"}
TR_LABEL = {"none": "no transfer", "common": "common→tail\n(freq transfer)",
            "enzyme": "enzyme→tail\n(mechanism)"}


def main() -> int:
    agg_p = EZ / "enzyme_layered_agg.csv"
    if not agg_p.exists():
        print("no enzyme_layered_agg.csv — run the experiment first."); return 1
    agg = pd.read_csv(agg_p)
    FIG.mkdir(parents=True, exist_ok=True)

    def get(split, layer, transfer):
        r = agg[(agg.split == split) & (agg.layer == layer) & (agg.transfer == transfer)]
        if r.empty:
            return np.nan, 0.0
        s = r.micro_ap_std.iloc[0]
        return float(r.micro_ap_mean.iloc[0]), (0.0 if pd.isna(s) else float(s))

    # fig1: tail transfer comparison
    tail = ["rare", "serious_rare"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for i, split in enumerate(["warm", "cold"]):
        for j, layer in enumerate(tail):
            ax = axes[i, j]
            means = [get(split, layer, t)[0] for t in TRANSFERS]
            errs = [get(split, layer, t)[1] for t in TRANSFERS]
            x = np.arange(len(TRANSFERS))
            bars = ax.bar(x, means, yerr=errs, capsize=4,
                          color=[COLORS[t] for t in TRANSFERS], alpha=0.9)
            ax.set_title(f"{split} · {layer}", fontsize=11, fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels([TR_LABEL[t] for t in TRANSFERS], fontsize=8)
            if j == 0:
                ax.set_ylabel("micro-AP (gold TWOSIDES)")
            for b, m in zip(bars, means):
                if not np.isnan(m):
                    ax.text(b.get_x() + b.get_width() / 2, m, f"{m:.4f}",
                            ha="center", va="bottom", fontsize=8)
            ax.grid(axis="y", ls=":", alpha=0.4)
    fig.suptitle("Does transfer lift the rare / serious-rare tail?  none vs common (freq) vs enzyme (mechanism)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "enzyme_transfer_tail.png", dpi=140)
    plt.close(fig)

    # fig2: enzyme layer standalone
    fig, ax = plt.subplots(figsize=(6, 4.2))
    splits = ["warm", "cold"]
    means = [get(s, "enzyme", "none")[0] for s in splits]
    errs = [get(s, "enzyme", "none")[1] for s in splits]
    x = np.arange(len(splits))
    ax.bar(x, means, yerr=errs, capsize=5, color="#2ca02c", alpha=0.9, label="enzyme micro-AP")
    ax.axhline(0.0445, ls="--", color="k", alpha=0.6, label="random baseline (~4.45%)")
    ax.set_xticks(x); ax.set_xticklabels(splits)
    ax.set_ylabel("micro-AP"); ax.set_title("Enzyme layer: structure → CYP mechanism", fontweight="bold")
    for xi, m in zip(x, means):
        if not np.isnan(m):
            ax.text(xi, m, f"{m:.3f}", ha="center", va="bottom", fontsize=9)
    ax.legend(fontsize=8); ax.grid(axis="y", ls=":", alpha=0.4)
    fig.tight_layout(); fig.savefig(FIG / "enzyme_layer_standalone.png", dpi=140)
    plt.close(fig)
    print("wrote", FIG / "enzyme_transfer_tail.png", "and", FIG / "enzyme_layer_standalone.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

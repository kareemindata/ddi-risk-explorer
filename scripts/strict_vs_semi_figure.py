#!/usr/bin/env python
"""RQ3 figure: how does tightening the cold split (semi = >=1 unseen -> strict =
both unseen) change the tail? Side-by-side tail micro-AP (rare / serious_rare) for
none/common/enzyme transfer, on the COLD split, strict vs semi. Also shows the
enzyme layer's cold generalisation under each split.
Run after both experiments finish.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STRICT = ROOT / "artifacts/research/enzyme_layered/enzyme_layered_agg.csv"
SEMI = ROOT / "artifacts/research/enzyme_layered_semicold/enzyme_layered_agg.csv"
FIG = ROOT / "artifacts/research/enzyme_layered/figures"
TRANSFERS = ["none", "common", "enzyme"]
COLORS = {"none": "#9e9e9e", "common": "#1f77b4", "enzyme": "#d62728"}


def get(a, split, layer, transfer):
    r = a[(a.split == split) & (a.layer == layer) & (a.transfer == transfer)]
    if r.empty:
        return np.nan, 0.0
    s = r.micro_ap_std.iloc[0]
    return float(r.micro_ap_mean.iloc[0]), (0.0 if pd.isna(s) else float(s))


def main() -> int:
    if not (STRICT.exists() and SEMI.exists()):
        print("need both aggs; strict=", STRICT.exists(), "semi=", SEMI.exists()); return 1
    astrict, asemi = pd.read_csv(STRICT), pd.read_csv(SEMI)
    FIG.mkdir(parents=True, exist_ok=True)
    layers = ["rare", "serious_rare"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i, (aname, a) in enumerate([("semi cold (≥1 unseen)", asemi), ("strict cold (both unseen)", astrict)]):
        for j, layer in enumerate(layers):
            ax = axes[i, j]
            means = [get(a, "cold", layer, t)[0] for t in TRANSFERS]
            errs = [get(a, "cold", layer, t)[1] for t in TRANSFERS]
            x = np.arange(len(TRANSFERS))
            ax.bar(x, means, yerr=errs, capsize=4, color=[COLORS[t] for t in TRANSFERS], alpha=0.9)
            ax.set_title(f"{aname} · {layer}", fontsize=10, fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(TRANSFERS, fontsize=9)
            if j == 0:
                ax.set_ylabel("cold micro-AP (gold)")
            for xi, m in zip(x, means):
                if not np.isnan(m):
                    ax.text(xi, m, f"{m:.4f}", ha="center", va="bottom", fontsize=7)
            ax.grid(axis="y", ls=":", alpha=0.4)
    fig.suptitle("RQ3 — tightening the cold split (semi → strict): the tail collapses regardless of transfer",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG / "strict_vs_semi_cold_tail.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

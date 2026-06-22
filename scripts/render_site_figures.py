#!/usr/bin/env python
"""Extra site visualizations, rendered ONLY from committed numbers (no modeling).

Outputs -> artifacts/research/reports/figures/:
  fig4_longtail.png          label-frequency long tail + serious overlay + deletion line
  fig5_deletion_illusion.png the denominator paradox (kept/deleted + macro-AP)
  fig6_loss_tail.png         serious-rare AP per loss + rare-labels-recovered count
  fig7_drug_coverage.png     no-drop drug coverage vs what graph-only drops
  fig8_faers_signal.png      external FAERS PRR>=2 signal: positives vs controls vs neg
  fig9_ranking_reality.png   honest limit: global Top-K all-common + calibration gap
  fig10_stage4.png           Stage-4: coverage up, predictive effect null

Sources: rq5_full_label_band_index.csv, rq5_full_metrics.json, paper/companion text.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "artifacts" / "research" / "reports" / "figures"
BLUE, RED, GREEN, GOLD, GREY, INK = "#3b6fb0", "#b04a4a", "#3a8a3a", "#c79a2a", "#9aa3af", "#1c2430"
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})

# committed counts (rq5_full_label_band_index.csv / coverage)
BANDS = ["common\n(≥200)", "mid\n(50–200)", "rare\n(10–50)", "extreme\n(1–10)", "absent\n(0)"]
LBL = [4684, 1967, 2363, 3254, 457]
SER = [920, 376, 451, 647, 97]


def fig4():
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(BANDS))
    ax.bar(x, LBL, color=[GREEN] + [RED] * 4, alpha=.35, label="all labels in band")
    ax.bar(x, SER, color=[GREEN] + [RED] * 4, label="serious/severe/fatal labels")
    ax.set_yscale("log"); ax.set_ylim(20, 60000)
    ax.set_xticks(x); ax.set_xticklabels(BANDS)
    ax.set_ylabel("number of MedDRA labels (log)")
    ax.set_title("Fig. 4 — The long tail: most labels are rare, and the tail is full of serious events",
                 pad=12)
    for xi, l in enumerate(LBL):
        ax.text(xi, l * 1.10, f"{l:,}", ha="center", fontsize=8, color=INK)
    ax.axvline(0.5, color=INK, ls="--", lw=1.1)
    ax.text(-0.35, 17000, "≥200 cut keeps\nonly ‘common’ →", ha="left", fontsize=8.2, color=GREEN, weight="bold")
    ax.text(2.55, 20000, "DELETED by ≥200 cut: 8,041 labels (63%), incl. all 1,098 serious-rare",
            ha="center", fontsize=8.4, color=RED, weight="bold")
    ax.legend(loc="center right", fontsize=8, framealpha=.95)
    fig.savefig(OUT / "fig4_longtail.png"); plt.close(fig)


def fig5():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    # panel A: kept vs deleted
    a1.bar(["TWOSIDES\nlabel space"], [4684], color=GREEN, label="kept (common, 4,684)")
    a1.bar(["TWOSIDES\nlabel space"], [8041], bottom=[4684], color=RED, label="deleted by ≥200 cut (8,041)")
    a1.text(0, 4684 / 2, "KEPT 4,684\n(0 serious-rare)", ha="center", va="center", color="white", fontsize=9, weight="bold")
    a1.text(0, 4684 + 8041 / 2, "DELETED 8,041\n= 63% of labels\nincl. ALL serious-rare", ha="center",
            va="center", color="white", fontsize=9, weight="bold")
    a1.set_ylabel("labels"); a1.set_title("Fig. 5a — Deletion is a safety decision")
    a1.legend(loc="lower center", fontsize=8, bbox_to_anchor=(.5, -.28), ncol=1)
    # panel B: the macro paradox
    bars = a2.bar(["threshold-delete", "full-data ASL\n(no-drop)"], [0.0714, 0.0304],
                  color=[RED, GREEN])
    a2.set_ylabel("macro-AUPRC"); a2.set_ylim(0, 0.095)
    a2.set_title("Fig. 5b — Why the ‘winning’ number is an illusion")
    a2.text(0, 0.0714 + 0.004, "0.0714", ha="center", fontsize=10, weight="bold")
    a2.text(1, 0.0304 + 0.004, "0.0304", ha="center", fontsize=10, weight="bold")
    a2.text(0, 0.030, "over 4,684 easy labels\n0 serious-rare evaluated\n96.7% of serious MISSED",
            ha="center", fontsize=7.8, color="white", weight="bold")
    a2.text(1, 0.012, "over 10,773 labels\n771 serious-rare\nevaluated", ha="center", fontsize=7.8,
            color="white", weight="bold")
    a2.annotate("higher ≠ better:\nsmaller, easier denominator", xy=(0, 0.0714), xytext=(0.35, 0.086),
                fontsize=8, color=RED, ha="center",
                arrowprops=dict(arrowstyle="->", color=RED))
    fig.savefig(OUT / "fig5_deletion_illusion.png"); plt.close(fig)


def fig6():
    arms = ["weighted-BCE", "hybrid BCE", "id/name/cat", "DB-loss", "focal", "ASL (selected)"]
    sr = [0.00056, 0.00060, 0.00072, 0.00076, 0.00148, 0.00203]
    recovered = [0, 1, 3, 7, 21, 44]  # rare labels with AP>0.05
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(len(arms))
    cols = [GREY, GREY, GREY, GREY, GOLD, GREEN]
    ax.bar(x, sr, color=cols)
    ax.set_xticks(x); ax.set_xticklabels(arms)
    ax.set_ylabel("serious-rare AUPRC", color=INK); ax.set_ylim(0, 0.0023)
    ax.set_title("Fig. 6 — Only asymmetric loss meaningfully lifts the serious-rare tail")
    for xi, v in enumerate(sr):
        ax.text(xi, v + 0.00004, f"{v:.5f}", ha="center", fontsize=7.6)
    ax.annotate("3.4× over BCE", xy=(5, 0.00203), xytext=(3.4, 0.00215),
                fontsize=9, color=GREEN, weight="bold", arrowprops=dict(arrowstyle="->", color=GREEN))
    ax2 = ax.twinx()
    ax2.plot(x, recovered, "o--", color=RED, lw=1.4, ms=6)
    ax2.set_ylabel("rare labels with AP>0.05 (count)", color=RED)
    ax2.tick_params(axis="y", colors=RED); ax2.set_ylim(0, 55)
    ax2.text(1.7, 44, "rare labels recovered\n(AP>0.05):  1 → 44", ha="center", fontsize=8.2,
             color=RED, bbox=dict(boxstyle="round", fc="#fbeceb", ec=RED, alpha=.9))
    fig.savefig(OUT / "fig6_loss_tail.png"); plt.close(fig)


def fig7():
    fig, ax = plt.subplots(figsize=(8.4, 2.7))
    seg = [("molecular graph", 1499, GREEN),
           ("unresolved small-mol", 178, "#c98a3a"),
           ("biologic", 99, RED),
           ("combination", 62, "#8a5ab0"),
           ("inorganic/electrolyte", 58, BLUE),
           ("vaccine", 20, "#5a8a8a")]
    left = 0
    for name, v, c in seg:
        ax.barh(0, v, left=left, color=c, edgecolor="white")
        if v > 50:
            ax.text(left + v / 2, 0, f"{name}\n{v}", ha="center", va="center", color="white",
                    fontsize=7.6, weight="bold")
        left += v
    ax.set_xlim(0, 1916); ax.set_ylim(-.6, .6); ax.set_yticks([])
    ax.set_xlabel("drugs (total 1,916)")
    ax.set_title("Fig. 7 — No-drop coverage: every drug kept; graph-only would drop the 417 on the right")
    ax.annotate("graph-only DROPS these 417 drugs (21.8%) → 25.5% of all pairs",
                xy=(1499 + 200, 0.0), xytext=(1100, 0.52), fontsize=8.2, color=RED, weight="bold")
    fig.savefig(OUT / "fig7_drug_coverage.png"); plt.close(fig)


def fig8():
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    labels = ["provisional\npositives", "unsupported\ncontrols", "hard\nnegatives"]
    vals = [0.525, 0.095, 0.0]
    ax.bar(labels, vals, color=[GREEN, GOLD, GREY])
    ax.set_ylabel("share with FAERS PRR ≥ 2 co-report signal"); ax.set_ylim(0, 0.62)
    ax.set_title("Fig. 8 — The evidence layer discriminates (external FAERS, not the model)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=10, weight="bold")
    ax.text(0.5, 0.45, "honest caveats:\n• 30/80 positives are malignancy → indication confounding\n"
                       "• 19/200 ‘controls’ carry surprise signal → reclassify\n"
                       "FAERS is a statistical signal, NOT causation",
            fontsize=7.8, color=INK, bbox=dict(boxstyle="round", fc="#fbf3df", ec=GOLD))
    fig.savefig(OUT / "fig8_faers_signal.png"); plt.close(fig)


def fig9():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    # panel A: global top-K composition
    a1.bar(["common", "mid", "rare", "extreme"], [100, 0, 0, 0], color=[BLUE, GREY, GREY, GREY])
    a1.set_ylabel("% of model's global Top-K"); a1.set_ylim(0, 110)
    a1.set_title("Fig. 9a — Global Top-K is 100% common-band")
    a1.text(0, 102, "100%", ha="center", fontsize=10, weight="bold")
    a1.text(1.6, 60, "serious-rare labels rank\n≈7,000–12,000 of 12,725\n→ use the serious-rare-\nrestricted view instead",
            fontsize=8, color=RED, ha="center")
    # panel B: calibration gap
    a2.bar(["mean predicted\nscore", "actual positive\nrate"], [0.22, 0.015], color=[GOLD, INK])
    a2.set_ylabel("probability"); a2.set_ylim(0, 0.27)
    a2.set_title("Fig. 9b — Scores are uncalibrated (ECE 0.14–0.28)")
    a2.text(0, 0.232, "0.22", ha="center", fontsize=10, weight="bold")
    a2.text(1, 0.027, "0.015", ha="center", fontsize=10, weight="bold")
    a2.annotate("~15× over-confident →\na ranking signal, NOT a probability", xy=(1, 0.015),
                xytext=(0.5, 0.16), fontsize=8, color=RED, ha="center",
                arrowprops=dict(arrowstyle="->", color=RED))
    fig.savefig(OUT / "fig9_ranking_reality.png"); plt.close(fig)


def fig10():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    a1.bar(["before", "after\nrecovery"], [157889, 161346], color=[GREY, GREEN])
    a1.set_ylim(150000, 163000); a1.set_ylabel("both-graph pairs")
    a1.set_title("Fig. 10a — Stage-4 recovery improves coverage")
    a1.text(0, 158200, "157,889", ha="center", fontsize=9)
    a1.text(1, 161700, "161,346\n(+3,457)", ha="center", fontsize=9, weight="bold", color=GREEN)
    # panel B: predictive null
    metrics = ["serious-rare", "rare", "extreme"]
    y = np.arange(len(metrics))
    a2.errorbar([0, 0, 0], y, xerr=[0.0013, 0.0015, 0.0006], fmt="D", color=GREY, ecolor=GREY, capsize=4)
    a2.axvline(0, color=RED, ls="--", lw=1.2)
    a2.set_yticks(y); a2.set_yticklabels(metrics); a2.set_xlim(-0.0025, 0.0025)
    a2.set_xlabel("Δ recovered − current (paired 95% CI)")
    a2.set_title("Fig. 10b — …but the predictive effect is NULL")
    a2.text(0, 2.4, "all CIs include 0 → no seed-stable gain\nrecovery = integrity/coverage, not accuracy",
            ha="center", fontsize=8, color=RED)
    a2.set_ylim(-0.6, 2.8)
    fig.savefig(OUT / "fig10_stage4.png"); plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig4, fig5, fig6, fig7, fig8, fig9, fig10):
        f()
    print("rendered site figures ->", OUT)
    for p in sorted(OUT.glob("fig[4-9]*.png")) + sorted(OUT.glob("fig10*.png")):
        print("  ", p.name, f"({p.stat().st_size//1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

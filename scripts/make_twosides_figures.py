#!/usr/bin/env python
"""Render Layer 2 (TwoSides) figures for the README from sweep artefacts.

Inputs:
    artifacts/metrics/twosides_sweep.json
    artifacts/metrics/twosides_th{200,500,1000,2000}.json

Outputs:
    artifacts/figures/twosides_threshold_sweep.png
        Bar chart of macro-AUROC + macro-AP per threshold, with the
        deployment quality bar drawn at 0.95 for context.
    artifacts/figures/twosides_per_label_auroc.png
        Histogram of per-label AUROC for the densest passable threshold
        (or the closest near-miss when the gate fails). Marks the 0.95 bar
        and reports what fraction of labels clear it.
    artifacts/figures/twosides_label_count_vs_threshold.png
        Number of labels retained at each threshold + how many clear
        AUROC >= 0.95 (small bars overlaid on big bars).
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METRICS = ROOT / "artifacts" / "metrics"
FIGS = ROOT / "artifacts" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

QUALITY_AUROC = 0.95
QUALITY_FRACTION = 0.70


def load_sweep() -> dict:
    p = METRICS / "twosides_sweep.json"
    if not p.exists():
        print(f"Missing {p}", file=sys.stderr)
        sys.exit(1)
    return json.loads(p.read_text())


def load_per_threshold(threshold: int) -> dict | None:
    p = METRICS / f"twosides_th{threshold}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def figure_threshold_sweep(sweep: dict) -> None:
    rows = sweep["sweep"]
    thresholds = [r["threshold"] for r in rows]
    aurocs = [r["test_macro_auroc"] for r in rows]
    aps = [r["test_macro_ap"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(thresholds))
    width = 0.36
    ax.bar(x - width / 2, aurocs, width, label="macro-AUROC", color="#7c3aed")
    ax.bar(x + width / 2, aps, width, label="macro-AP", color="#db2777")

    ax.axhline(QUALITY_AUROC, color="#0f172a", linestyle="--", linewidth=1.2,
               label=f"deployment gate ({QUALITY_AUROC:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"≥{t}\n({r['num_labels']} SEs)" for t, r in zip(thresholds, rows)])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score")
    ax.set_title("TwoSides threshold sweep — macro AUROC + AP per frequency cutoff")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")

    for i, (a, p) in enumerate(zip(aurocs, aps)):
        ax.text(i - width / 2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8.5)
        ax.text(i + width / 2, p + 0.01, f"{p:.3f}", ha="center", fontsize=8.5)

    fig.tight_layout()
    out = FIGS / "twosides_threshold_sweep.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"Wrote {out}")


def figure_per_label_auroc(sweep: dict) -> None:
    """Pick the densest threshold that has the most labels >=0.95 (near-miss
    if no winner). Histogram its per-label AUROC."""
    rows = sweep["sweep"]
    chosen = max(rows, key=lambda r: (r["labels_at_auroc_0.95"], -r["threshold"]))
    threshold = chosen["threshold"]
    detail = load_per_threshold(threshold)
    if detail is None:
        print(f"Skipping per-label histogram: no detail JSON for th={threshold}")
        return

    aurocs = np.array([
        p["auroc"] for p in detail["test_per_label"] if p["auroc"] is not None
    ])
    aurocs = aurocs[~np.isnan(aurocs)]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(aurocs, bins=40, color="#7c3aed", edgecolor="white", alpha=0.85)
    ax.axvline(QUALITY_AUROC, color="#dc2626", linestyle="--", linewidth=1.5,
               label=f"deployment gate ({QUALITY_AUROC:.2f})")
    ax.axvline(float(np.mean(aurocs)), color="#0f172a", linestyle=":", linewidth=1.2,
               label=f"macro-AUROC ({np.mean(aurocs):.3f})")

    n_passing = int((aurocs >= QUALITY_AUROC).sum())
    ax.set_title(
        f"TwoSides — per-label AUROC distribution (threshold ≥{threshold}, "
        f"{len(aurocs)} labels) · {n_passing} clear 0.95 ({100 * n_passing / len(aurocs):.1f}%)"
    )
    ax.set_xlabel("per-label AUROC")
    ax.set_ylabel("number of side effects")
    ax.set_xlim(0.4, 1.02)
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out = FIGS / "twosides_per_label_auroc.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"Wrote {out}")


def figure_label_count(sweep: dict) -> None:
    rows = sweep["sweep"]
    thresholds = [r["threshold"] for r in rows]
    total = [r["num_labels"] for r in rows]
    passing = [r["labels_at_auroc_0.95"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(thresholds))
    width = 0.55
    ax.bar(x, total, width, color="#cbd5e1", label="labels in vocabulary")
    ax.bar(x, passing, width, color="#16a34a", label="labels with AUROC ≥ 0.95")

    for i, (t, p) in enumerate(zip(total, passing)):
        ax.text(i, t + 8, str(t), ha="center", fontsize=10, fontweight="bold")
        if p > 0:
            ax.text(i, p + 4, str(p), ha="center", fontsize=9, color="#14532d")

    ax.set_xticks(x)
    ax.set_xticklabels([f"≥{t}" for t in thresholds])
    ax.set_xlabel("frequency threshold (min occurrences per SE)")
    ax.set_ylabel("number of side-effect labels")
    ax.set_title("TwoSides — labels in vocabulary vs labels clearing 0.95 AUROC")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    out = FIGS / "twosides_label_count_vs_threshold.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"Wrote {out}")


def main() -> None:
    sweep = load_sweep()
    figure_threshold_sweep(sweep)
    figure_per_label_auroc(sweep)
    figure_label_count(sweep)


if __name__ == "__main__":
    main()

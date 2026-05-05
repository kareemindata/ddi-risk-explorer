"""Generate the figures embedded in README.md.

Reads artifacts/metrics/results.json and artifacts/sample_predictions/sample_predictions.json
and writes PNGs to artifacts/figures/.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "artifacts" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

ACCENT = "#7c5cff"
ACCENT_2 = "#ff4d8d"
NEUTRAL = "#94a3b8"
GOOD = "#22c55e"
DARK = "#0b1020"
TEXT = "#1f2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "axes.titleweight": "bold",
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 160,
})


def fig_metrics_overview(results: dict) -> None:
    m = results["test_metrics"]
    baseline = results["baseline"]["majority_accuracy"]
    labels = ["Majority\nbaseline", "Top-1\naccuracy", "Macro-F1", "Top-3\naccuracy"]
    values = [baseline, m["accuracy"], m["macro_f1"], m["top3_accuracy"]]
    colors = [NEUTRAL, ACCENT, ACCENT_2, GOOD]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="white", linewidth=2)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v*100:.2f}%",
                ha="center", va="bottom", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(f"Test set performance — {m['num_samples']:,} drug pairs · 86 interaction classes", pad=14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "metrics_overview.png")
    plt.close(fig)


def fig_per_class_f1(results: dict) -> None:
    f1 = np.array(results["per_class_f1"])
    order = np.argsort(f1)[::-1]
    f1_sorted = f1[order]

    colors = []
    for v in f1_sorted:
        if v >= 0.6:
            colors.append(GOOD)
        elif v >= 0.4:
            colors.append(ACCENT)
        elif v >= 0.2:
            colors.append(ACCENT_2)
        else:
            colors.append(NEUTRAL)

    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.bar(range(len(f1_sorted)), f1_sorted, color=colors, width=1.0, edgecolor="none")
    ax.axhline(f1.mean(), color=TEXT, linestyle="--", linewidth=1, alpha=0.55,
               label=f"Mean F1 = {f1.mean():.2f}")
    ax.set_xlim(-0.5, len(f1_sorted) - 0.5)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Interaction classes (sorted by F1, best → worst)")
    ax.set_ylabel("Per-class F1")
    ax.set_title("Per-class F1 across all 86 DrugBank DDI types", pad=12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_class_f1.png")
    plt.close(fig)


def fig_sample_prediction(samples: list) -> None:
    pair = samples[0]  # Aspirin / Ibuprofen
    preds = pair["top_predictions"]
    labels_text = [p["interaction_text"] for p in preds]
    probs = [p["probability"] for p in preds]

    short_labels = []
    for t in labels_text:
        wrapped = t if len(t) <= 70 else t[:67] + "…"
        short_labels.append(wrapped)

    fig, ax = plt.subplots(figsize=(11, 4.2))
    y = np.arange(len(short_labels))
    bars = ax.barh(y, probs, color=ACCENT, edgecolor="white", linewidth=2, height=0.65)
    bars[0].set_color(ACCENT_2)

    for i, (b, p) in enumerate(zip(bars, probs)):
        ax.text(p + 0.005, b.get_y() + b.get_height() / 2, f"{p*100:.2f}%",
                va="center", fontsize=11, fontweight="bold", color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(probs) * 1.18)
    ax.set_xlabel("Predicted probability")
    ax.set_title(f"Inference example — {pair['drug_a']} + {pair['drug_b']}", pad=12)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sample_prediction.png")
    plt.close(fig)


def fig_topk_curve(results: dict) -> None:
    top1 = results["test_metrics"]["accuracy"]
    top3 = results["test_metrics"]["top3_accuracy"]
    baseline = results["baseline"]["majority_accuracy"]
    ks = [1, 3]
    vals = [top1, top3]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(ks, vals, color=ACCENT, marker="o", markersize=10, linewidth=2.5,
            markerfacecolor=ACCENT_2, markeredgecolor="white", markeredgewidth=2,
            label="v2 GINE + co-attention")
    ax.axhline(baseline, color=NEUTRAL, linestyle="--", linewidth=1.5,
               label=f"Majority baseline ({baseline*100:.1f}%)")
    for k, v in zip(ks, vals):
        ax.annotate(f"{v*100:.2f}%", (k, v), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=11, fontweight="bold", color=TEXT)
    ax.set_xticks(ks)
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("K")
    ax.set_ylabel("Accuracy@K")
    ax.set_title("Accuracy at K — measured points", pad=14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))
    ax.grid(alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "topk_accuracy.png")
    plt.close(fig)


def main() -> None:
    results = json.loads((ROOT / "artifacts" / "metrics" / "results.json").read_text())
    samples = json.loads((ROOT / "artifacts" / "sample_predictions" / "sample_predictions.json").read_text())

    fig_metrics_overview(results)
    fig_per_class_f1(results)
    fig_sample_prediction(samples)
    fig_topk_curve(results)
    print(f"Wrote 4 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

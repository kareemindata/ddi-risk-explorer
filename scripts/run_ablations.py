#!/usr/bin/env python
"""Layer 1 ablation suite — isolates the contribution of each design choice.

Variants run (warm split, seed 42, otherwise identical to v1.0):

    A. baseline               head=co_attention, readout=multi, edges=on, 4 layers
    B. concat head            head=concat        (vs co-attention)
    C. no edge features       use_edge_features=False  (GINE -> ~GIN)
    D. mean readout           readout=mean
    E. set2set readout        readout=set2set
    F. 2 layers               num_layers=2
    G. 6 layers               num_layers=6
    H. class-weighted         class_weighted=True

Each variant writes:
    artifacts/ablations/{variant}/results.json
    artifacts/ablations/{variant}/model.pt

Aggregator writes:
    artifacts/ablations/summary.json
    artifacts/ablations/ablation_table.png   (bar chart, top-1 / macro-F1)

Each variant takes ~17-25 min on an RTX 3070; the full suite is ~3 hours.

Usage:
    python scripts/run_ablations.py                            # all variants
    python scripts/run_ablations.py --variants A B C           # subset
    python scripts/run_ablations.py --aggregate-only           # rebuild summary
"""

import argparse
import json
import logging
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ddi_risk_explorer.config import ModelConfig, TrainingConfig, settings
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.training.train import train

log = logging.getLogger("ablations")
ABLATIONS_DIR = settings.metrics_dir.parent / "ablations"

VARIANTS: dict[str, dict] = {
    "A": {"label": "baseline (co-attention + mean-pool, multi-readout, edges, 4L) -- matches v1.0/SSI-DDI"},
    "B": {"label": "concat head (multi-pool readout, edges, 4L)", "model": {"head": "concat"}},
    "C": {"label": "no edge features (GINE -> ~GIN)", "model": {"use_edge_features": False}},
    "D": {"label": "mean readout (vs mean+max+sum)", "model": {"readout": "mean"}},
    "E": {"label": "set2set readout", "model": {"readout": "set2set"}},
    "F": {"label": "2 layers (vs 4)", "model": {"num_layers": 2}},
    "G": {"label": "6 layers (vs 4)", "model": {"num_layers": 6}},
    "H": {"label": "class-weighted CE", "train": {"class_weighted": True}},
    "I": {
        "label": "co-attention + multi-pool (controls for pooling vs B)",
        "model": {"head": "co_attention", "co_attention_pool": "multi"},
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()),
                   choices=list(VARIANTS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None,
                   help="Override training epochs (default: TrainingConfig default)")
    p.add_argument("--aggregate-only", action="store_true")
    return p.parse_args()


def _run_variant(variant: str, args) -> dict:
    spec = VARIANTS[variant]
    out_dir = ABLATIONS_DIR / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    train_cfg.seed = args.seed
    if args.epochs is not None:
        train_cfg.epochs = args.epochs
    for k, v in spec.get("model", {}).items():
        setattr(model_cfg, k, v)
    for k, v in spec.get("train", {}).items():
        setattr(train_cfg, k, v)

    suffix = f"_ablate_{variant}"
    log.info("=== Variant %s: %s ===", variant, spec["label"])
    log.info("  model_cfg: %s", asdict(model_cfg))
    log.info("  train_cfg: %s", asdict(train_cfg))
    results = train(
        model_cfg=model_cfg, train_cfg=train_cfg,
        quick=False, split="warm", output_suffix=suffix,
    )

    src_metrics = settings.metrics_dir / f"results{suffix}.json"
    src_ckpt = settings.model_path.parent / f"model{suffix}.pt"
    if src_metrics.exists():
        shutil.copy2(src_metrics, out_dir / "results.json")
    if src_ckpt.exists():
        shutil.copy2(src_ckpt, out_dir / "model.pt")
    return results


def _load_variant(variant: str) -> dict | None:
    path = ABLATIONS_DIR / variant / "results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _aggregate(variants: list[str]) -> dict:
    rows = []
    for v in variants:
        data = _load_variant(v)
        if data is None:
            log.warning("variant %s missing", v)
            continue
        tm = data["test_metrics"]
        rows.append({
            "variant": v,
            "label": VARIANTS[v]["label"],
            "top1": tm["accuracy"],
            "top3": tm["top3_accuracy"],
            "macro_f1": tm["macro_f1"],
            "loss": tm.get("loss"),
            "n_samples": tm.get("num_samples"),
            "model_config": data.get("model_config", {}),
            "train_config": data.get("train_config", {}),
        })
    return {"variants": rows}


def _bar_chart(summary: dict, out_path: Path) -> None:
    rows = summary["variants"]
    if not rows:
        return
    labels = [f"{r['variant']}\n{r['label']}" for r in rows]
    top1 = [r["top1"] for r in rows]
    f1 = [r["macro_f1"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(9, 1.4 * len(rows)), 5))
    x = np.arange(len(rows))
    width = 0.36
    ax.bar(x - width / 2, top1, width, color="#7c3aed", label="top-1")
    ax.bar(x + width / 2, f1, width, color="#db2777", label="macro-F1")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))
    ax.set_title("Layer 1 ablation — top-1 and macro-F1 (warm split, seed 42)")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    ax.legend(loc="lower right", frameon=False)
    for i, (a, b) in enumerate(zip(top1, f1)):
        ax.text(i - width / 2, a + 0.01, f"{a*100:.1f}", ha="center", fontsize=8)
        ax.text(i + width / 2, b + 0.01, f"{b*100:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_logging()
    args = parse_args()
    ABLATIONS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        for v in args.variants:
            _run_variant(v, args)

    summary = _aggregate(args.variants)
    out = ABLATIONS_DIR / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    log.info("Summary -> %s", out)

    fig_path = settings.figures_dir / "ablation_bar.png"
    settings.figures_dir.mkdir(parents=True, exist_ok=True)
    _bar_chart(summary, fig_path)
    log.info("Bar chart -> %s", fig_path)

    print()
    print("=" * 78)
    print("Ablation summary (warm split, seed 42)")
    print("=" * 78)
    print(f"{'var':<3}  {'top-1':>7}  {'top-3':>7}  {'F1':>7}  description")
    for r in summary["variants"]:
        print(f" {r['variant']:<2}   {r['top1']*100:>6.2f}%  "
              f"{r['top3']*100:>6.2f}%  {r['macro_f1']*100:>6.2f}%  {r['label']}")


if __name__ == "__main__":
    main()

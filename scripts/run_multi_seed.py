#!/usr/bin/env python
"""Multi-seed runner for Layer 1 (DrugBank) training.

For each seed in `--seeds`, retrains the model from scratch on the chosen
split (warm or cold), saves the per-seed checkpoint and metrics under
artifacts/multiseed/{split}/seed_{seed}/, and writes a consolidated report
with mean +/- std across seeds.

This gives the confidence intervals a B/A-tier venue expects.

Each warm run takes ~17-25 min on an RTX 3070; budget accordingly.

Usage:
    python scripts/run_multi_seed.py --split warm  --seeds 42 123 456 789 1000
    python scripts/run_multi_seed.py --split cold  --seeds 42 123 456 789 1000
    python scripts/run_multi_seed.py --aggregate-only --split warm     # just rebuild summary

Outputs:
    artifacts/multiseed/{split}/seed_{seed}/results.json
    artifacts/multiseed/{split}/summary.json
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.ddi_risk_explorer.config import ModelConfig, TrainingConfig, settings
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.training.train import train

log = logging.getLogger("multiseed")
DEFAULT_SEEDS = [42, 123, 456, 789, 1000]
MULTISEED_DIR = settings.metrics_dir.parent / "multiseed"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--split", choices=["warm", "cold"], default="warm")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override training epochs (default: TrainingConfig default)")
    p.add_argument("--head", choices=["co_attention", "concat"], default=None)
    p.add_argument("--readout", choices=["multi", "set2set", "mean"], default=None)
    p.add_argument("--no-edge-features", action="store_true")
    p.add_argument("--aggregate-only", action="store_true",
                   help="Skip training; just re-aggregate existing per-seed JSONs")
    return p.parse_args()


def _run_one_seed(seed: int, split: str, args) -> dict:
    out_dir = MULTISEED_DIR / split / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = ModelConfig()
    train_cfg = TrainingConfig()
    train_cfg.seed = seed
    if args.epochs is not None:
        train_cfg.epochs = args.epochs
    if args.head is not None:
        model_cfg.head = args.head
    if args.readout is not None:
        model_cfg.readout = args.readout
    if args.no_edge_features:
        model_cfg.use_edge_features = False

    suffix = f"_ms_{split}_{seed}"
    log.info("=== seed=%d split=%s ===", seed, split)
    results = train(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        quick=False,
        split=split,
        output_suffix=suffix,
    )

    # Mirror the per-seed result into the multiseed directory for stable paths.
    src = settings.metrics_dir / f"results{suffix}.json"
    dst = out_dir / "results.json"
    if src.exists():
        shutil.copy2(src, dst)
    return results


def _load_seed_results(split: str, seeds: list[int]) -> list[dict]:
    """Read every per-seed results.json that exists."""
    results = []
    for s in seeds:
        path = MULTISEED_DIR / split / f"seed_{s}" / "results.json"
        if not path.exists():
            log.warning("missing per-seed result: %s", path)
            continue
        results.append({"seed": s, **json.loads(path.read_text())})
    return results


def _aggregate(per_seed: list[dict]) -> dict:
    """Compute mean +/- std on the headline test metrics."""
    if not per_seed:
        return {"n_seeds": 0}
    keys = ("accuracy", "top3_accuracy", "macro_f1")
    vals = {k: np.array([r["test_metrics"][k] for r in per_seed]) for k in keys}
    summary: dict = {
        "n_seeds": len(per_seed),
        "seeds": [r["seed"] for r in per_seed],
        "per_seed": [
            {"seed": r["seed"], **r["test_metrics"]} for r in per_seed
        ],
    }
    for k in keys:
        summary[f"{k}_mean"] = float(vals[k].mean())
        summary[f"{k}_std"] = float(vals[k].std(ddof=1)) if len(per_seed) > 1 else 0.0
        summary[f"{k}_min"] = float(vals[k].min())
        summary[f"{k}_max"] = float(vals[k].max())
    return summary


def _print_summary(split: str, summary: dict) -> None:
    print()
    print("=" * 66)
    print(f"Multi-seed summary — {split} split — n={summary.get('n_seeds', 0)} seeds")
    print("=" * 66)
    if summary.get("n_seeds", 0) == 0:
        print("No results found.")
        return
    for k in ("accuracy", "top3_accuracy", "macro_f1"):
        m = summary[f"{k}_mean"] * 100
        s = summary[f"{k}_std"] * 100
        lo = summary[f"{k}_min"] * 100
        hi = summary[f"{k}_max"] * 100
        print(f"  {k:>14s}: {m:6.2f}% +/- {s:4.2f}   [{lo:6.2f}, {hi:6.2f}]")


def main() -> None:
    setup_logging()
    args = parse_args()
    MULTISEED_DIR.mkdir(parents=True, exist_ok=True)

    if not args.aggregate_only:
        for seed in args.seeds:
            _run_one_seed(seed, args.split, args)

    per_seed = _load_seed_results(args.split, args.seeds)
    summary = _aggregate(per_seed)
    out = MULTISEED_DIR / args.split / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    log.info("Summary -> %s", out)
    _print_summary(args.split, summary)


if __name__ == "__main__":
    main()

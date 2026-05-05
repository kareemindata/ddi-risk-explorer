#!/usr/bin/env python
"""Sweep TwoSides frequency thresholds and pick the densest one passing the
deployment quality gate (>=95% AUROC on >=70% of filtered side effects).

Default sweep: (200, 500, 1000, 2000). For each threshold:
  1. Filter side effects to those with >= threshold occurrences.
  2. Train the head (encoder frozen).
  3. Evaluate on the test split.
  4. Record macro-AUROC, macro-AP, and the count of labels passing AUROC >= 0.95.

Output:
  artifacts/metrics/twosides_sweep.json -- consolidated report
  artifacts/checkpoints/twosides_head_th{T}.pt -- best head per threshold
  artifacts/checkpoints/twosides_head.pt -- symlink/copy of the chosen
      threshold's head, ready to be loaded by the API/inference layer

Densest passing threshold wins (more labels = more clinically useful). If
none pass, the report flags the closest miss and writes no symlink — the
operator decides whether to deploy below the bar or refine the recipe.

Usage:
    python scripts/sweep_twosides_thresholds.py
    python scripts/sweep_twosides_thresholds.py --thresholds 1000 2000
    python scripts/sweep_twosides_thresholds.py --epochs 20  # quick sweep
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi_risk_explorer.config import settings
from src.ddi_risk_explorer.data.twosides_loader import _load_raw_twosides, load_twosides
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.training.train_twosides import (
    TwoSidesTrainConfig,
    train_twosides,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep TwoSides thresholds")
    p.add_argument("--thresholds", type=int, nargs="+", default=[200, 500, 1000, 2000])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    setup_logging()
    log = logging.getLogger("twosides.sweep")
    args = parse_args()

    # Download TwoSides once and reuse across thresholds.
    log.info("Loading raw TwoSides once for the entire sweep…")
    raw = _load_raw_twosides()

    sweep: list[dict] = []
    for threshold in sorted(args.thresholds):
        log.info("=" * 60)
        log.info("=== Threshold = %d ===", threshold)
        log.info("=" * 60)
        try:
            splits = load_twosides(threshold=threshold, seed=args.seed, raw_df=raw)
        except ValueError as e:
            log.warning("Threshold %d skipped: %s", threshold, e)
            continue

        cfg = TwoSidesTrainConfig(
            threshold=threshold,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )
        report = train_twosides(train_cfg=cfg, splits=splits)
        summary = {
            "threshold": threshold,
            "num_labels": report["num_labels"],
            "test_macro_auroc": report["test_metrics_summary"]["macro_auroc"],
            "test_macro_ap": report["test_metrics_summary"]["macro_ap"],
            "test_macro_precision_at_best_f1": report["test_metrics_summary"]["macro_precision_at_best_f1"],
            "labels_at_auroc_0.95": report["test_metrics_summary"]["labels_at_auroc_0.95"],
            "fraction_at_auroc_0.95": report["test_metrics_summary"]["fraction_labels_at_auroc_0.95"],
            "passes_quality_gate": report["test_metrics_summary"]["passes_quality_gate"],
            "head_checkpoint": report["head_checkpoint"],
        }
        sweep.append(summary)

    # Densest passing threshold (more labels ranked above stricter)
    passing = [r for r in sweep if r["passes_quality_gate"]]
    chosen: dict | None = None
    if passing:
        chosen = max(passing, key=lambda r: r["num_labels"])
        log.info(
            "WIN -- threshold=%d (%d labels, %.4f macro-AUROC, %d/%d passing 0.95)",
            chosen["threshold"], chosen["num_labels"],
            chosen["test_macro_auroc"],
            chosen["labels_at_auroc_0.95"], chosen["num_labels"],
        )
        # Promote winner so the API/inference layer has a stable path
        winner_path = Path(chosen["head_checkpoint"])
        deploy_path = settings.model_path.parent / "twosides_head.pt"
        shutil.copy2(winner_path, deploy_path)
        log.info("Promoted winner -> %s", deploy_path)
    else:
        log.warning(
            "FAIL -- no threshold passed the >=95%% AUROC on >=70%% of labels gate. "
            "Best near-miss: %s",
            max(sweep, key=lambda r: r["fraction_at_auroc_0.95"]) if sweep else None,
        )

    out = {
        "sweep": sweep,
        "winner": chosen,
        "quality_gate": {
            "min_auroc": 0.95,
            "min_label_fraction": 0.70,
        },
    }
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.metrics_dir / "twosides_sweep.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    log.info("Sweep report -> %s", out_path)


if __name__ == "__main__":
    main()

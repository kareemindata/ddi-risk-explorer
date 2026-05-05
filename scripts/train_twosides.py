#!/usr/bin/env python
"""Train the TwoSides side-effect head at one threshold.

Usage:
    python scripts/train_twosides.py --threshold 500
    python scripts/train_twosides.py --threshold 1000 --epochs 40
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi_risk_explorer.training.train_twosides import (
    TwoSidesTrainConfig,
    train_twosides,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TwoSides side-effect head")
    p.add_argument("--threshold", type=int, default=500,
                   help="Min occurrence count for a side effect to be kept (default: 500)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TwoSidesTrainConfig(
        threshold=args.threshold,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    train_twosides(train_cfg=cfg)


if __name__ == "__main__":
    main()

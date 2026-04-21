#!/usr/bin/env python
"""Train the DDI GNN model.

Usage:
    python scripts/train_model.py            # full run (50 epochs)
    python scripts/train_model.py --quick    # 2 epochs on 5k samples
    python scripts/train_model.py --epochs 10 --batch-size 64
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi_risk_explorer.config import ModelConfig, TrainingConfig
from src.ddi_risk_explorer.training.train import train


def parse_args():
    p = argparse.ArgumentParser(description="Train DDI GNN model")
    p.add_argument("--quick", action="store_true", help="Quick run: 2 epochs on 5k samples")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--embedding-dim", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    train_cfg = TrainingConfig()
    model_cfg = ModelConfig()

    if args.epochs is not None:
        train_cfg.epochs = args.epochs
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.lr is not None:
        train_cfg.lr = args.lr
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.hidden_dim is not None:
        model_cfg.hidden_dim = args.hidden_dim
    if args.embedding_dim is not None:
        model_cfg.embedding_dim = args.embedding_dim
    if args.num_layers is not None:
        model_cfg.num_layers = args.num_layers
    if args.dropout is not None:
        model_cfg.dropout = args.dropout

    results = train(model_cfg=model_cfg, train_cfg=train_cfg, quick=args.quick)

    print("\n=== Training Complete ===")
    tm = results.get("test_metrics", {})
    print(f"  Test accuracy:       {tm.get('accuracy', 'N/A'):.4f}")
    print(f"  Test top-3 accuracy: {tm.get('top3_accuracy', 'N/A'):.4f}")
    print(f"  Test macro-F1:       {tm.get('macro_f1', 'N/A'):.4f}")
    bl = results.get("baseline", {})
    print(f"  Majority baseline:   {bl.get('majority_accuracy', 'N/A'):.4f}")
    print("\nModel checkpoint saved to artifacts/checkpoints/model.pt")
    print("Metrics saved to artifacts/metrics/results.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train the DDI GNN model (v2: edge-aware GINE + co-attention).

Usage:
    python scripts/train_model.py                    # full warm-split run
    python scripts/train_model.py --quick            # 2 epochs on 5k samples
    python scripts/train_model.py --split cold       # cold-drug inductive split
    python scripts/train_model.py --class-weighted   # opt-in for macro-F1 runs
    python scripts/train_model.py --head concat      # use simple concat head instead of co-attention
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ddi_risk_explorer.config import ModelConfig, TrainingConfig
from src.ddi_risk_explorer.training.train import train


def parse_args():
    p = argparse.ArgumentParser(description="Train DDI GNN model (v2)")
    p.add_argument("--quick", action="store_true", help="2 epochs on 5k samples")
    p.add_argument("--split", choices=["warm", "cold"], default="warm")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--embedding-dim", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--head", choices=["co_attention", "concat"], default=None)
    p.add_argument("--readout", choices=["multi", "set2set", "mean"], default=None,
                   help="Graph pooling: multi=mean+max+sum (default), set2set, or mean only")
    p.add_argument("--co-attention-pool", choices=["mean", "multi"], default=None,
                   help="Co-attention internal pooling: mean (SSI-DDI canonical) or multi (apples-to-apples vs concat)")
    p.add_argument("--no-edge-features", action="store_true",
                   help="Ablation: zero bond features so encoder is GIN-without-edges")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--class-weighted", action="store_true",
                   help="Inverse-frequency CE weighting (use for macro-F1 runs only)")
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--output-suffix", type=str, default=None,
                   help="Optional suffix for checkpoint+metrics filenames "
                        "(default: empty for warm split, '_cold' for cold split)")
    return p.parse_args()


def main():
    args = parse_args()
    train_cfg = TrainingConfig()
    model_cfg = ModelConfig()

    if args.epochs is not None: train_cfg.epochs = args.epochs
    if args.batch_size is not None: train_cfg.batch_size = args.batch_size
    if args.lr is not None: train_cfg.lr = args.lr
    if args.seed is not None: train_cfg.seed = args.seed
    if args.label_smoothing is not None: train_cfg.label_smoothing = args.label_smoothing
    if args.class_weighted: train_cfg.class_weighted = True
    if args.hidden_dim is not None: model_cfg.hidden_dim = args.hidden_dim
    if args.embedding_dim is not None: model_cfg.embedding_dim = args.embedding_dim
    if args.num_layers is not None: model_cfg.num_layers = args.num_layers
    if args.dropout is not None: model_cfg.dropout = args.dropout
    if args.head is not None: model_cfg.head = args.head
    if args.readout is not None: model_cfg.readout = args.readout
    if args.co_attention_pool is not None: model_cfg.co_attention_pool = args.co_attention_pool
    if args.no_edge_features: model_cfg.use_edge_features = False

    results = train(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        quick=args.quick,
        split=args.split,
        output_suffix=args.output_suffix,
    )

    print("\n=== Training Complete ===")
    print(f"  Split:                {results['split']}")
    tm = results.get("test_metrics", {})
    print(f"  Test top-1:           {tm.get('accuracy', 0):.4f}")
    print(f"  Test top-3:           {tm.get('top3_accuracy', 0):.4f}")
    print(f"  Test macro-F1:        {tm.get('macro_f1', 0):.4f}")
    bl = results.get("baseline", {})
    print(f"  Majority baseline:    {bl.get('majority_accuracy', 0):.4f}")
    print("\nCheckpoint: artifacts/checkpoints/model.pt")
    print("Metrics:    artifacts/metrics/results.json")


if __name__ == "__main__":
    main()

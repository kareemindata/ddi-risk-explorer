#!/usr/bin/env python
"""Evaluate the trained model on the DrugBank DDI test split.

Usage:
    python scripts/evaluate_model.py
    python scripts/evaluate_model.py --split valid
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import logging
import torch
from torch.utils.data import DataLoader

from src.ddi_risk_explorer.config import settings, ModelConfig, TrainingConfig
from src.ddi_risk_explorer.data.loaders import load_drugbank_ddi
from src.ddi_risk_explorer.data.dataset import DDIPairDataset, collate_ddi
from src.ddi_risk_explorer.inference.predictor import DDIPredictor, ModelNotLoadedError
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.training.metrics import compute_metrics, majority_class_baseline

setup_logging()
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate DDI model")
    p.add_argument("--split", choices=["train", "valid", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()

    try:
        predictor = DDIPredictor.from_checkpoint()
    except ModelNotLoadedError as e:
        log.error(str(e))
        sys.exit(1)

    splits = load_drugbank_ddi()
    df = splits[args.split]
    log.info("Evaluating on %s split (%d pairs)…", args.split, len(df))

    dataset = DDIPairDataset(df)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_ddi)

    device = predictor.device
    model = predictor.model
    model.eval()

    all_labels, all_preds, all_probs = [], [], []
    import torch
    with torch.no_grad():
        for g1, g2, labels in loader:
            if g1 is None:
                continue
            g1, g2, labels = g1.to(device), g2.to(device), labels.to(device)
            logits = model(g1, g2)
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    baseline = majority_class_baseline(all_labels)

    print(f"\n=== Evaluation: {args.split} split ===")
    print(f"  Samples:          {metrics['num_samples']}")
    print(f"  Accuracy:         {metrics['accuracy']:.4f}")
    print(f"  Top-3 Accuracy:   {metrics['top3_accuracy']:.4f}")
    print(f"  Macro F1:         {metrics['macro_f1']:.4f}")
    print(f"  Majority baseline:{baseline['majority_accuracy']:.4f}  (class {baseline['majority_class'] + 1})")

    out_path = settings.metrics_dir / f"eval_{args.split}.json"
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"split": args.split, "metrics": {k: v for k, v in metrics.items() if k != "per_class_f1"}, "baseline": baseline}, f, indent=2)
    log.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()

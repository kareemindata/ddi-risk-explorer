#!/usr/bin/env python
"""Evaluate a saved TwoSides head against a fresh test split.

Usage:
    python scripts/evaluate_twosides.py --head artifacts/checkpoints/twosides_head_th500.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.ddi_risk_explorer.config import settings
from src.ddi_risk_explorer.data.twosides_dataset import TwoSidesDataset, collate_twosides
from src.ddi_risk_explorer.data.twosides_loader import load_twosides
from src.ddi_risk_explorer.logging_config import setup_logging
from src.ddi_risk_explorer.models.se_head import TwoSidesModel
from src.ddi_risk_explorer.training.twosides_metrics import compute_twosides_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a TwoSides head")
    p.add_argument("--head", type=Path, required=True,
                   help="Path to a twosides_head_*.pt checkpoint")
    p.add_argument("--drugbank-checkpoint", type=Path, default=None,
                   help="DrugBank model.pt providing the encoder (default: settings)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    setup_logging()
    log = logging.getLogger("twosides.evaluate")
    args = parse_args()

    head_ckpt = torch.load(args.head, map_location="cpu", weights_only=False)
    threshold = int(head_ckpt["threshold"])
    saved_vocab = list(head_ckpt["label_vocab"])
    drugbank_path = Path(args.drugbank_checkpoint or head_ckpt.get("drugbank_checkpoint") or settings.model_path)

    log.info("Loading TwoSides at threshold=%d (matching the head's training config)", threshold)
    splits = load_twosides(threshold=threshold, seed=args.seed)
    if list(splits.label_vocab) != saved_vocab:
        raise RuntimeError(
            "Label vocabulary mismatch between the saved head and a fresh load. "
            "This usually means the underlying TwoSides snapshot has changed."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoSidesModel.from_drugbank_checkpoint(
        checkpoint_path=drugbank_path,
        num_labels=len(splits.label_vocab),
        device=device,
        freeze_encoder=True,
    )
    model.head.load_state_dict(head_ckpt["head_state_dict"])
    model.eval()

    test_ds = TwoSidesDataset(splits.test)
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_twosides)

    all_y_true: list[np.ndarray] = []
    all_y_score: list[np.ndarray] = []
    with torch.no_grad():
        for batch_a, batch_b, labels in loader:
            if batch_a is None:
                continue
            batch_a = batch_a.to(device)
            batch_b = batch_b.to(device)
            logits = model(batch_a, batch_b)
            probs = torch.sigmoid(logits)
            all_y_true.append(labels.numpy())
            all_y_score.append(probs.cpu().numpy())

    y_true = np.concatenate(all_y_true, axis=0)
    y_score = np.concatenate(all_y_score, axis=0)
    metrics = compute_twosides_metrics(y_true, y_score, splits.label_vocab)

    summary = {k: v for k, v in metrics.items() if k != "per_label"}
    print("\n=== TwoSides head evaluation ===")
    print(f"  Threshold:                {threshold}")
    print(f"  Labels:                   {summary['n_labels']}")
    print(f"  Test pairs:               {summary['n_samples']}")
    print(f"  Macro-AUROC:              {summary['macro_auroc']:.4f}")
    print(f"  Macro-AP:                 {summary['macro_ap']:.4f}")
    print(f"  Macro-precision @ best F1:{summary['macro_precision_at_best_f1']:.4f}")
    print(f"  Labels >= 0.95 AUROC:     {summary['labels_at_auroc_0.95']} / {summary['n_evaluable_labels']}"
          f"  ({100 * summary['fraction_labels_at_auroc_0.95']:.1f}%)")
    print(f"  Quality gate (>=70% labels at 0.95 AUROC): "
          f"{'PASS' if summary['passes_quality_gate'] else 'FAIL'}")

    out_path = settings.metrics_dir / f"twosides_eval_th{threshold}.json"
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "per_label": metrics["per_label"]}, f, indent=2)
    log.info("Saved -> %s", out_path)


if __name__ == "__main__":
    main()

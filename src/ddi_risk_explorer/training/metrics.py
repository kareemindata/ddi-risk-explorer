"""Evaluation metric computation for DDI classification."""

import logging
from typing import Any

import numpy as np
import torch

log = logging.getLogger(__name__)


def compute_metrics(
    all_labels: list[int],
    all_preds: list[int],
    all_probs: list[list[float]],
    num_classes: int = 86,
) -> dict[str, Any]:
    """Compute classification metrics from collected predictions.

    Args:
        all_labels: Ground-truth class indices (0-indexed).
        all_preds:  Top-1 predicted class indices (0-indexed).
        all_probs:  Softmax probability vectors (N × num_classes).
        num_classes: Number of output classes.

    Returns:
        Dict with accuracy, top3_accuracy, macro_f1, and per_class_f1.
    """
    from sklearn.metrics import f1_score

    labels = np.array(all_labels)
    preds = np.array(all_preds)
    probs = np.array(all_probs)

    top1_acc = float(np.mean(labels == preds))

    # Top-3 accuracy
    top3_preds = np.argsort(probs, axis=1)[:, -3:]
    top3_hits = [labels[i] in top3_preds[i] for i in range(len(labels))]
    top3_acc = float(np.mean(top3_hits))

    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))

    per_class_f1 = f1_score(
        labels, preds, average=None, labels=list(range(num_classes)), zero_division=0
    ).tolist()

    return {
        "accuracy": top1_acc,
        "top3_accuracy": top3_acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "num_samples": len(labels),
    }


def majority_class_baseline(labels: list[int], num_classes: int = 86) -> dict[str, Any]:
    """Compute accuracy if we always predict the most-common class."""
    counts = np.bincount(labels, minlength=num_classes)
    majority = int(np.argmax(counts))
    majority_preds = [majority] * len(labels)
    acc = float(np.mean(np.array(labels) == majority))
    return {"majority_class": majority, "majority_accuracy": acc}

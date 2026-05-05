"""Evaluation metrics for the TwoSides multi-label task.

Per-label "accuracy" is meaningless on multi-label data with class imbalance
(predicting all-zero already hits ~99% on rare labels). We report:

* per-label AUROC and average precision (AP)
* macro-AUROC and macro-AP (means across labels)
* the deployment-quality gate: count of labels with AUROC >= 0.95 AND
  fraction of labels passing that bar (target: >=0.70)
* macro-precision at the optimal-F1 threshold per label
"""

import logging
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

QUALITY_AUROC = 0.95
QUALITY_LABEL_FRACTION = 0.70


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """sklearn's roc_auc_score raises if a label has only one class in y_true.
    For those degenerate columns we return NaN and exclude them from means."""
    from sklearn.metrics import roc_auc_score

    if y_true.min() == y_true.max():
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def _best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float, float]:
    """Sweep thresholds, return (best_f1, precision_at_best, recall_at_best).
    Returns NaNs for degenerate columns."""
    from sklearn.metrics import precision_recall_curve

    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan"), float("nan"), float("nan")
    p, r, _ = precision_recall_curve(y_true, y_score)
    # avoid 0/0
    denom = p + r
    f1 = np.where(denom > 0, 2 * p * r / np.maximum(denom, 1e-12), 0.0)
    best = int(np.nanargmax(f1))
    return float(f1[best]), float(p[best]), float(r[best])


def compute_twosides_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    label_vocab: list[str],
) -> dict[str, Any]:
    """Args:
        y_true: (N, L) binary multi-hot ground truth.
        y_score: (N, L) sigmoid probabilities.
        label_vocab: ordered list of side-effect IDs of length L.
    """
    assert y_true.shape == y_score.shape, "shape mismatch"
    n_samples, n_labels = y_true.shape

    per_label = []
    for j in range(n_labels):
        auroc = _safe_auroc(y_true[:, j], y_score[:, j])
        ap = _safe_ap(y_true[:, j], y_score[:, j])
        best_f1, prec_at_best, rec_at_best = _best_f1_threshold(y_true[:, j], y_score[:, j])
        per_label.append({
            "side_effect_id": label_vocab[j],
            "auroc": auroc,
            "ap": ap,
            "best_f1": best_f1,
            "precision_at_best_f1": prec_at_best,
            "recall_at_best_f1": rec_at_best,
            "n_positive": int(y_true[:, j].sum()),
        })

    aurocs = np.array([p["auroc"] for p in per_label])
    aps = np.array([p["ap"] for p in per_label])
    precs = np.array([p["precision_at_best_f1"] for p in per_label])

    valid_aurocs = aurocs[~np.isnan(aurocs)]
    n_evaluable = len(valid_aurocs)
    n_passing = int((valid_aurocs >= QUALITY_AUROC).sum())
    fraction_passing = float(n_passing / n_evaluable) if n_evaluable > 0 else 0.0
    passes_quality_gate = (
        n_evaluable > 0 and fraction_passing >= QUALITY_LABEL_FRACTION
    )

    return {
        "n_samples": int(n_samples),
        "n_labels": int(n_labels),
        "n_evaluable_labels": int(n_evaluable),
        "macro_auroc": float(np.nanmean(aurocs)) if n_evaluable > 0 else float("nan"),
        "macro_ap": float(np.nanmean(aps)) if n_evaluable > 0 else float("nan"),
        "macro_precision_at_best_f1": float(np.nanmean(precs)) if n_evaluable > 0 else float("nan"),
        "labels_at_auroc_0.95": n_passing,
        "fraction_labels_at_auroc_0.95": fraction_passing,
        "quality_gate_target_fraction": QUALITY_LABEL_FRACTION,
        "quality_gate_target_auroc": QUALITY_AUROC,
        "passes_quality_gate": bool(passes_quality_gate),
        "per_label": per_label,
    }

"""Tests for TwoSides multi-label metrics + the deployment quality gate."""

import numpy as np

from src.ddi_risk_explorer.training.twosides_metrics import compute_twosides_metrics


def test_metrics_perfect_predictions_pass_quality_gate():
    np.random.seed(0)
    n, n_labels = 200, 10
    y_true = (np.random.rand(n, n_labels) > 0.5).astype(np.float32)
    # Perfect scores -> all labels well above 0.95 AUROC
    y_score = y_true.astype(np.float32)
    vocab = [f"se_{i}" for i in range(n_labels)]

    m = compute_twosides_metrics(y_true, y_score, vocab)
    assert m["macro_auroc"] >= 0.99
    assert m["fraction_labels_at_auroc_0.95"] >= 0.95
    assert m["passes_quality_gate"] is True


def test_metrics_random_predictions_fail_quality_gate():
    np.random.seed(0)
    n, n_labels = 200, 10
    y_true = (np.random.rand(n, n_labels) > 0.5).astype(np.float32)
    y_score = np.random.rand(n, n_labels).astype(np.float32)
    vocab = [f"se_{i}" for i in range(n_labels)]

    m = compute_twosides_metrics(y_true, y_score, vocab)
    # Random -> AUROC ~0.5
    assert 0.3 < m["macro_auroc"] < 0.7
    assert m["passes_quality_gate"] is False


def test_metrics_handles_degenerate_columns():
    """Columns with all-zero ground truth must not crash AUROC computation."""
    n, n_labels = 50, 3
    y_true = np.zeros((n, n_labels), dtype=np.float32)
    y_true[:, 0] = (np.random.rand(n) > 0.5).astype(np.float32)  # only column 0 has positives
    y_score = np.random.rand(n, n_labels).astype(np.float32)
    vocab = [f"se_{i}" for i in range(n_labels)]

    m = compute_twosides_metrics(y_true, y_score, vocab)
    assert m["n_labels"] == 3
    assert m["n_evaluable_labels"] == 1  # only one non-degenerate column
    assert not np.isnan(m["macro_auroc"])  # mean over the one evaluable column


def test_per_label_carries_side_effect_id():
    n, n_labels = 50, 2
    y_true = (np.random.rand(n, n_labels) > 0.5).astype(np.float32)
    y_score = y_true.astype(np.float32)
    vocab = ["se_alpha", "se_beta"]
    m = compute_twosides_metrics(y_true, y_score, vocab)
    assert [p["side_effect_id"] for p in m["per_label"]] == vocab

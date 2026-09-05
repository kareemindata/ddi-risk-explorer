"""Regression tests for the research evaluation + long-tail loss corrections.

Each test pins one defect that was silently changing a reported number:

  1. the serious-label set in the safety metric was defined by a 0.6 quantile
     of the weight vector (including unmapped zero-weight labels), not by the
     project's own serious/severe/fatal definition
  2. macro scores were reported without their coverage denominator
  3. the bootstrap resampled rows without fixing the scorable label set, so
     every replicate averaged a different set of labels
  4. Distribution-Balanced loss omitted the 1/lambda factor on the
     negative-tolerant term, over-weighting negatives by lambda
  5. Asymmetric loss let gradient flow through the focusing weight
  6. labels claimed by no frequency band were emitted as -inf and scored as
     chance instead of being reported as unmodelled
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.ddi_risk_explorer.research.losses import (
    AsymmetricLoss,
    DistributionBalancedLoss,
)
from src.ddi_risk_explorer.research.metrics import (
    bootstrap_ci,
    macro_micro,
    per_band_metrics,
    severity_weighted_metrics,
)
from src.ddi_risk_explorer.research.models import (
    UNCOVERED_LOGIT,
    BandSpec,
    FrequencyStratifiedHeads,
    assign_bands,
)


# --------------------------------------------------------------------------
# 1. severity: the serious set follows the project definition (weight >= 4.0)
# --------------------------------------------------------------------------

def test_serious_set_uses_project_severity_threshold():
    n, L = 40, 6
    rng = np.random.default_rng(0)
    y_true = (rng.random((n, L)) > 0.5).astype(np.float32)
    y_score = rng.random((n, L))
    # mild, moderate, serious, severe, fatal, unmapped
    w = np.array([1.0, 2.0, 4.0, 5.0, 6.0, 0.0])

    m = severity_weighted_metrics(y_true, y_score, w, k=3)
    # serious/severe/fatal only -> exactly 3 labels, never the unmapped one
    assert m["n_serious_labels"] == 3
    assert m["serious_threshold"] == 4.0


def test_missed_serious_rate_zero_when_serious_ranked_top():
    n, L = 20, 5
    y_true = np.zeros((n, L), dtype=np.float32)
    y_true[:, 4] = 1.0                       # the fatal label is the positive
    y_score = np.zeros((n, L))
    y_score[:, 4] = 0.99                     # and the model ranks it first
    w = np.array([1.0, 2.0, 4.0, 5.0, 6.0])

    m = severity_weighted_metrics(y_true, y_score, w, k=1)
    assert m["missed_serious_rate"] == pytest.approx(0.0)
    assert m["n_serious_positives"] == n


def test_k_larger_than_label_space_does_not_crash():
    """k>L used to index past the label axis when building the top-k mask."""
    y_true = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_score = np.array([[0.9, 0.1], [0.2, 0.8]])
    w = np.array([4.0, 6.0])
    m = severity_weighted_metrics(y_true, y_score, w, k=50)
    assert not np.isnan(m["missed_serious_rate"])


# --------------------------------------------------------------------------
# 2. coverage travels with every macro score
# --------------------------------------------------------------------------

def test_macro_micro_reports_coverage():
    n, L = 30, 4
    rng = np.random.default_rng(1)
    y_true = np.zeros((n, L), dtype=np.float32)
    y_true[:, 0] = (rng.random(n) > 0.5)     # scorable
    y_true[:, 1] = (rng.random(n) > 0.5)     # scorable
    # columns 2 and 3 have no positives at all -> AP undefined
    y_score = rng.random((n, L))

    m = macro_micro(y_true, y_score)
    assert m["n_labels_total"] == 4
    assert m["n_labels_scored"] == 2
    assert m["coverage"] == pytest.approx(0.5)


def test_per_band_reports_coverage():
    n, L = 30, 4
    rng = np.random.default_rng(2)
    y_true = np.zeros((n, L), dtype=np.float32)
    y_true[:, 0] = (rng.random(n) > 0.5)
    y_true[:, 2] = (rng.random(n) > 0.5)
    y_score = rng.random((n, L))
    bands = ["common", "common", "rare", "rare"]

    out = per_band_metrics(y_true, y_score, bands)
    assert out["common"]["coverage"] == pytest.approx(0.5)
    assert out["rare"]["coverage"] == pytest.approx(0.5)
    assert out["rare"]["n_labels"] == 2


def test_all_nan_band_returns_nan_not_crash():
    n, L = 10, 2
    y_true = np.zeros((n, L), dtype=np.float32)      # no positives anywhere
    y_score = np.random.default_rng(3).random((n, L))
    m = macro_micro(y_true, y_score)
    assert np.isnan(m["macro_ap"])
    assert m["coverage"] == pytest.approx(0.0)


# --------------------------------------------------------------------------
# 3. bootstrap fixes the label set before resampling
# --------------------------------------------------------------------------

def test_bootstrap_restricts_to_scorable_labels():
    n, L = 60, 5
    rng = np.random.default_rng(4)
    y_true = np.zeros((n, L), dtype=np.float32)
    y_true[:, 0] = (rng.random(n) > 0.4)
    y_true[:, 1] = (rng.random(n) > 0.4)
    y_true[:, 2] = (rng.random(n) > 0.4)
    # columns 3, 4 never fire
    y_score = rng.random((n, L))

    out = bootstrap_ci(
        y_true, y_score,
        lambda yt, ys: macro_micro(yt, ys)["macro_ap"],
        n_boot=40,
    )
    assert out["restricted_to_scorable"] is True
    assert out["n_labels"] == 3            # the 2 dead columns are dropped first
    assert out["lo"] <= out["point"] <= out["hi"]
    assert "labels_scored_mean" in out     # residual drift is reported, not hidden


def test_bootstrap_can_be_left_unrestricted():
    n, L = 40, 3
    rng = np.random.default_rng(5)
    y_true = np.zeros((n, L), dtype=np.float32)
    y_true[:, 0] = (rng.random(n) > 0.5)
    y_score = rng.random((n, L))
    out = bootstrap_ci(
        y_true, y_score,
        lambda yt, ys: macro_micro(yt, ys)["macro_ap"],
        n_boot=20, restrict_to_scorable=False,
    )
    assert out["n_labels"] == 3


# --------------------------------------------------------------------------
# 4. Distribution-Balanced loss: the 1/lambda on the negative-tolerant term
# --------------------------------------------------------------------------

def test_db_loss_applies_inverse_lambda_to_negatives():
    L, n_samples, lam = 6, 1000, 5.0
    pos_freq = torch.tensor([500.0, 200.0, 60.0, 20.0, 5.0, 2.0])
    logits = torch.randn(8, L)
    targets = torch.zeros(8, L)          # all negatives isolates the NT term

    faithful = DistributionBalancedLoss(pos_freq, n_samples, lambda_=lam)
    legacy = DistributionBalancedLoss(pos_freq, n_samples, lambda_=lam,
                                      faithful_ntr=False)
    lf = faithful(logits, targets)
    ll = legacy(logits, targets)
    # on an all-negative batch the only difference is the 1/lambda factor
    assert torch.allclose(lf * lam, ll, rtol=1e-5)
    assert lf < ll


def test_db_loss_leaves_positive_term_untouched():
    L, n_samples = 4, 500
    pos_freq = torch.tensor([200.0, 100.0, 20.0, 4.0])
    logits = torch.randn(6, L)
    targets = torch.ones(6, L)           # all positives: no NT term at all

    faithful = DistributionBalancedLoss(pos_freq, n_samples)
    legacy = DistributionBalancedLoss(pos_freq, n_samples, faithful_ntr=False)
    assert torch.allclose(faithful(logits, targets), legacy(logits, targets))


# --------------------------------------------------------------------------
# 5. Asymmetric loss: detaching the focusing weight changes gradient, not value
# --------------------------------------------------------------------------

def test_asl_detach_preserves_value_but_changes_gradient():
    torch.manual_seed(0)
    base = torch.randn(16, 10)
    targets = (torch.rand(16, 10) > 0.7).float()

    a = base.clone().requires_grad_(True)
    b = base.clone().requires_grad_(True)
    detached = AsymmetricLoss(disable_focal_grad=True)(a, targets)
    flowing = AsymmetricLoss(disable_focal_grad=False)(b, targets)

    assert torch.allclose(detached, flowing, atol=1e-6)   # same loss value
    detached.backward()
    flowing.backward()
    assert not torch.allclose(a.grad, b.grad)             # different gradient
    assert torch.isfinite(a.grad).all()


# --------------------------------------------------------------------------
# 6. labels no band owns are reported, not scored as chance
# --------------------------------------------------------------------------

def test_assign_bands_leaves_zero_frequency_labels_unassigned():
    vocab = ["a", "b", "c", "d"]
    train_freq = {"a": 500, "b": 80, "c": 20, "d": 0}   # d never fires on train
    bands = assign_bands(
        train_freq, vocab,
        {"common": (200, 10**12), "mid": (50, 200), "rare": (10, 50),
         "extreme": (1, 10)},
        {"common": "bce", "mid": "db", "rare": "asl", "extreme": "asl"},
    )
    claimed = {i for b in bands for i in b.label_indices}
    assert claimed == {0, 1, 2}          # column 3 ("d") is claimed by nobody


class _StubEncoder(nn.Module):
    """Minimal stand-in for the GINE encoder: node embed + mean pool."""

    def __init__(self, dim=8):
        super().__init__()
        self.lin = nn.Linear(4, dim)

    def forward(self, x, edge_index, edge_attr):
        return self.lin(x)

    def pool(self, node, batch):
        return node.mean(dim=0, keepdim=True).repeat(int(batch.max()) + 1, 1)


class _StubBatch:
    def __init__(self, n_nodes=5, n_graphs=2):
        self.x = torch.randn(n_nodes, 4)
        self.edge_index = torch.zeros(2, 1, dtype=torch.long)
        self.edge_attr = torch.zeros(1, 2)
        self.batch = torch.zeros(n_nodes, dtype=torch.long)
        self.batch[-1] = n_graphs - 1


def test_uncovered_columns_are_flagged_and_finite():
    total_labels = 5
    bands = [
        BandSpec(name="common", label_indices=[0, 1], loss_name="bce"),
        BandSpec(name="rare", label_indices=[2], loss_name="asl"),
        # columns 3 and 4 belong to no band
    ]
    model = FrequencyStratifiedHeads(
        _StubEncoder(dim=8), bands, total_labels=total_labels,
        embedding_dim=8, hidden_dim=16,
    )
    assert model.covered_mask.tolist() == [True, True, True, False, False]

    out = model(_StubBatch(), _StubBatch())
    assert out.shape[1] == total_labels
    assert torch.isfinite(out).all(), "uncovered columns must not be -inf"
    assert (out[:, 3] == UNCOVERED_LOGIT).all()
    assert (out[:, 4] == UNCOVERED_LOGIT).all()
    # and they rank below anything a real head produced
    assert out[:, 3].max() < out[:, :3].min()

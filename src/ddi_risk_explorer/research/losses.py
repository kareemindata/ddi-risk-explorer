"""Multi-label long-tail loss functions (RQ5).

All losses operate on raw logits of shape (B, L) and multi-hot targets (B, L).
They are the experimental arms for "keep the tail instead of deleting it":

    bce              standard BCEWithLogits (the do-nothing baseline)
    weighted_bce     per-label pos_weight = neg/pos (inverse-frequency)
    focal            Focal loss (Lin et al. 2017) — down-weights easy negatives
    asl              Asymmetric Loss (Ben-Baruch et al. 2021) — the multi-label
                     long-tail standard; decouples pos/neg focusing + neg shift
    db               Distribution-Balanced Loss (Wu et al. ECCV 2020) — built
                     specifically for multi-label long-tail: rebalances by the
                     expected sampling frequency and adds a negative-tolerant
                     regularizer

References:
    Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    Ben-Baruch et al., "Asymmetric Loss for Multi-Label Classification", ICCV 2021
    Wu et al., "Distribution-Balanced Loss for Multi-Label Classification in
        Long-Tailed Datasets", ECCV 2020
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """Plain BCEWithLogits — the baseline that ignores imbalance entirely."""

    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets.float())


class WeightedBCELoss(nn.Module):
    """BCE with per-label pos_weight = (#neg / #pos), clamped.

    pos_freq is a (L,) tensor of positive counts per label across the train set.
    Inverse-frequency weighting is the simplest tail-aware baseline.
    """

    def __init__(self, pos_freq: torch.Tensor, n_samples: int, max_weight: float = 50.0):
        super().__init__()
        pos = pos_freq.clamp(min=1.0)
        neg = (n_samples - pos).clamp(min=1.0)
        self.register_buffer("pos_weight", (neg / pos).clamp(max=max_weight))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits, targets.float(), pos_weight=self.pos_weight
        )


class FocalLoss(nn.Module):
    """Multi-label focal loss. gamma>0 focuses learning on hard examples."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce * ((1 - p_t) ** self.gamma)
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss
        return loss.mean()


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss (ASL) for multi-label classification.

    Decouples the focusing on positives vs negatives (gamma_pos < gamma_neg) and
    applies a probability shift `clip` to hard negatives so very-confident
    negatives stop contributing — the key trick for long-tailed multi-label.
    Defaults are the paper's recommended values.
    """

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 1.0,
                 clip: float = 0.05, eps: float = 1e-8,
                 disable_focal_grad: bool = True):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        # Ben-Baruch et al.'s reference implementation detaches the focusing
        # weight (their `disable_torch_grad_focal_loss`, on by default). Letting
        # gradient flow through (1-pt)**gamma adds a second-order term that the
        # method was never tuned for and is a known source of instability on
        # heavily imbalanced label sets, which is precisely this setting.
        self.disable_focal_grad = disable_focal_grad

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # Asymmetric focusing
        if self.disable_focal_grad:
            with torch.no_grad():
                pt = xs_pos * targets + xs_neg * (1 - targets)
                gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
                focus = (1 - pt) ** gamma
        else:
            pt = xs_pos * targets + xs_neg * (1 - targets)
            gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
            focus = (1 - pt) ** gamma
        loss = loss * focus
        return -loss.mean()


class DistributionBalancedLoss(nn.Module):
    """Distribution-Balanced Loss (Wu et al. ECCV 2020) for multi-label long-tail.

    Two ingredients on top of weighted BCE:
      1. Re-balanced weighting: corrects the gap between the expected sampling
         probability of a label under instance-sampling vs class-sampling.
      2. Negative-tolerant regularization (NTR): a per-class logit bias `nu`
         plus a sharpening factor `lambda_` on negatives, so the dominant
         negatives of rare classes do not swamp the gradient.

    Args:
        pos_freq: (L,) positive counts per label on the train set.
        n_samples: total number of training pairs.
    """

    def __init__(self, pos_freq: torch.Tensor, n_samples: int,
                 alpha: float = 0.1, beta: float = 10.0, mu: float = 0.3,
                 lambda_: float = 5.0, max_weight: float = 50.0, eps: float = 1e-6,
                 faithful_ntr: bool = True):
        super().__init__()
        self.faithful_ntr = faithful_ntr
        pos = pos_freq.clamp(min=1.0)
        # class-level prior P_C and instance-level prior P_I
        p_c = pos / pos.sum()
        p_i = pos / float(n_samples)
        # rebalance weight r = P_C / P_I, smoothed by alpha/beta (paper eq.)
        r = p_c / (p_i + eps)
        rebalance = alpha + torch.sigmoid(beta * (r - mu))
        self.register_buffer("rebalance", rebalance.clamp(max=max_weight))
        # NTR per-class bias nu = -log(1/P_I - 1)  (init negative logit bias)
        self.register_buffer("nu", -torch.log((1.0 / p_i.clamp(min=eps)) - 1.0))
        self.lambda_ = lambda_

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        # Negative-tolerant: shift negative logits down by nu, sharpen by lambda
        nu = self.nu.to(logits.device)
        logits_adj = torch.where(
            targets.bool(),
            logits,
            self.lambda_ * (logits - nu),
        )
        bce = F.binary_cross_entropy_with_logits(logits_adj, targets, reduction="none")
        if self.faithful_ntr:
            # Wu et al. define the negative-tolerant term as
            #     L_neg = (1 / lambda) * log(1 + exp(lambda * (z - nu)))
            # Passing lambda*(z - nu) straight into BCE gives log(1 + exp(...))
            # WITHOUT the 1/lambda factor, so at the default lambda=5 every
            # negative contributed 5x its intended weight. That is backwards for
            # a loss whose entire purpose is to stop the dominant negatives of
            # rare classes from swamping the gradient. Set faithful_ntr=False to
            # reproduce runs made before this correction.
            bce = torch.where(targets.bool(), bce, bce / self.lambda_)
        w = self.rebalance.to(logits.device).unsqueeze(0)  # (1, L)
        return (bce * w).mean()


def build_loss(name: str, pos_freq: torch.Tensor | None = None,
               n_samples: int | None = None, **kw) -> nn.Module:
    """Factory mapping a config string to a loss module (the RQ5 arms)."""
    name = name.lower()
    if name == "bce":
        return BCELoss()
    if name == "weighted_bce":
        assert pos_freq is not None and n_samples is not None
        return WeightedBCELoss(pos_freq, n_samples, **kw)
    if name == "focal":
        return FocalLoss(**kw)
    if name == "asl":
        return AsymmetricLoss(**kw)
    if name == "db":
        assert pos_freq is not None and n_samples is not None
        return DistributionBalancedLoss(pos_freq, n_samples, **kw)
    raise ValueError(f"unknown loss '{name}'")

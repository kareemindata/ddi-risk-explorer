"""Pharmacovigilance disproportionality statistics (RQ6).

The audit's core argument: raw frequency conflates (a) statistical reliability
with (b) clinical importance. The correct tool for (a) is a disproportionality
signal, not a frequency cut. This module computes the three standard signals
from a 2x2 contingency table per (drug-pair, side-effect):

         SE present     SE absent
pair        a              b
not-pair    c              d

  PRR  = [a/(a+b)] / [c/(c+d)]                         (Evans 2001)
  ROR  = (a*d) / (b*c)                                 (van Puijenbroek 2002)
  IC   = log2( a*N / ((a+b)*(a+c)) )                   (Bate 1998, Noren 2006)
  IC025 = lower 95% credible bound of IC

A side effect is a "signal" for a pair if it passes the configured cutoffs
(see config.DisproportionalityCutoffs). The point of RQ6 is to show that some
rare-by-raw-count side effects are strong signals (high PRR / IC025) and would
be wrongly deleted by a frequency threshold — i.e. frequency filtering is
scientifically weaker than disproportionality filtering.

This operates on aggregate counts, so it is dataset-agnostic: feed it the
contingency counts you can derive from whatever clean TwoSides release Phase 0
admits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Signal:
    a: int
    b: int
    c: int
    d: int
    prr: float
    prr_chi2: float
    ror: float
    ror_lo: float
    ror_hi: float
    ic: float
    ic025: float
    is_signal: bool


def _safe_div(x, y):
    return x / y if y != 0 else np.inf


def prr(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Proportional Reporting Ratio + its chi-square (Yates-corrected)."""
    num = _safe_div(a, a + b)
    den = _safe_div(c, c + d)
    val = _safe_div(num, den)
    # Yates chi-square on the 2x2
    n = a + b + c + d
    if min(a + b, c + d, a + c, b + d) == 0:
        return float(val), 0.0
    expected_a = (a + b) * (a + c) / n
    chi2 = (abs(a - expected_a) - 0.5) ** 2 / expected_a if expected_a > 0 else 0.0
    return float(val), float(chi2)


def ror(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Reporting Odds Ratio + 95% CI (log-normal approx)."""
    if b == 0 or c == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5  # Haldane correction
    val = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    lo = float(np.exp(np.log(val) - 1.96 * se))
    hi = float(np.exp(np.log(val) + 1.96 * se))
    return float(val), lo, hi


def information_component(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """Bayesian Information Component (IC) + IC025 lower bound.

    Uses the Bayesian Confidence Propagation Neural Network (BCPNN) shrinkage
    form (Noren 2006). Returns (IC, IC025).
    """
    n = a + b + c + d
    if n == 0:
        return float("nan"), float("nan")
    n_pair = a + b
    n_se = a + c
    # expected under independence
    expected = (n_pair * n_se) / n if n > 0 else 0.0
    # gamma shrinkage priors (standard BCPNN settings)
    gamma = 1.0
    alpha = 1.0
    p1 = (n_pair + alpha) / (n + 2 * alpha)
    p2 = (n_se + alpha) / (n + 2 * alpha)
    p12 = (a + gamma) / (n + 2 * gamma)
    ic = float(np.log2(p12 / (p1 * p2)))
    # variance approx for IC025 (Noren 2006, eq.)
    var = (
        (1.0 / np.log(2) ** 2)
        * (
            (n - a + gamma / 2) / ((a + gamma / 2) * (1 + n + gamma))
            + (n - n_pair + alpha / 2) / ((n_pair + alpha / 2) * (1 + n + 2 * alpha))
            + (n - n_se + alpha / 2) / ((n_se + alpha / 2) * (1 + n + 2 * alpha))
        )
    )
    ic025 = float(ic - 1.96 * np.sqrt(max(var, 0.0)))
    return ic, ic025


def compute_signal(a: int, b: int, c: int, d: int, cutoffs) -> Signal:
    """Full signal record for one contingency table + signal decision."""
    prr_v, prr_chi2 = prr(a, b, c, d)
    ror_v, ror_lo, ror_hi = ror(a, b, c, d)
    ic_v, ic025_v = information_component(a, b, c, d)

    is_signal = bool(
        (a >= cutoffs.prr_min_a)
        and (prr_v >= cutoffs.prr_min)
        and (ror_lo >= cutoffs.ror_lower_ci_min)
        and (ic025_v >= cutoffs.ic025_min)
    )
    return Signal(a, b, c, d, prr_v, prr_chi2, ror_v, ror_lo, ror_hi,
                  ic_v, ic025_v, is_signal)


def contingency_from_cooccurrence(
    co_count: np.ndarray,   # (L,) a = #pairs with SE_j among the "exposed" set
    se_total: np.ndarray,   # (L,) a+c = total #pairs flagging SE_j in whole DB
    n_exposed: int,         # a+b = #pairs in the exposed/query set
    n_total: int,           # N = total #pairs
):
    """Vectorized 2x2 builder for a query "exposed" set vs the full database.

    For each SE_j:
        a = co_count[j]               (exposed & SE)
        b = n_exposed - a             (exposed & not-SE)
        c = se_total[j] - a           (not-exposed & SE)
        d = n_total - a - b - c
    Returns four (L,) int arrays.
    """
    a = co_count.astype(np.int64)
    b = (n_exposed - a).astype(np.int64)
    c = (se_total - a).astype(np.int64)
    d = (n_total - a - b - c).astype(np.int64)
    return a, b, c, d


def signal_table(a, b, c, d, cutoffs) -> list[Signal]:
    """Per-label Signal list. Use to compare frequency- vs signal-based filtering:
    a label can be rare (small a+c) yet a strong signal (high PRR/IC025)."""
    return [compute_signal(int(a[j]), int(b[j]), int(c[j]), int(d[j]), cutoffs)
            for j in range(len(a))]

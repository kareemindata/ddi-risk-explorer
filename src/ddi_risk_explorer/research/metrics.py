"""Evaluation metrics for long-tail multi-label DDI side-effect prediction.

The headline lesson of the audit was: macro-AUROC hides tail failure. This
module is built so the tail CANNOT hide:

  * per-label AP (average precision) — the honest metric for rare positives
  * macro / micro AUROC and AUPRC
  * per-frequency-band metrics (common / mid / rare / extreme)
  * severity-weighted AUPRC and a missed-serious-label rate (RQ7)
  * precision@k / recall@k
  * calibration (ECE) for multi-label
  * bootstrap confidence intervals for any scalar metric

Everything takes y_true (N, L) multi-hot and y_score (N, L) probabilities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:  # pragma: no cover
    average_precision_score = roc_auc_score = None

log = logging.getLogger("research.metrics")


# --------------------------------------------------------------------------
# Per-label primitives (robust to degenerate labels with 0 or all positives)
# --------------------------------------------------------------------------

def _safe_auroc(y_true_col: np.ndarray, y_score_col: np.ndarray) -> float:
    if y_true_col.sum() == 0 or y_true_col.sum() == len(y_true_col):
        return np.nan
    return float(roc_auc_score(y_true_col, y_score_col))


def _safe_ap(y_true_col: np.ndarray, y_score_col: np.ndarray) -> float:
    if y_true_col.sum() == 0:
        return np.nan
    return float(average_precision_score(y_true_col, y_score_col))


def per_label_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-label AUROC and AP arrays (length L, NaN where undefined)."""
    L = y_true.shape[1]
    auroc = np.full(L, np.nan)
    ap = np.full(L, np.nan)
    for j in range(L):
        auroc[j] = _safe_auroc(y_true[:, j], y_score[:, j])
        ap[j] = _safe_ap(y_true[:, j], y_score[:, j])
    return {"auroc": auroc, "ap": ap}


# --------------------------------------------------------------------------
# Aggregations
# --------------------------------------------------------------------------

def macro_micro(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    pl = per_label_metrics(y_true, y_score)
    n_total = int(y_true.shape[1])
    n_auroc = int((~np.isnan(pl["auroc"])).sum())
    n_ap = int((~np.isnan(pl["ap"])).sum())
    out = {
        "macro_auroc": float(np.nanmean(pl["auroc"])) if n_auroc else np.nan,
        "macro_ap": float(np.nanmean(pl["ap"])) if n_ap else np.nan,
        "n_labels_scored": n_ap,
        # Coverage is part of the result, not a footnote: a macro score over
        # 29% of the rare band is a different claim from one over 90%, and the
        # two are not comparable. Always report the denominator with the mean.
        "n_labels_total": n_total,
        "n_labels_scored_auroc": n_auroc,
        "coverage": float(n_ap / n_total) if n_total else np.nan,
        "coverage_auroc": float(n_auroc / n_total) if n_total else np.nan,
    }
    # micro: flatten
    yt, ys = y_true.ravel(), y_score.ravel()
    if yt.sum() not in (0, len(yt)):
        out["micro_auroc"] = float(roc_auc_score(yt, ys))
        out["micro_ap"] = float(average_precision_score(yt, ys))
    else:
        out["micro_auroc"] = np.nan
        out["micro_ap"] = np.nan
    return out


def per_band_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    label_bands: list[str],
) -> dict[str, dict[str, float]]:
    """Macro AUROC/AP within each frequency band. label_bands[j] is the band
    name for column j (from config.band_of on the TRAIN frequencies)."""
    pl = per_label_metrics(y_true, y_score)
    bands = sorted(set(label_bands))
    out: dict[str, dict[str, float]] = {}
    arr_bands = np.array(label_bands)
    for b in bands:
        mask = arr_bands == b
        n_labels = int(mask.sum())
        auroc_b, ap_b = pl["auroc"][mask], pl["ap"][mask]
        n_ap = int((~np.isnan(ap_b)).sum())
        n_auroc = int((~np.isnan(auroc_b)).sum())
        out[b] = {
            "n_labels": n_labels,
            "macro_auroc": float(np.nanmean(auroc_b)) if n_auroc else np.nan,
            "macro_ap": float(np.nanmean(ap_b)) if n_ap else np.nan,
            "n_scored": n_ap,
            "n_scored_auroc": n_auroc,
            # The per-band coverage is the number that decides whether a band's
            # macro score means anything. The rare bands are exactly where it
            # is lowest, so it travels with the score.
            "coverage": float(n_ap / n_labels) if n_labels else np.nan,
            "coverage_auroc": float(n_auroc / n_labels) if n_labels else np.nan,
        }
    return out


def severity_weighted_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    severity_weight: np.ndarray,   # (L,) weight per label
    k: int = 10,
    serious_threshold: float = 4.0,
) -> dict[str, float]:
    """Severity-weighted macro-AP + the clinically critical 'missed serious' rate.

    severity_weight[j] is large for serious labels. The weighted macro-AP
    upweights getting the serious labels right. missed_serious_rate is the
    fraction of serious-label positives that fall outside the model's top-k for
    their row — a direct safety metric (RQ7).

    `serious_threshold` is the weight at or above which a label counts as
    serious. The default 4.0 is config.SEVERITY_WEIGHTS["serious"], so this
    matches the definition used everywhere else in the project
    (severity_heuristic in {serious, severe, fatal}). Previously this function
    derived the serious set from a 0.6 quantile of the weight vector, which
    (a) shifted with the label mix and (b) counted the zero-weight unmapped
    labels in the quantile, so it did not agree with the training-side
    definition. Numbers computed before that fix are not comparable.
    """
    pl = per_label_metrics(y_true, y_score)
    ap = pl["ap"]
    valid = ~np.isnan(ap)
    w = severity_weight[valid]
    out = {
        "severity_weighted_macro_ap": float(
            np.average(ap[valid], weights=w) if valid.any() and w.sum() > 0 else np.nan
        ),
    }

    # Missed-serious-label rate: for each positive (i, j) where j is "serious"
    # (weight above median), is j in the top-k scores of row i?
    serious = severity_weight >= serious_threshold
    out["n_serious_labels"] = int(serious.sum())
    out["serious_threshold"] = float(serious_threshold)
    k = min(k, y_true.shape[1])
    topk_idx = np.argsort(-y_score, axis=1)[:, :k]  # (N, k)
    in_topk = np.zeros_like(y_true, dtype=bool)
    rows = np.repeat(np.arange(y_true.shape[0]), k)
    in_topk[rows, topk_idx.ravel()] = True

    serious_pos = y_true.astype(bool) & serious[None, :]
    n_serious_pos = int(serious_pos.sum())
    if n_serious_pos > 0:
        caught = int((serious_pos & in_topk).sum())
        out["missed_serious_rate"] = float(1.0 - caught / n_serious_pos)
        out["n_serious_positives"] = n_serious_pos
    else:
        out["missed_serious_rate"] = np.nan
        out["n_serious_positives"] = 0
    return out


def precision_recall_at_k(y_true: np.ndarray, y_score: np.ndarray,
                          k: int = 10) -> dict[str, float]:
    """Row-wise precision@k and recall@k, averaged over rows with >=1 positive."""
    N, L = y_true.shape
    k = min(k, L)
    topk = np.argsort(-y_score, axis=1)[:, :k]
    precs, recs = [], []
    for i in range(N):
        pos = set(np.where(y_true[i] > 0)[0].tolist())
        if not pos:
            continue
        hit = len(pos & set(topk[i].tolist()))
        precs.append(hit / k)
        recs.append(hit / len(pos))
    return {
        "precision_at_k": float(np.mean(precs)) if precs else np.nan,
        "recall_at_k": float(np.mean(recs)) if recs else np.nan,
        "k": k,
    }


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray,
                               n_bins: int = 15) -> float:
    """Multi-label ECE over the flattened (prediction, label) grid."""
    yt, ys = y_true.ravel(), y_score.ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(ys)
    for b in range(n_bins):
        m = (ys >= bins[b]) & (ys < bins[b + 1] if b < n_bins - 1 else ys <= bins[b + 1])
        if m.sum() == 0:
            continue
        conf = ys[m].mean()
        acc = yt[m].mean()
        ece += (m.sum() / n) * abs(acc - conf)
    return float(ece)


def n_labels_above_ap(y_true: np.ndarray, y_score: np.ndarray,
                      ap_floor: float = 0.3) -> dict[str, float]:
    """How many labels reach a MEANINGFUL AP — the metric the audit exposed
    (legacy: only 2/1134 reached AUROC 0.95). Reported as count + fraction."""
    ap = per_label_metrics(y_true, y_score)["ap"]
    valid = ~np.isnan(ap)
    above = int((ap[valid] >= ap_floor).sum())
    return {
        "ap_floor": ap_floor,
        "n_above": above,
        "fraction_above": float(above / valid.sum()) if valid.any() else np.nan,
    }


# --------------------------------------------------------------------------
# Bootstrap confidence intervals
# --------------------------------------------------------------------------

def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    restrict_to_scorable: bool = True,
) -> dict[str, float]:
    """Row-resampled bootstrap CI for a scalar metric_fn(y_true, y_score)->float.

    Caution this function now handles explicitly: for a MACRO metric over a
    long-tailed label space, row resampling silently changes WHICH labels are
    scorable. A rare label with 3 positives is dropped from any replicate that
    happens not to draw them, so a naive bootstrap averages a different label
    set in every replicate and the interval is not an interval for the reported
    point estimate — it is systematically narrow, because the labels that drop
    out are the unstable ones.

    `restrict_to_scorable` (default) first fixes the label set to the columns
    that are scorable on the FULL sample, so every replicate is drawn from the
    same population of labels. The residual drift that remains (a fixed label
    can still lose all its positives in a replicate) is reported rather than
    hidden, via `labels_scored_mean` / `labels_scored_min` — if those sit well
    below `n_labels`, the interval should be read as optimistic and the rare
    band needs more evaluable labels, not a tighter bootstrap.
    """
    rng = np.random.default_rng(seed)

    if restrict_to_scorable and y_true.ndim == 2:
        keep = y_true.sum(axis=0) > 0
        if keep.any():
            y_true, y_score = y_true[:, keep], y_score[:, keep]

    N = y_true.shape[0]
    n_labels = int(y_true.shape[1]) if y_true.ndim == 2 else 1
    point = float(metric_fn(y_true, y_score))
    samples: list[float] = []
    scored: list[int] = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yt, ys = y_true[idx], y_score[idx]
        try:
            samples.append(float(metric_fn(yt, ys)))
        except Exception:  # noqa: BLE001
            continue
        if yt.ndim == 2:
            scored.append(int((yt.sum(axis=0) > 0).sum()))
    if not samples:
        return {"point": point, "lo": np.nan, "hi": np.nan, "n_boot": 0,
                "n_labels": n_labels}
    lo = float(np.nanpercentile(samples, 100 * alpha / 2))
    hi = float(np.nanpercentile(samples, 100 * (1 - alpha / 2)))
    out = {
        "point": point, "lo": lo, "hi": hi, "n_boot": len(samples),
        "n_labels": n_labels, "restricted_to_scorable": bool(restrict_to_scorable),
    }
    if scored:
        out["labels_scored_mean"] = float(np.mean(scored))
        out["labels_scored_min"] = int(np.min(scored))
    return out


@dataclass
class EvalReport:
    """The full evidence bundle for one model arm."""
    overall: dict = field(default_factory=dict)
    per_band: dict = field(default_factory=dict)
    severity: dict = field(default_factory=dict)
    prec_rec_at_k: dict = field(default_factory=dict)
    calibration_ece: float = float("nan")
    meaningful_ap: dict = field(default_factory=dict)
    bootstrap: dict = field(default_factory=dict)


def full_evaluation(
    y_true: np.ndarray,
    y_score: np.ndarray,
    label_bands: list[str],
    severity_weight: np.ndarray,
    k: int = 10,
    n_boot: int = 500,
) -> EvalReport:
    """Run every metric and return a single EvalReport (one model arm)."""
    rep = EvalReport()
    rep.overall = macro_micro(y_true, y_score)
    rep.per_band = per_band_metrics(y_true, y_score, label_bands)
    rep.severity = severity_weighted_metrics(y_true, y_score, severity_weight, k=k)
    rep.prec_rec_at_k = precision_recall_at_k(y_true, y_score, k=k)
    rep.calibration_ece = expected_calibration_error(y_true, y_score)
    rep.meaningful_ap = n_labels_above_ap(y_true, y_score)
    rep.bootstrap = bootstrap_ci(
        y_true, y_score,
        lambda yt, ys: macro_micro(yt, ys)["macro_ap"],
        n_boot=n_boot,
    )
    return rep

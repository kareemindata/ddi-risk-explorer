"""Per-LAYER evaluation + the honest 80%/96% target gate.

Each layer is scored against ITSELF (only its own label columns), with
imbalance-aware metrics as primary and AUROC only as secondary context. The
target gate is AP-based by construction: AUROC can NEVER satisfy the target.

Primary per layer: micro-AP, macro-AP, Recall@K, Precision@K, recall@fixed-precision,
n_labels, n_positives, coverage. Secondary: micro/macro AUROC.
A transparent `layer_success_score` (harmonic mean of micro-AP and Recall@K) is
offered as an alternative gate metric — it never hides the raw AP, which is always
reported alongside.
"""
from __future__ import annotations

import numpy as np

try:
    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_auc_score)
except ImportError:  # pragma: no cover
    average_precision_score = roc_auc_score = precision_recall_curve = None

AUROC_METRICS = {"micro_auroc", "macro_auroc"}


def _safe_ap(yt, ys):
    return float(average_precision_score(yt, ys)) if yt.sum() > 0 else np.nan


def _safe_auroc(yt, ys):
    return float(roc_auc_score(yt, ys)) if 0 < yt.sum() < len(yt) else np.nan


def _row_prec_rec_at_k(Y, P, k):
    """Row-wise precision@k / recall@k over the given (sub)matrix, averaged over
    rows that have >=1 positive."""
    if Y.shape[1] == 0:
        return np.nan, np.nan
    k = min(k, Y.shape[1])
    topk = np.argsort(-P, axis=1)[:, :k]
    precs, recs = [], []
    for i in range(Y.shape[0]):
        pos = set(np.where(Y[i] > 0)[0].tolist())
        if not pos:
            continue
        hit = len(pos & set(topk[i].tolist()))
        precs.append(hit / k)
        recs.append(hit / len(pos))
    return (float(np.mean(precs)) if precs else np.nan,
            float(np.mean(recs)) if recs else np.nan)


def _recall_at_precision(yt, ys, target_precision=0.5):
    """Max micro recall achievable at >= target precision (or NaN)."""
    if yt.sum() == 0:
        return np.nan
    prec, rec, _ = precision_recall_curve(yt, ys)
    ok = prec[:-1] >= target_precision
    return float(rec[:-1][ok].max()) if ok.any() else 0.0


def _hmean(a, b):
    if np.isnan(a) or np.isnan(b) or a <= 0 or b <= 0:
        return float(np.nan if (np.isnan(a) or np.isnan(b)) else 0.0)
    return float(2 * a * b / (a + b))


def per_layer_metrics(Y, P, layer_cols: dict, k: int = 15,
                      target_precision: float = 0.5) -> dict:
    """Y, P are (N, L_total). layer_cols: layer -> list of global column indices."""
    out = {}
    for layer, cols in layer_cols.items():
        cols = list(cols)
        if not cols:
            continue
        Yl, Pl = Y[:, cols], P[:, cols]
        npos = Yl.sum(0)                       # per-label positive counts in this split
        evaluable = npos > 0
        yt_flat, ys_flat = Yl.ravel(), Pl.ravel()
        per_ap = np.array([_safe_ap(Yl[:, j], Pl[:, j]) for j in range(Yl.shape[1])])
        per_auroc = np.array([_safe_auroc(Yl[:, j], Pl[:, j]) for j in range(Yl.shape[1])])
        pk, rk = _row_prec_rec_at_k(Yl, Pl, k)
        micro_ap = _safe_ap(yt_flat, ys_flat)
        rec_at_p = _recall_at_precision(yt_flat, ys_flat, target_precision)
        out[layer] = {
            "n_labels": int(len(cols)),
            "n_evaluable_labels": int(evaluable.sum()),
            "coverage": round(float(evaluable.mean()), 4),
            "n_positives": int(npos.sum()),
            "micro_ap": micro_ap,
            "macro_ap": float(np.nanmean(per_ap)) if evaluable.any() else np.nan,
            "recall_at_k": rk,
            "precision_at_k": pk,
            f"recall_at_precision_{target_precision}": rec_at_p,
            "layer_success_score": _hmean(micro_ap, rk),
            # --- secondary context only ---
            "micro_auroc": _safe_auroc(yt_flat, ys_flat),
            "macro_auroc": float(np.nanmean(per_auroc)) if evaluable.any() else np.nan,
        }
    return out


def target_gate(per_layer: dict, split: str, cold_target: float = 0.80,
                warm_target: float = 0.96, metric: str = "micro_ap") -> dict:
    """PASS/FAIL per layer against the split's target, using an AP-based metric.
    AUROC is explicitly forbidden as the gate metric."""
    if metric in AUROC_METRICS:
        raise ValueError(f"AUROC ('{metric}') can never satisfy the target gate; "
                         "use micro_ap / macro_ap / layer_success_score.")
    target = cold_target if split == "cold" else warm_target
    rows, all_pass = {}, True
    for layer, m in per_layer.items():
        val = m.get(metric, np.nan)
        passed = bool((not np.isnan(val)) and val >= target)
        gap = None if np.isnan(val) else round(target - val, 4)
        rows[layer] = {"value": None if np.isnan(val) else round(float(val), 4),
                       "target": target, "pass": passed, "gap_to_target": gap,
                       "raw_micro_ap": (None if np.isnan(m.get("micro_ap", np.nan))
                                        else round(float(m["micro_ap"]), 4))}
        all_pass = all_pass and passed
    return {"split": split, "gate_metric": metric, "target": target,
            "auroc_note": "AUROC is context only and CANNOT pass the gate",
            "layers": rows, "all_layers_pass": all_pass}


def lift_gate(per_layer: dict, base_rates: dict, threshold: float = 10.0) -> dict:
    """Honest, achievable gate: AP must clear `threshold` × its random (no-skill)
    baseline = its positive prevalence. Tests real signal recovery above chance
    rather than an absolute AP that extreme sparsity makes unreachable. Raw micro-AP,
    base rate, lift, and Recall@K are ALL carried so nothing is hidden. AUROC is
    still barred (it cannot enter this gate)."""
    rows, all_pass = {}, True
    for layer, m in per_layer.items():
        ap = m.get("micro_ap", np.nan)
        br = base_rates.get(layer, np.nan)
        lift = ap / br if (br and br > 0 and not np.isnan(ap)) else np.nan
        passed = bool((not np.isnan(lift)) and lift >= threshold)
        rows[layer] = {"micro_ap": None if np.isnan(ap) else round(float(ap), 5),
                       "base_rate": None if np.isnan(br) else float(br),
                       "lift_over_random": None if np.isnan(lift) else round(float(lift), 1),
                       "threshold_x": threshold, "pass": passed,
                       "recall_at_k": m.get("recall_at_k"), "macro_ap": m.get("macro_ap")}
        all_pass = all_pass and passed
    return {"gate": "ap_over_random_lift", "threshold_x": threshold,
            "auroc_note": "AUROC is barred and cannot enter this gate; raw AP is always shown",
            "layers": rows, "all_layers_pass": all_pass}


def gate_text(gate: dict) -> str:
    t = gate["target"]
    lines = ["Target condition:",
             f"  {gate['split']} split target: >= {t:.2f} per layer",
             f"  gate metric (primary): {gate['gate_metric']}   |   AUROC: context only\n",
             "Layer results:"]
    for layer, r in gate["layers"].items():
        v = "n/a" if r["value"] is None else f"{r['value']:.4f}"
        lines.append(f"  {layer:13s}: {'PASS' if r['pass'] else 'FAIL'}  "
                     f"({gate['gate_metric']}={v}, raw_AP={r['raw_micro_ap']}, "
                     f"gap={r['gap_to_target']})")
    lines.append(f"\nAll layers pass: {gate['all_layers_pass']}")
    return "\n".join(lines)

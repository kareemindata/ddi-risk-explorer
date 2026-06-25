#!/usr/bin/env python
"""Fair head-to-head vs the field (Decagon / tensor-factorisation SOTA).

The field evaluates on: frequent side effects only, BALANCED 1:1 negative
sampling (base rate 0.5), and transductive (seen drugs). We reproduce exactly
that protocol on OUR model so the AUROC/AUPRC are on the same footing — instead
of our default full-natural-imbalance evaluation over all 12,725 labels.

Trains the full-data multi-modal ASL model on the WARM (transductive) split, then
scores it three ways:
  A. our default     : all 12,725 labels, full natural imbalance
  B. Decagon-style   : frequent labels (train_freq >= 500), balanced 1:1 negatives
  C. Decagon-matched : the top-964 most frequent labels (their exact count), balanced
Reports macro + micro AUROC/AP (mean +/- std over negative-sampling seeds), next to
the published Decagon (0.872 / 0.832) and tensor-SOTA (~0.97 / ~0.97).

Run: python scripts/run_benchmark_protocol.py
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
import run_layered_experiment as R  # noqa: E402
from src.ddi_risk_explorer.research import losses as L  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "reports"
FREQ_THR = 500


def balanced_eval(P, Y, cols, rng, min_pos=10):
    """Decagon-style: per label, all positives + an equal #sampled negatives.
    Returns macro (mean over labels) and micro (pooled) AUROC/AP on the balanced set."""
    per_auroc, per_ap = [], []
    pool_y, pool_s = [], []
    for c in cols:
        yc = Y[:, c]; pos = np.where(yc == 1)[0]; neg_all = np.where(yc == 0)[0]
        n = min(len(pos), len(neg_all))          # equal #pos and #neg (1:1 balanced)
        if n < min_pos:
            continue
        pos_s = rng.choice(pos, size=n, replace=False) if len(pos) > n else pos
        neg = rng.choice(neg_all, size=n, replace=False)
        idx = np.concatenate([pos_s, neg])
        yb = np.concatenate([np.ones(n), np.zeros(n)])
        sb = P[idx, c]
        per_auroc.append(roc_auc_score(yb, sb))
        per_ap.append(average_precision_score(yb, sb))
        pool_y.append(yb); pool_s.append(sb)
    pool_y = np.concatenate(pool_y); pool_s = np.concatenate(pool_s)
    return {"n_labels": len(per_auroc),
            "macro_auroc": float(np.mean(per_auroc)), "macro_ap": float(np.mean(per_ap)),
            "micro_auroc": float(roc_auc_score(pool_y, pool_s)),
            "micro_ap": float(average_precision_score(pool_y, pool_s))}


def main() -> int:
    device = torch.device(ResearchConfig().resolve_device())
    torch.manual_seed(42); np.random.seed(42)
    data = R.load_everything(device)
    Y, feats, d1, d2 = data["Y"], data["feats"], data["d1"], data["d2"]
    tr, va, te = R.make_splits(data["cold"], "warm")
    bi = data["band_index"].sort_values("col"); tf = bi["train_freq"].astype(int).to_numpy()

    # train full-data multi-modal ASL on warm-train
    model = MultiModalDrugModel(len(data["id_vocab"]), data["n_tokens"], 7, Y.shape[1]).to(device)
    crit = L.AsymmetricLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    BATCH = 4096
    def epoch(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx; tot = 0.0
        for i in range(0, len(order), BATCH):
            j = order[i:i+BATCH]; jt = torch.tensor(j, device=device)
            logit = model(feats, d1[jt], d2[jt])
            yb = torch.tensor(Y[j].toarray(), dtype=torch.float32, device=device)
            loss = crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot
    print("training warm full-data ASL model...", flush=True)
    t0 = time.time(); best, bad, best_state = 1e9, 0, None
    for ep in range(40):
        epoch(tr, True)
        with torch.no_grad():
            vl = epoch(va, False)
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    print(f"trained in {time.time()-t0:.0f}s", flush=True)

    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(te), BATCH):
            j = te[i:i+BATCH]; jt = torch.tensor(j, device=device)
            probs.append(torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy().astype(np.float32))
    P = np.concatenate(probs); Yte = Y[te].toarray().astype(np.float32)
    print(f"predicted on {P.shape[0]} warm-test pairs x {P.shape[1]} labels", flush=True)

    # A. our default protocol (full imbalance, all labels) — sanity
    yt, ys = Yte.ravel(), P.ravel()
    A = {"protocol": "ours (all 12,725 labels, full natural imbalance)",
         "micro_auroc": float(roc_auc_score(yt, ys)), "micro_ap": float(average_precision_score(yt, ys)),
         "base_rate": float(yt.mean())}
    print("A done", flush=True)

    freq_cols = np.where(tf >= FREQ_THR)[0]
    top964 = np.argsort(-tf)[:964]
    def multi_seed(cols):
        runs = [balanced_eval(P, Yte, cols, np.random.default_rng(s)) for s in (1, 2, 3, 4, 5)]
        agg = {"n_labels": runs[0]["n_labels"]}
        for k in ("macro_auroc", "macro_ap", "micro_auroc", "micro_ap"):
            v = [r[k] for r in runs]; agg[k] = float(np.mean(v)); agg[k + "_std"] = float(np.std(v))
        return agg
    B = {"protocol": f"Decagon-style (train_freq>={FREQ_THR}, balanced 1:1)", **multi_seed(freq_cols)}
    print("B done", flush=True)
    C = {"protocol": "Decagon-matched (top-964 labels, balanced 1:1)", **multi_seed(top964)}
    print("C done", flush=True)

    result = {"A_ours_full": A, "B_decagon_style": B, "C_decagon_matched": C,
              "published": {"Decagon_2018": {"auroc": 0.872, "auprc": 0.832, "labels": 964, "balanced": True},
                            "tensor_SOTA": {"auroc": "0.97-0.99", "auprc": 0.97, "labels": 963, "balanced": True}}}
    (OUT / "benchmark_protocol_result.json").write_text(json.dumps(result, indent=2))

    md = ["# Fair head-to-head vs the field (same protocol)\n",
          "Our full-data multi-modal ASL model trained on the WARM (transductive) split, then scored "
          "under the field's exact evaluation protocol (frequent labels + balanced 1:1 negatives), so "
          "the AUROC/AUPRC are directly comparable.\n",
          "| protocol | #labels | macro-AUROC | macro-AUPRC | micro-AUROC | micro-AUPRC |",
          "|---|---:|---:|---:|---:|---:|",
          f"| Decagon 2018 (published) | 964 | 0.872 | 0.832 | — | — |",
          f"| tensor-SOTA (published) | 963 | ~0.98 | ~0.97 | — | — |",
          f"| **Ours — Decagon-style (≥{FREQ_THR})** | {B['n_labels']} | "
          f"**{B['macro_auroc']:.3f}±{B['macro_auroc_std']:.3f}** | **{B['macro_ap']:.3f}±{B['macro_ap_std']:.3f}** | "
          f"{B['micro_auroc']:.3f} | {B['micro_ap']:.3f} |",
          f"| **Ours — Decagon-matched (top-964)** | {C['n_labels']} | "
          f"**{C['macro_auroc']:.3f}±{C['macro_auroc_std']:.3f}** | **{C['macro_ap']:.3f}±{C['macro_ap_std']:.3f}** | "
          f"{C['micro_auroc']:.3f} | {C['micro_ap']:.3f} |",
          f"\n*(For reference, our DEFAULT protocol — all 12,725 labels, full natural imbalance "
          f"(base rate {A['base_rate']:.4f}) — gives micro-AUROC {A['micro_auroc']:.3f} / micro-AP "
          f"{A['micro_ap']:.3f}; that AP is NOT comparable to the balanced numbers above.)*\n",
          "**Reading:** under the field's own balanced/frequent-label protocol, these macro-AUROC / "
          "macro-AUPRC numbers ARE directly comparable to Decagon (0.872 / 0.832) and the tensor SOTA "
          "(~0.97 / ~0.97). Compare honestly, layer the caveats (we still also do the full tail + the "
          "inductive cold split they do not)."]
    (OUT / "benchmark_protocol_result.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + "=" * 78)
    for d in (A, B, C):
        print(d["protocol"])
        for k, v in d.items():
            if k != "protocol":
                print(f"   {k}: {v}")
    print("=" * 78 + "\nwrote benchmark_protocol_result.{json,md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

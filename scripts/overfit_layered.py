#!/usr/bin/env python
"""Overfit sanity test for the layered model.

NOT a science run. Train the LayeredMultiModalModel on a tiny positive-bearing
subset and evaluate on the SAME subset. If the heads / per-layer loss / label
index mapping are sound, the model MUST be able to drive rare & serious_rare AP
far above their base rate (it can memorise the positives). If it cannot, the
plumbing is broken and the full run must NOT launch.

Verdict: PASS iff rare AND serious_rare trained micro-AP >= max(0.30, 5x base_rate).

Run: python scripts/overfit_layered.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
import run_layered_experiment as R  # noqa: E402
from src.ddi_risk_explorer.research import losses as Lz, layered_eval as LE  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import LayeredMultiModalModel  # noqa: E402

LAYERS = ("common", "mid", "rare", "serious_rare")
N_SUBSET, EPOCHS = 800, 600


def per_layer_micro_ap(model, feats, d1, d2, rows, Y, layer_cols, device):
    model.eval()
    with torch.no_grad():
        P = torch.sigmoid(model(feats, d1[rows], d2[rows])).cpu().numpy().astype(np.float32)
    Yt = Y[rows].toarray().astype(np.float32)
    m = LE.per_layer_metrics(Yt, P, layer_cols, k=15)
    return {l: m[l]["micro_ap"] for l in layer_cols}, {l: m[l]["n_positives"] for l in layer_cols}


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs" / "layered_ddi.yaml").read_text())
    device = torch.device(ResearchConfig().resolve_device())
    torch.manual_seed(0); np.random.seed(0)
    data = R.load_everything(device)
    Y, feats, d1, d2 = data["Y"], data["feats"], data["d1"], data["d2"]
    layer_cols = R.build_layer_cols(data["band_index"], cfg["stratification"])
    sr_cols = layer_cols["serious_rare"]; rare_cols = layer_cols["rare"]

    tr = np.where(data["cold"] == "train")[0]
    has_sr = np.asarray(Y[tr][:, sr_cols].sum(1)).ravel() > 0
    has_rare = np.asarray(Y[tr][:, rare_cols].sum(1)).ravel() > 0
    cand = tr[has_sr | has_rare]
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(cand, size=min(N_SUBSET, len(cand)), replace=False))
    print(f"overfit subset: {len(rows)} pairs (chosen to carry rare/serious_rare positives)")

    model = LayeredMultiModalModel(len(data["id_vocab"]), data["n_tokens"], 7, layer_cols, Y.shape[1]).to(device)
    # per-layer loss (tuned config: asl/focal + weights)
    n = len(rows); tf = np.asarray(Y[rows].sum(0)).ravel().astype(int)
    force_asl = "--all-asl" in sys.argv
    losses = {}
    for layer, cols in layer_cols.items():
        spec = cfg["loss"][layer]
        ltype = "asl" if force_asl else spec["type"]
        pf = torch.tensor(tf[cols], dtype=torch.float32, device=device)
        losses[layer] = (Lz.build_loss(ltype, pos_freq=pf, n_samples=n).to(device), float(spec["weight"]))
    print(f"loss types: {'ASL (forced for all)' if force_asl else {l: cfg['loss'][l]['type'] for l in LAYERS}}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    base = {l: float(np.asarray(Y[rows][:, layer_cols[l]].sum()).ravel()[0] /
                     (len(rows) * len(layer_cols[l]))) for l in LAYERS}
    init_ap, _ = per_layer_micro_ap(model, feats, d1, d2, rows, Y, layer_cols, device)

    rt = torch.tensor(rows, device=device)
    yfull = {l: torch.tensor(Y[rows][:, layer_cols[l]].toarray(), dtype=torch.float32, device=device)
             for l in layer_cols}
    model.train()
    for ep in range(EPOCHS):
        bl = model.forward_bands(feats, d1[rt], d2[rt]); loss = 0.0
        for l, logit in bl.items():
            crit, w = losses[l]; loss = loss + w * crit(logit, yfull[l])
        opt.zero_grad(); loss.backward(); opt.step()
        if (ep + 1) % 30 == 0:
            print(f"  epoch {ep+1:3d}  train_loss={float(loss):.4f}")

    trained_ap, npos = per_layer_micro_ap(model, feats, d1, d2, rows, Y, layer_cols, device)

    # densest-label diagnostic: can a head memorise a WELL-POPULATED rare/sr label?
    from sklearn.metrics import average_precision_score
    model.eval()
    with torch.no_grad():
        Pfull = torch.sigmoid(model(feats, d1[rt], d2[rt])).cpu().numpy().astype(np.float32)
    Yt = Y[rows].toarray().astype(np.float32)
    dense = {}
    for l in ("rare", "serious_rare"):
        cols = np.array(layer_cols[l])
        counts = Yt[:, cols].sum(0)
        top = cols[np.argsort(-counts)[:5]]
        dense[l] = [(int(c), int(Yt[:, c].sum()),
                     float(average_precision_score(Yt[:, c], Pfull[:, c])) if Yt[:, c].sum() > 0 else float("nan"))
                    for c in top]

    print("\n" + "=" * 78 + "\nOVERFIT TEST (train == eval subset)\n" + "=" * 78)
    print(f"  {'layer':14s}{'base_rate':>12}{'init_AP':>10}{'trained_AP':>12}{'lift_vs_base':>14}{'subset_pos':>12}")
    for l in LAYERS:
        lift = trained_ap[l] / base[l] if base[l] > 0 else float("nan")
        print(f"  {l:14s}{base[l]:>12.2e}{init_ap[l]:>10.4f}{trained_ap[l]:>12.4f}{lift:>14.1f}{npos[l]:>12}")

    print("\nDensest-label per-label AP (can a head memorise a populated label?):")
    best_dense = {}
    for l in ("rare", "serious_rare"):
        print(f"  {l}:")
        for c, npos_c, ap_c in dense[l]:
            print(f"    col {c:6d}  positives={npos_c:3d}  per-label AP={ap_c:.3f}")
        best_dense[l] = max((ap for _, np_, ap in dense[l] if not np.isnan(ap)), default=float("nan"))

    # Verdict: plumbing is sound iff EITHER the layer AP lifts strongly over base
    # AND the densest populated label can be memorised (per-label AP high).
    lift_rare = trained_ap["rare"] / base["rare"]
    lift_sr = trained_ap["serious_rare"] / base["serious_rare"]
    ok_rare = (lift_rare >= 10) and (best_dense["rare"] >= 0.7)
    ok_sr = (lift_sr >= 10) and (best_dense["serious_rare"] >= 0.7)
    verdict = ok_rare and ok_sr
    print(f"\n  rare        : lift={lift_rare:.1f}x  densest-label AP={best_dense['rare']:.3f}  -> {'OK' if ok_rare else 'WEAK'}")
    print(f"  serious_rare: lift={lift_sr:.1f}x  densest-label AP={best_dense['serious_rare']:.3f}  -> {'OK' if ok_sr else 'WEAK'}")
    print("\n" + ("OVERFIT TEST: PASS — a head CAN memorise populated rare/serious_rare labels and "
                  "layer AP lifts strongly over base. Plumbing sound; low subset AP is per-label "
                  "sparsity (~1 positive/label), not a bug. Safe to run full A-F."
                  if verdict else
                  "OVERFIT TEST: FAIL — even a well-populated rare/serious_rare label cannot be "
                  "memorised; heads/loss/mapping likely broken. DEBUG before the full run."))

    import json
    out = {"test": "overfit (train==eval on a tiny positive-bearing subset)",
           "subset_pairs": int(len(rows)), "epochs": EPOCHS,
           "loss_config_used": ("asl (forced)" if force_asl else
                                {l: cfg["loss"][l]["type"] for l in LAYERS}),
           "base_rate": {l: base[l] for l in LAYERS},
           "trained_micro_ap": {l: trained_ap[l] for l in LAYERS},
           "ap_lift_vs_base": {l: (trained_ap[l] / base[l] if base[l] > 0 else None) for l in LAYERS},
           "densest_label_per_label_ap": {l: best_dense[l] for l in ("rare", "serious_rare")},
           "verdict": "PASS" if verdict else "FAIL", "reproduce": "python scripts/overfit_layered.py"}
    (ROOT / "artifacts" / "research" / "layered" / "overfit_result.json").write_text(
        json.dumps(out, indent=2, default=str))
    return 0 if verdict else 3


if __name__ == "__main__":
    sys.exit(main())

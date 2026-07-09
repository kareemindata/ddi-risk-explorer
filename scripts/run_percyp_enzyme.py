#!/usr/bin/env python
"""Per-CYP enzyme layers: decompose the enzyme layer into one head per CYP
(CYP1A2 / CYP2C19 / CYP2C9 / CYP2D6 / CYP3A4). Each head predicts that single CYP's
directional inhibitor->substrate mechanism from the shared structural representation.

Answers: which CYP mechanisms are learnable from molecular structure, and how does
each generalise from seen (warm) to fully-unseen (strict-cold) drugs? No transfer
variants — this is a mechanistic decomposition, scored per CYP (AP over its base rate).

  python scripts/run_percyp_enzyme.py --seeds 42,123,456,7,17,33,101,202,2024 --splits cold,warm
  python scripts/run_percyp_enzyme.py --quick --splits warm
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_enzyme_layered as R                                              # noqa: E402
import run_layered_experiment as RLE                                        # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig            # noqa: E402
from src.ddi_risk_explorer.research.enzyme_layer import (                    # noqa: E402
    build_enzyme_features, pair_mechanism_target_per_cyp, CYPS)
from src.ddi_risk_explorer.research.multimodal import PerCYPEnzymeLayeredModel  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "enzyme_percyp"


def build_targets(data, device):
    rep_map = pd.read_csv(ROOT / "artifacts/research/rq5/rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    ez = build_enzyme_features(data["id_vocab"], rep_map, device, ROOT)
    d1 = data["d1"].cpu().numpy(); d2 = data["d2"].cpu().numpy()
    Yc = pair_mechanism_target_per_cyp(ez["INH"], ez["SUB"], d1, d2)   # (N, 5)
    return ez["coverage"], torch.tensor(Yc, device=device)


def train_one(layer_cols, data, cyp_y, tr, va, seed, cfg, quick, device):
    torch.manual_seed(seed); np.random.seed(seed)
    Y, feats, d1, d2 = data["Y"], data["feats"], data["d1"], data["d2"]
    tf_train = np.asarray(Y[tr].sum(0)).ravel().astype(int)
    tcfg = cfg["training"]; batch = tcfg["batch_size"]
    p1, p1pat = (2, 1) if quick else (tcfg["phase1_epochs"], tcfg["phase1_patience"])
    p2, p2pat = (2, 1) if quick else (tcfg["phase2_epochs"], tcfg["phase2_patience"])
    if quick:
        tr = tr[:min(len(tr), 20000)]
    model = PerCYPEnzymeLayeredModel(len(data["id_vocab"]), data["n_tokens"], len(RLE.CATEGORIES),
                                     layer_cols, Y.shape[1], CYPS).to(device)
    losses = RLE.make_layer_losses(layer_cols, tf_train, len(tr), cfg["loss"], True, device)
    # per-CYP BCE with per-CYP pos_weight
    cyp_pw = []
    for j in range(len(CYPS)):
        npos = float(cyp_y[tr][:, j].sum().item()); nneg = len(tr) - npos
        cyp_pw.append(max(1.0, nneg / max(1.0, npos)))
    cyp_crit = [nn.BCEWithLogitsLoss(pos_weight=torch.tensor([w], device=device)) for w in cyp_pw]
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])

    def run_epoch(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx
        tot = 0.0
        for i in range(0, len(order), batch):
            j = order[i:i + batch]; jt = torch.tensor(j, device=device)
            out = model.forward_layers_cyp(feats, d1[jt], d2[jt])
            loss = 0.0
            for layer, cols in layer_cols.items():
                yb = torch.tensor(Y[j][:, cols].toarray(), dtype=torch.float32, device=device)
                lcrit, w = losses[layer]; loss = loss + w * lcrit(out[layer], yb)
            for cj, c in enumerate(CYPS):
                loss = loss + cyp_crit[cj](out[f"cyp::{c}"], cyp_y[jt][:, cj])
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot

    def phase(maxep, patience):
        best, best_state, bad = float("inf"), None, 0
        for _ in range(maxep):
            run_epoch(tr, True)
            with torch.no_grad():
                vl = run_epoch(va, False)
            if vl < best - 1e-5:
                best, best_state, bad = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state:
            model.load_state_dict(best_state)

    t0 = time.time()
    phase(p1, p1pat); phase(p2, p2pat)
    return model, {"cyp_pos_weight": {c: round(w, 2) for c, w in zip(CYPS, cyp_pw)},
                   "runtime_sec": round(time.time() - t0, 1)}


@torch.no_grad()
def evaluate(model, data, cyp_y, te, quick, device):
    feats, d1, d2 = data["feats"], data["d1"], data["d2"]
    if quick:
        te = te[:min(len(te), 8000)]
    model.eval(); logits = {c: [] for c in CYPS}
    for i in range(0, len(te), 4096):
        j = te[i:i + 4096]; jt = torch.tensor(j, device=device)
        out = model.forward_layers_cyp(feats, d1[jt], d2[jt])
        for c in CYPS:
            logits[c].append(out[f"cyp::{c}"].cpu().numpy().astype(np.float32))
    res = {}
    yte = cyp_y[te].cpu().numpy()
    for cj, c in enumerate(CYPS):
        yt = yte[:, cj]; sc = np.concatenate(logits[c])
        d = {"n_positives": int(yt.sum()), "base_rate": float(yt.mean())}
        if 0 < yt.sum() < len(yt):
            d["micro_ap"] = float(average_precision_score(yt, sc))
            d["auroc"] = float(roc_auc_score(yt, sc))
            d["lift"] = round(d["micro_ap"] / max(d["base_rate"], 1e-9), 1)
        res[c] = d
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "layered_ddi.yaml"))
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--splits", default="cold,warm")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    seeds = [int(s) for s in (args.seeds.split(",") if args.seeds else cfg["seeds"])]
    splits = args.splits.split(",")
    if args.quick:
        seeds = seeds[:1]
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(ResearchConfig().resolve_device())
    print(f"device={device} seeds={seeds} splits={splits} quick={args.quick} CYPs={CYPS}", flush=True)

    data = RLE.load_everything(device)
    layer_cols = RLE.build_layer_cols(data["band_index"], cfg["stratification"])
    cov, cyp_y = build_targets(data, device)
    print("[enzyme coverage]", json.dumps(cov), flush=True)
    drugs = R.load_drug_universe()
    row_cache = {}

    for split in splits:
        for seed in seeds:
            if (split, seed) not in row_cache:
                row_cache[(split, seed)] = R.get_rows(split, seed, data, drugs, "strict")
            tr, va, te = row_cache[(split, seed)]
            tag = f"{split}_seed{seed}"
            if args.resume and (OUT / f"{tag}.json").exists():
                print(f"=== {tag} (resume skip) ===", flush=True); continue
            print(f"=== {tag} === train {len(tr):,} test {len(te):,}", flush=True)
            model, info = train_one(layer_cols, data, cyp_y, tr, va, seed, cfg, args.quick, device)
            per_cyp = evaluate(model, data, cyp_y, te, args.quick, device)
            (OUT / f"{tag}.json").write_text(json.dumps(
                {"split": split, "seed": seed, "quick": args.quick, "cold_type": "strict_both_unseen",
                 "info": info, "per_cyp": per_cyp, "coverage": cov}, indent=2, default=str))
            for c in CYPS:
                m = per_cyp[c]
                print(f"    {c:8s} AP={m.get('micro_ap', float('nan')):.4f} "
                      f"base={m['base_rate']:.4f} lift={m.get('lift', '-')} pos={m['n_positives']}", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # aggregate per (split, cyp) across seeds
    recs = []
    for jf in sorted(OUT.glob("*_seed*.json")):
        try:
            d = json.loads(jf.read_text())
        except Exception:
            continue
        if d.get("quick"):
            continue
        for c, m in d.get("per_cyp", {}).items():
            recs.append({"split": d["split"], "seed": d["seed"], "cyp": c,
                         "micro_ap": m.get("micro_ap"), "base_rate": m.get("base_rate"),
                         "lift": m.get("lift"), "n_positives": m.get("n_positives")})
    if recs:
        df = pd.DataFrame(recs)
        agg = (df.groupby(["split", "cyp"]).agg(
            ap_mean=("micro_ap", "mean"), ap_std=("micro_ap", "std"),
            base_rate=("base_rate", "mean"), lift_mean=("lift", "mean"),
            n_seeds=("seed", "nunique")).reset_index())
        df.to_csv(OUT / "percyp_raw.csv", index=False)
        agg.to_csv(OUT / "percyp_agg.csv", index=False)
        (OUT / "percyp_summary.json").write_text(json.dumps(
            {"seeds": seeds, "splits": splits, "cyps": CYPS, "coverage": cov}, indent=2))
        print("\n" + "=" * 70 + "\nPER-CYP mechanism AP (mean over seeds)\n" + "=" * 70)
        print(agg.to_string(index=False))
        print("\n[artifacts] ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Phase 6.1 — Is there serious-rare signal in RAW full chemistry that we are discarding?

Direct information test (NO model rep, NO retraining, NO external data): probe serious-rare and common
labels from RAW chemistry pair features built from the GNN graph embedding (GINE) + ECFP4 Tanimoto +
RDKit descriptors, on the STRICT drug-disjoint cold reference split, restricted to BOTH-graph small-
molecule pairs (the fairest scope for chemistry). Compares macro-AP vs no-skill floor + train-only
popularity. Answers: does full chemistry carry serious-rare signal for UNSEEN drugs, or not?
Out -> artifacts/research/phase6/chemistry_signal_probe.json
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
SC = ROOT / "artifacts" / "research" / "strict_cold_split"
P5M = ROOT / "artifacts" / "research" / "phase5_5m"
OUT = ROOT / "artifacts" / "research" / "phase6"
DCOLS = ["mol_wt", "tpsa", "logp", "h_donors", "h_acceptors", "rotatable_bonds", "ring_count",
         "aromatic_rings", "heteroatoms", "fraction_csp3"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    part = pd.read_csv(SC / "strict_cold_drug_partitions.csv", dtype={"drug_id": str})
    pmap = dict(zip(part.drug_id, part.partition))
    li = pd.read_csv(ROOT / "artifacts/research/layers/layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    sev = np.isin(li["severity_heuristic"].to_numpy(), ["serious", "severe", "fatal"])
    band = li["frequency_band"].to_numpy()

    # RAW chemistry per drug: GINE graph emb + Morgan + descriptors (small molecules only)
    g = np.load(RQ5 / "rq5_drug_graph_emb.npz", allow_pickle=True)
    G = {str(k): v.astype(np.float32) for k, v in zip(g["ids"], g["emb"])}
    fp = np.load(P5M / "molecular_features/molecular_fingerprints.npz", allow_pickle=True)
    MO = {d: fp["morgan"][i].astype(np.float32) for i, d in enumerate(fp["ids"])}
    desc = pd.read_csv(P5M / "molecular_knowledge/drug_molecular_descriptors.csv", dtype={"drug_id": str}).set_index("drug_id")
    D = {}
    dv = desc[DCOLS].to_numpy(float); mu, sd = dv.mean(0), dv.std(0) + 1e-6
    for d in desc.index:
        D[d] = ((desc.loc[d, DCOLS].to_numpy(float) - mu) / sd).astype(np.float32)
    smol = set(G) & set(MO) & set(D)

    def both_graph(rows):
        a, b = pairs.ID1.values[rows], pairs.ID2.values[rows]
        keep = np.array([x in smol and y in smol for x, y in zip(a, b)])
        return rows[keep]
    p1 = pairs.ID1.map(pmap).to_numpy(); p2 = pairs.ID2.map(pmap).to_numpy()
    tr = both_graph(np.where((p1 == "train") & (p2 == "train"))[0])
    te = both_graph(np.where((p1 == "test") & (p2 == "test"))[0])
    if len(tr) > 30000:
        tr = rng.choice(tr, 30000, replace=False)

    def feats(rows):
        a, b = pairs.ID1.values[rows], pairs.ID2.values[rows]
        g1 = np.stack([G[x] for x in a]); g2 = np.stack([G[y] for y in b])
        m1 = np.stack([MO[x] for x in a]); m2 = np.stack([MO[y] for y in b])
        inter = (m1 * m2).sum(1); tan = (inter / (m1.sum(1) + m2.sum(1) - inter + 1e-6)).reshape(-1, 1)
        d1 = np.stack([D[x] for x in a]); d2 = np.stack([D[y] for y in b])
        return np.concatenate([np.abs(g1 - g2), g1 * g2, tan, np.abs(d1 - d2)], 1).astype(np.float32)
    Xtr, Xte = feats(tr), feats(te)
    Ytr, Yte = Y[tr].toarray(), Y[te].toarray()

    # popularity baseline (train-only degree)
    from collections import Counter
    cnt = Counter(); cnt.update(pairs.ID1.values[tr]); cnt.update(pairs.ID2.values[tr])
    pop_te = (np.log1p([cnt.get(x, 0) for x in pairs.ID1.values[te]]) +
              np.log1p([cnt.get(y, 0) for y in pairs.ID2.values[te]]))

    def view(mask, name, cap=70):
        cols = np.where(mask & (Yte.sum(0) > 0) & (Ytr.sum(0) >= 5))[0]
        if len(cols) > cap:
            cols = rng.choice(cols, cap, replace=False)
        chem, floor, popa = [], [], []
        for c in cols:
            if Yte[:, c].sum() == 0:
                continue
            clf = LogisticRegression(max_iter=200, class_weight="balanced"); clf.fit(Xtr, Ytr[:, c])
            chem.append(average_precision_score(Yte[:, c], clf.predict_proba(Xte)[:, 1]))
            floor.append(Yte[:, c].mean())
            popa.append(average_precision_score(Yte[:, c], pop_te))
        return {"n_labels": len(chem), "n_test_pairs": int(Xte.shape[0]),
                "raw_chem_macro_ap": round(float(np.mean(chem)), 5),
                "floor_macro_ap": round(float(np.mean(floor)), 5),
                "train_only_popularity_macro_ap": round(float(np.mean(popa)), 5),
                "chem_minus_floor": round(float(np.mean(chem) - np.mean(floor)), 5),
                "chem_minus_popularity": round(float(np.mean(np.array(chem) - np.array(popa))), 5)}

    sr = np.isin(band, ["rare", "extreme"]) & sev
    rep = {"_provenance": {"date": "2026-06-29", "test": "strict drug-disjoint cold reference, BOTH-graph small-molecule pairs",
                           "n_train_pairs": int(len(tr)), "n_test_pairs": int(len(te)),
                           "features": "RAW chemistry: |GINE1-GINE2| + GINE1*GINE2 + ECFP4 Tanimoto + |descriptor diff|"},
           "serious_rare": view(sr, "serious_rare"),
           "common_POSITIVE_CONTROL": view(band == "common", "common")}
    (OUT / "chemistry_signal_probe.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

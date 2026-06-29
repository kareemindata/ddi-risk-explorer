#!/usr/bin/env python
"""Phase 6.3 — mechanism-pooled serious-rare signal test (the Phase-5.75 reframe, now executable).

Per-label serious-rare is underpowered (~1-2 positives/label). POOL across labels and ask the powered
question: for drug pairs whose two drugs share a CYP mechanism, are they ENRICHED for observed
serious-rare co-reports, BEYOND structure (+degree), on held-out (both-drugs-unseen) drugs?

Uses real TDC CYP labels (inhibition Veith + substrate Carbon-Mangels), drug-intrinsic (leakage-safe).
NO retraining. Scaffold-disjoint drug folds -> inductive both-unseen pairs.

Decision: AUROC(structure+mechanism) - AUROC(structure) CI > 0  => CYP mechanism carries pooled
serious-rare signal beyond structure (pooling/routing justified). Else => it does not.
Out -> artifacts/research/phase6/mechanism_pooled_test.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
TDC = ROOT / "data" / "external" / "tdc_cyp"
P5M = ROOT / "artifacts" / "research" / "phase5_5m"
OUT = ROOT / "artifacts" / "research" / "phase6"
ISO = ["1A2", "2C9", "2C19", "2D6", "3A4"]
SUB_ISO = ["2C9", "2D6", "3A4"]
DCOLS = ["mol_wt", "tpsa", "logp", "h_donors", "h_acceptors", "rotatable_bonds", "ring_count",
         "aromatic_rings", "heteroatoms", "fraction_csp3"]


def ikey(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    try:
        return Chem.inchi.MolToInchiKey(m)[:14] if m else None
    except Exception:
        return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sm = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(sm.rxnorm_id, sm.canonical_smiles.fillna(sm.smiles)))
    desc = pd.read_csv(P5M / "molecular_knowledge/drug_molecular_descriptors.csv", dtype={"drug_id": str}).set_index("drug_id")
    fp = np.load(P5M / "molecular_features/molecular_fingerprints.npz", allow_pickle=True)
    fpid = {d: i for i, d in enumerate(fp["ids"])}

    # per-drug CYP profile from TDC (InChIKey map)
    def tdc_label(fname):
        t = pd.read_csv(TDC / fname); t["ik"] = t["Drug"].map(ikey)
        return t.dropna(subset=["ik"]).groupby("ik")["Y"].mean().round().astype(int)
    inh = {i: tdc_label(f"CYP{i}_Veith.csv") for i in ISO}
    sub = {i: tdc_label(f"CYP{i}_Substrate_CarbonMangels.csv") for i in SUB_ISO}

    drugs = [d for d in desc.index if d in fpid and isinstance(smap.get(d), str)]
    dik = {d: ikey(smap[d]) for d in drugs}
    # keep drugs annotated for ALL 5 inhibition isoforms (complete mechanism vector)
    ann = [d for d in drugs if dik[d] and all(dik[d] in inh[i].index for i in ISO)]
    INH = {d: np.array([int(inh[i][dik[d]]) for i in ISO]) for d in ann}
    SUB = {d: np.array([int(sub[i][dik[d]]) if dik[d] in sub[i].index else 0 for i in SUB_ISO]) for d in ann}
    aset = set(ann)

    # pairs among annotated small molecules + pooled serious-rare target
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    li = pd.read_csv(ROOT / "artifacts/research/layers/layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    sev = np.isin(li["severity_heuristic"].to_numpy(), ["serious", "severe", "fatal"])
    sr_cols = np.where(np.isin(li["frequency_band"].to_numpy(), ["rare", "extreme"]) & sev)[0]
    keep = pairs.ID1.isin(aset).to_numpy() & pairs.ID2.isin(aset).to_numpy()
    pix = np.where(keep)[0]
    Z = (np.asarray(Y[pix][:, sr_cols].sum(1)).ravel() > 0).astype(int)   # pooled serious-rare co-report
    a = pairs.ID1.values[pix]; b = pairs.ID2.values[pix]

    dv = desc[DCOLS].to_numpy(float); mu, sd = dv.mean(0), dv.std(0) + 1e-6
    Dn = {d: ((desc.loc[d, DCOLS].to_numpy(float) - mu) / sd) for d in ann}
    pu = pd.read_csv(ROOT / "artifacts/research/product_universe/product_universe_table.csv", dtype={"rxnorm_id": str}).set_index("rxnorm_id")
    deg = {d: np.log1p(float(pu.loc[d, "n_pair_rows"])) if d in pu.index else 0.0 for d in ann}

    def mech_feats(a, b):
        ia, ib = INH[a], INH[b]; sa, sb = SUB[a], SUB[b]
        both_inh = (ia & ib).astype(float)                                  # 5
        inhsub = np.array([float((ia[ISO.index(i)] and sb[SUB_ISO.index(i)]) or
                                 (ib[ISO.index(i)] and sa[SUB_ISO.index(i)])) for i in SUB_ISO])  # 3
        agg = np.array([both_inh.sum(), inhsub.sum(), float(both_inh.sum() > 0 or inhsub.sum() > 0)])
        return np.concatenate([both_inh, inhsub, agg])                      # 11
    def struct_feats(a, b):
        m1, m2 = fp["morgan"][fpid[a]].astype(float), fp["morgan"][fpid[b]].astype(float)
        inter = (m1 * m2).sum(); tan = inter / (m1.sum() + m2.sum() - inter + 1e-6)
        dd = np.abs(Dn[a] - Dn[b])
        return np.concatenate([[tan], dd, [deg[a] + deg[b], abs(deg[a] - deg[b])]])  # 1+10+2

    M = np.stack([mech_feats(x, y) for x, y in zip(a, b)])
    S = np.stack([struct_feats(x, y) for x, y in zip(a, b)])
    scaf = {d: (MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smap[d])) or d) for d in ann}
    ga = np.array([scaf[x] for x in a]); gb = np.array([scaf[y] for y in b])

    # scaffold-disjoint drug folds -> both-unseen test pairs
    uniq_scaf = pd.factorize(pd.Series(list(set(scaf.values()))))[0]
    scaf_id = {s: i for s, i in zip(set(scaf.values()), uniq_scaf)}
    fold_of = {s: (scaf_id[s] % 5) for s in scaf_id}
    fa = np.array([fold_of[scaf[x]] for x in a]); fb = np.array([fold_of[scaf[y]] for y in b])

    def cv(feat_builders):
        aucs = []
        for k in range(5):
            te = (fa == k) & (fb == k)
            trm = (fa != k) & (fb != k)
            if Z[te].sum() < 10 or Z[trm].sum() < 10 or te.sum() < 50:
                continue
            X = np.concatenate([f for f in feat_builders], 1)
            clf = LogisticRegression(max_iter=500, class_weight="balanced")
            clf.fit(X[trm], Z[trm]); aucs.append(roc_auc_score(Z[te], clf.predict_proba(X[te])[:, 1]))
        if len(aucs) < 2:
            return None
        a_ = np.array(aucs); return (float(a_.mean()), float(1.96 * a_.std(ddof=1) / np.sqrt(len(a_))), len(a_))

    rS, rM, rSM = cv([S]), cv([M]), cv([S, M])
    enr = float(Z[M[:, -1] > 0].mean() / max(Z.mean(), 1e-9)) if (M[:, -1] > 0).any() else None
    out = {"_provenance": {"date": "2026-06-29", "labels": "TDC CYP (inhibition+substrate), InChIKey-mapped",
                           "target": "pooled serious-rare co-report (>=1) per pair", "regime": "scaffold-disjoint both-unseen"},
           "n_annotated_drugs": len(ann), "n_pairs": int(len(pix)),
           "pooled_serious_rare_positive_pairs": int(Z.sum()), "Z_base_rate": round(float(Z.mean()), 4),
           "shared_cyp_mechanism_enrichment_for_serious_rare": round(enr, 3) if enr else None,
           "AUROC_structure_plus_degree": None if not rS else {"auc": round(rS[0], 3), "ci": round(rS[1], 3)},
           "AUROC_mechanism_only": None if not rM else {"auc": round(rM[0], 3), "ci": round(rM[1], 3)},
           "AUROC_structure_plus_mechanism": None if not rSM else {"auc": round(rSM[0], 3), "ci": round(rSM[1], 3)}}
    if rS and rSM:
        d = rSM[0] - rS[0]; dh = (rS[1] ** 2 + rSM[1] ** 2) ** 0.5
        out["delta_mechanism_adds_over_structure"] = {"delta_auc": round(d, 4), "ci95": [round(d - dh, 4), round(d + dh, 4)],
            "verdict": "MECHANISM ADDS beyond structure" if d - dh > 0 else
                       "mechanism does NOT add beyond structure" if d + dh < 0 or abs(d) < 1e-9 else "UNRESOLVED (CI includes 0)"}
    (OUT / "mechanism_pooled_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

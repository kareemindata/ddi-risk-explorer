#!/usr/bin/env python
"""Phase 6.11 — clean QT-DDI benchmark: same pairs, CLEAN vs DIRTY label, same predictors.

For unseen small-molecule drug pairs (scaffold-disjoint, both-unseen):
  Z_clean = both drugs CredibleMeds Known/Possible Risk  (clinically dangerous QT-DDI)
  Z_dirty = >=1 TWOSIDES QT co-report                    (reporting-biased)
Predict each from (a) structure (Tanimoto+descriptors) and (b) degree (popularity). The DDI-level proof
that the OUTCOME is the blocker: structure predicts the CLEAN DDI label and popularity does not, while
on the DIRTY label it inverts. Out -> artifacts/research/phase6/clean_ddi_benchmark.json
"""
from __future__ import annotations
import json
import re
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
P5M = ROOT / "artifacts" / "research" / "phase5_5m"
OUT = ROOT / "artifacts" / "research" / "phase6"
QT = re.compile(r"\bqt\b|torsade|long qt|ventricular (tachy|fibrill|arrhythm)|electrocardiogram qt", re.I)
DCOLS = ["mol_wt", "tpsa", "logp", "h_donors", "h_acceptors", "rotatable_bonds", "ring_count",
         "aromatic_rings", "heteroatoms", "fraction_csp3"]


def main():
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
    cat = json.load(open(ROOT / "data/external/crediblemeds/our_drug_qt_category.json"))
    krpr = {d for d, c in cat.items() if c in ("KR", "PR")}
    desc = pd.read_csv(P5M / "molecular_knowledge/drug_molecular_descriptors.csv", dtype={"drug_id": str}).set_index("drug_id")
    fp = np.load(P5M / "molecular_features/molecular_fingerprints.npz", allow_pickle=True)
    fpid = {d: i for i, d in enumerate(fp["ids"])}
    sm = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(sm.rxnorm_id, sm.canonical_smiles.fillna(sm.smiles)))
    pu = pd.read_csv(ROOT / "artifacts/research/product_universe/product_universe_table.csv", dtype={"rxnorm_id": str}).set_index("rxnorm_id")
    smol = set(desc.index) & set(fpid) & {d for d in smap if isinstance(smap.get(d), str)}

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    li = pd.read_csv(ROOT / "artifacts/research/layers/layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    qt_cols = np.where(li.name.str.contains(QT, na=False).to_numpy())[0]
    keep = pairs.ID1.isin(smol).to_numpy() & pairs.ID2.isin(smol).to_numpy()
    pix = np.where(keep)[0]
    if len(pix) > 60000:
        pix = rng.choice(pix, 60000, replace=False)
    a = pairs.ID1.values[pix]; b = pairs.ID2.values[pix]
    Z_clean = np.array([(x in krpr and y in krpr) for x, y in zip(a, b)], int)
    Z_dirty = (np.asarray(Y[pix][:, qt_cols].sum(1)).ravel() > 0).astype(int)
    print(f"pairs: {len(pix)} | Z_clean (both KR/PR) pos: {int(Z_clean.sum())} | Z_dirty (TWOSIDES QT) pos: {int(Z_dirty.sum())}", flush=True)

    dv = desc[DCOLS].to_numpy(float); mu, sd = dv.mean(0), dv.std(0) + 1e-6
    Dn = {d: (desc.loc[d, DCOLS].to_numpy(float) - mu) / sd for d in smol}
    deg = {d: np.log1p(float(pu.loc[d, "n_pair_rows"])) if d in pu.index else 0.0 for d in smol}
    scaf = {d: (MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smap[d])) or d) for d in smol}

    def struct(x, y):
        m1, m2 = fp["morgan"][fpid[x]].astype(float), fp["morgan"][fpid[y]].astype(float)
        inter = (m1 * m2).sum(); tan = inter / (m1.sum() + m2.sum() - inter + 1e-6)
        return np.concatenate([[tan], np.abs(Dn[x] - Dn[y]), Dn[x] * Dn[y]])
    S = np.stack([struct(x, y) for x, y in zip(a, b)])
    DEG = np.array([[deg[x] + deg[y], abs(deg[x] - deg[y])] for x, y in zip(a, b)])
    fo = {s: i % 5 for s, i in zip(set(scaf.values()), pd.factorize(pd.Series(list(set(scaf.values()))))[0])}
    fa = np.array([fo[scaf[x]] for x in a]); fb = np.array([fo[scaf[y]] for y in b])

    def cv(X, Z):
        aucs = []
        for k in range(5):
            te = (fa == k) & (fb == k); trm = (fa != k) & (fb != k)
            if Z[te].sum() < 5 or Z[trm].sum() < 5 or te.sum() < 50:
                continue
            c = LogisticRegression(max_iter=500, class_weight="balanced"); c.fit(X[trm], Z[trm])
            aucs.append(roc_auc_score(Z[te], c.predict_proba(X[te])[:, 1]))
        return round(float(np.mean(aucs)), 3) if len(aucs) >= 2 else None

    out = {"_provenance": {"date": "2026-06-29", "regime": "small-molecule pairs, scaffold-disjoint both-unseen"},
           "n_pairs": int(len(pix)), "Z_clean_positive (both KR/PR dangerous QT-DDI)": int(Z_clean.sum()),
           "Z_dirty_positive (TWOSIDES QT co-report)": int(Z_dirty.sum()),
           "CLEAN_QT_DDI_outcome (CredibleMeds both KR/PR)": {
               "structure_AUROC": cv(S, Z_clean), "degree_AUROC": cv(DEG, Z_clean)},
           "DIRTY_outcome (TWOSIDES QT co-report)": {
               "structure_AUROC": cv(S, Z_dirty), "degree_AUROC": cv(DEG, Z_dirty)}}
    (OUT / "clean_ddi_benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Phase 6.8 — CLEAN mechanism slice: does shared hERG blockade predict QT co-reports?

QT prolongation / torsade is the textbook hERG-mediated DDI: two hERG blockers -> additive QT risk.
This is the cleanest, least-confounded mechanism->outcome test. Probe (NO training):
for drug pairs among hERG-annotated drugs, does BOTH-hERG-blocker predict observed QT co-reports
BEYOND structure (and beyond structure+degree), on held-out (scaffold-disjoint, both-unseen) drugs?
+ enrichment + random(shuffled-hERG) control. Out -> artifacts/research/phase6/qt_herg.json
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
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
HERG = ROOT / "data" / "external" / "tdc_herg"
P5M = ROOT / "artifacts" / "research" / "phase5_5m"
OUT = ROOT / "artifacts" / "research" / "phase6"
QT = re.compile(r"\bqt\b|torsade|long qt|ventricular (tachy|fibrill|arrhythm)|electrocardiogram qt", re.I)
DCOLS = ["mol_wt", "tpsa", "logp", "h_donors", "h_acceptors", "rotatable_bonds", "ring_count",
         "aromatic_rings", "heteroatoms", "fraction_csp3"]


def ikey(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    try:
        return Chem.inchi.MolToInchiKey(m)[:14] if m else None
    except Exception:
        return None


def auc_cv(X, y, groups):
    aucs = []
    for tr, te in GroupKFold(5).split(X, y, groups):
        if 0 < y[te].sum() < len(te) and y[tr].sum() > 5:
            c = LogisticRegression(max_iter=400, class_weight="balanced"); c.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], c.predict_proba(X[te])[:, 1]))
    if len(aucs) < 2:
        return None
    a = np.array(aucs); return (float(a.mean()), float(1.96 * a.std(ddof=1) / np.sqrt(len(a))))


def main():
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)
    # hERG per drug (union of available TDC hERG datasets), InChIKey-mapped
    herg = {}
    for f in HERG.glob("hERG*.csv"):
        t = pd.read_csv(f)
        yc = "Y" if "Y" in t.columns else t.columns[-1]
        t["ik"] = t["Drug"].map(ikey)
        for ik, y in t.dropna(subset=["ik"]).groupby("ik")[yc].max().items():
            herg[ik] = max(herg.get(ik, 0), int(y > 0.5))
    print(f"hERG-annotated InChIKeys: {len(herg)}", flush=True)

    sm = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(sm.rxnorm_id, sm.canonical_smiles.fillna(sm.smiles)))
    desc = pd.read_csv(P5M / "molecular_knowledge/drug_molecular_descriptors.csv", dtype={"drug_id": str}).set_index("drug_id")
    fp = np.load(P5M / "molecular_features/molecular_fingerprints.npz", allow_pickle=True)
    fpid = {d: i for i, d in enumerate(fp["ids"])}
    pu = pd.read_csv(ROOT / "artifacts/research/product_universe/product_universe_table.csv", dtype={"rxnorm_id": str}).set_index("rxnorm_id")

    drugs = [d for d in desc.index if d in fpid and isinstance(smap.get(d), str) and ikey(smap[d]) in herg]
    hl = {d: herg[ikey(smap[d])] for d in drugs}
    print(f"our hERG-annotated drugs: {len(drugs)} | blockers: {sum(hl.values())}", flush=True)

    li = pd.read_csv(ROOT / "artifacts/research/layers/layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    qt_cols = np.where(li.name.str.contains(QT, na=False).to_numpy())[0]
    print(f"QT-related labels: {len(qt_cols)}", flush=True)
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    aset = set(drugs)
    keep = pairs.ID1.isin(aset).to_numpy() & pairs.ID2.isin(aset).to_numpy()
    pix = np.where(keep)[0]
    Z = (np.asarray(Y[pix][:, qt_cols].sum(1)).ravel() > 0).astype(int)
    a = pairs.ID1.values[pix]; b = pairs.ID2.values[pix]
    print(f"pairs among hERG drugs: {len(pix)} | QT-positive pairs: {int(Z.sum())} (base {Z.mean():.4f})", flush=True)
    if Z.sum() < 30:
        (OUT / "qt_herg.json").write_text(json.dumps({"status": "underpowered", "qt_pos_pairs": int(Z.sum()),
                                                       "n_pairs": int(len(pix)), "n_herg_drugs": len(drugs)}, indent=2))
        print("UNDERPOWERED -> stop"); return 0

    dv = desc[DCOLS].to_numpy(float); mu, sd = dv.mean(0), dv.std(0) + 1e-6
    Dn = {d: (desc.loc[d, DCOLS].to_numpy(float) - mu) / sd for d in drugs}
    deg = {d: np.log1p(float(pu.loc[d, "n_pair_rows"])) if d in pu.index else 0.0 for d in drugs}
    scaf = {d: (MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smap[d])) or d) for d in drugs}

    def struct(x, y):
        m1, m2 = fp["morgan"][fpid[x]].astype(float), fp["morgan"][fpid[y]].astype(float)
        inter = (m1 * m2).sum(); tan = inter / (m1.sum() + m2.sum() - inter + 1e-6)
        return np.concatenate([[tan], np.abs(Dn[x] - Dn[y])])
    S = np.stack([struct(x, y) for x, y in zip(a, b)])
    DEG = np.array([[deg[x] + deg[y], abs(deg[x] - deg[y])] for x, y in zip(a, b)])
    MECH = np.array([[float(hl[x] and hl[y]), float(hl[x] + hl[y])] for x, y in zip(a, b)])  # both-hERG, sum
    MECH_R = MECH.copy(); rng.shuffle(MECH_R)
    g = pd.factorize(pd.Series([scaf[x] for x in a]))[0]  # group by drug-A scaffold (both-unseen via fold)
    fo = {s: i % 5 for s, i in zip(set(scaf.values()), pd.factorize(pd.Series(list(set(scaf.values()))))[0])}
    fa = np.array([fo[scaf[x]] for x in a]); fb = np.array([fo[scaf[y]] for y in b])

    def cv(*blocks):
        aucs = []
        for k in range(5):
            te = (fa == k) & (fb == k); trm = (fa != k) & (fb != k)
            if Z[te].sum() < 5 or Z[trm].sum() < 5 or te.sum() < 30:
                continue
            X = np.concatenate(blocks, 1)
            c = LogisticRegression(max_iter=500, class_weight="balanced"); c.fit(X[trm], Z[trm])
            aucs.append(roc_auc_score(Z[te], c.predict_proba(X[te])[:, 1]))
        if len(aucs) < 2:
            return None
        ar = np.array(aucs); return (float(ar.mean()), float(1.96 * ar.std(ddof=1) / np.sqrt(len(ar))), len(ar))

    rS, rSM, rM = cv(S), cv(S, MECH), cv(MECH)
    rSD, rSDM = cv(S, DEG), cv(S, DEG, MECH)
    rSMR = cv(S, MECH_R)
    enr = float(Z[MECH[:, 0] > 0].mean() / max(Z.mean(), 1e-9)) if (MECH[:, 0] > 0).any() else None

    def d(a_, b_):
        if not a_ or not b_:
            return None
        dd = a_[0] - b_[0]; h = (a_[1] ** 2 + b_[1] ** 2) ** 0.5
        return {"delta": round(dd, 4), "ci95": [round(dd - h, 4), round(dd + h, 4)],
                "verdict": "EXCLUDES_0_positive" if dd - h > 0 else ("EXCLUDES_0_negative" if dd + h < 0 else "INCLUDES_0")}
    out = {"_provenance": {"date": "2026-06-29", "test": "shared-hERG -> QT co-reports, scaffold-disjoint both-unseen"},
           "n_herg_drugs": len(drugs), "n_pairs": int(len(pix)), "qt_labels": int(len(qt_cols)),
           "qt_positive_pairs": int(Z.sum()), "Z_base_rate": round(float(Z.mean()), 4),
           "both_hERG_enrichment_for_QT": round(enr, 3) if enr else None,
           "AUROC_structure": None if not rS else round(rS[0], 3),
           "AUROC_structure+mech": None if not rSM else round(rSM[0], 3),
           "AUROC_mech_only": None if not rM else round(rM[0], 3),
           "AUROC_structure+degree": None if not rSD else round(rSD[0], 3),
           "AUROC_structure+degree+mech": None if not rSDM else round(rSDM[0], 3),
           "mech_adds_over_structure": d(rSM, rS),
           "mech_adds_over_structure+degree": d(rSDM, rSD),
           "mech_vs_shuffled_control": d(rSM, rSMR)}
    (OUT / "qt_herg.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

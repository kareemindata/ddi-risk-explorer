#!/usr/bin/env python
"""Phase 6.2 — structure→mechanism test using TDC CYP labels (external, drug-intrinsic, leakage-safe).

Maps TDC CYP (Veith inhibition + Carbon-Mangels substrate) labels to our drugs by InChIKey, then asks
the decisive question (NO retraining): does the model's learned representation R decode CYP membership
*beyond raw structure* (ECFP4+descriptors)? Scaffold-disjoint folds; name + degree controls.

R > ECFP  -> rep carries mechanism beyond structure.
R ~ ECFP  -> mechanism is structure-derivable AND retained in the rep (chemistry carries mechanism).
R < ECFP  -> side-effect training DISCARDED mechanism-relevant chemistry (we ARE underusing it).
Out -> artifacts/research/phase6/cyp_mechanism_probe.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_8_probe as P8  # noqa: E402

TDC = ROOT / "data" / "external" / "tdc_cyp"
P5M = ROOT / "artifacts" / "research" / "phase5_5m"
OUT = ROOT / "artifacts" / "research" / "phase6"
DCOLS = ["mol_wt", "tpsa", "logp", "h_donors", "h_acceptors", "rotatable_bonds", "ring_count",
         "aromatic_rings", "heteroatoms", "fraction_csp3"]


def ikey(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        return Chem.inchi.MolToInchiKey(m)[:14]   # connectivity block (salt/tautomer-robust)
    except Exception:
        return None


def auc_cv(X, y, groups):
    if y.sum() < 12 or y.sum() > len(y) - 12:
        return None
    aucs = []
    for tr, te in GroupKFold(5).split(X, y, groups):
        if 0 < y[te].sum() < len(te):
            clf = LogisticRegression(max_iter=400, class_weight="balanced")
            clf.fit(X[tr], y[tr]); aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    if len(aucs) < 2:
        return None
    a = np.array(aucs); h = 1.96 * a.std(ddof=1) / np.sqrt(len(a))
    return (float(a.mean()), float(h))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # our drugs -> R (learned rep), ECFP, descriptors, name, degree, scaffold, InChIKey
    m, ck = P8.load_model(P8.CK / "rq5_asl_fulldata.pt")
    ff = ck["feature_files"]
    idv = pd.read_csv(ROOT / ff["id_vocab"], dtype={"rxnorm_id": str})
    id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep = pd.read_csv(ROOT / ff["representation_map"], dtype={"rxnorm_id": str})
    feats, _, _, _ = P8.build_drug_feature_tensors(rep, id_vocab, ROOT / ff["name_tokens"],
                                                   ROOT / ff["graph_emb_npz"], ff["categories"], torch.device("cpu"))
    with torch.no_grad():
        Rall = m.drug_reps(feats).numpy()
    rid = {r: i for i, r in enumerate(id_vocab)}
    fp = np.load(P5M / "molecular_features/molecular_fingerprints.npz", allow_pickle=True)
    fpid = {d: i for i, d in enumerate(fp["ids"])}
    desc = pd.read_csv(P5M / "molecular_knowledge/drug_molecular_descriptors.csv", dtype={"drug_id": str}).set_index("drug_id")
    sm = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(sm.rxnorm_id, sm.canonical_smiles.fillna(sm.smiles)))
    pu = pd.read_csv(ROOT / "artifacts/research/product_universe/product_universe_table.csv", dtype={"rxnorm_id": str}).set_index("rxnorm_id")
    nt = json.loads((ROOT / ff["name_tokens"]).read_text()); dtok = nt["drug_tokens"]; ntok = len(nt["token_vocab"])

    drugs = [d for d in desc.index if d in rid and d in fpid and isinstance(smap.get(d), str)]
    our_ik = {d: ikey(smap[d]) for d in drugs}
    dv = desc[DCOLS].to_numpy(float); mu, sd = dv.mean(0), dv.std(0) + 1e-6
    scaf = {}
    for d in drugs:
        mo = Chem.MolFromSmiles(smap[d]); scaf[d] = MurckoScaffold.MurckoScaffoldSmiles(mol=mo) if mo else d

    report = {"_provenance": {"date": "2026-06-29", "checkpoint": "rq5_asl_fulldata.pt (frozen)",
                              "labels": "TDC CYP (Veith inhibition + Carbon-Mangels substrate), mapped by InChIKey",
                              "question": "does the learned rep R decode CYP BEYOND raw structure (ECFP4+desc)?"}, "per_isoform": {}}
    for f in sorted(TDC.glob("CYP*.csv")):
        tdc = pd.read_csv(f)
        tdc["ik"] = tdc["Drug"].map(ikey)
        lab = tdc.dropna(subset=["ik"]).groupby("ik")["Y"].mean().round().astype(int)  # majority per InChIKey
        rows = [d for d in drugs if our_ik[d] in lab.index]
        if len(rows) < 60:
            report["per_isoform"][f.stem] = {"matched_drugs": len(rows), "status": "too few mapped -> skipped"}
            continue
        y = np.array([lab[our_ik[d]] for d in rows])
        idx = [rid[d] for d in rows]
        R = Rall[idx]
        ECFP = np.concatenate([fp["morgan"][[fpid[d] for d in rows]].astype(np.float32),
                               (np.stack([desc.loc[d, DCOLS].to_numpy(float) for d in rows]) - mu) / sd], 1)
        NAME = np.zeros((len(rows), ntok), np.float32)
        for k, d in enumerate(rows):
            for t in dtok.get(d, []):
                NAME[k, int(t)] = 1.0
        DEG = np.log1p(pu.loc[rows, "n_pair_rows"].to_numpy(float)).reshape(-1, 1)
        groups = pd.factorize(pd.Series([scaf[d] for d in rows]))[0]
        rR, rE, rN, rD = auc_cv(R, y, groups), auc_cv(ECFP, y, groups), auc_cv(NAME, y, groups), auc_cv(DEG, y, groups)
        if rR and rE:
            delta = rR[0] - rE[0]; dh = (rR[1] ** 2 + rE[1] ** 2) ** 0.5
            report["per_isoform"][f.stem] = {
                "matched_drugs": len(rows), "n_positive": int(y.sum()), "prevalence": round(float(y.mean()), 3),
                "R_auc": round(rR[0], 3), "ECFP_auc": round(rE[0], 3),
                "name_auc": round(rN[0], 3) if rN else None, "degree_auc": round(rD[0], 3) if rD else None,
                "delta_R_minus_ECFP": round(delta, 3), "delta_ci95": [round(delta - dh, 3), round(delta + dh, 3)],
                "verdict": ("R_EXCEEDS_structure" if delta - dh > 0 else
                            "R_BELOW_structure (rep discarded mechanism-relevant chemistry)" if delta + dh < 0 else
                            "R~ECFP (mechanism is structure-derivable & retained)")}
    # summary
    iso = [v for v in report["per_isoform"].values() if "R_auc" in v]
    if iso:
        report["summary"] = {
            "n_isoforms_tested": len(iso),
            "mean_ECFP_auc (structure->CYP, QSAR baseline)": round(float(np.mean([v["ECFP_auc"] for v in iso])), 3),
            "mean_R_auc (learned rep->CYP)": round(float(np.mean([v["R_auc"] for v in iso])), 3),
            "mean_delta_R_minus_ECFP": round(float(np.mean([v["delta_R_minus_ECFP"] for v in iso])), 3),
            "n_isoforms_R_exceeds_structure": int(sum(v["verdict"].startswith("R_EXCEEDS") for v in iso))}
    (OUT / "cyp_mechanism_probe.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report.get("summary", {}), indent=2))
    for k, v in report["per_isoform"].items():
        if "R_auc" in v:
            print(f"  {k}: matched={v['matched_drugs']} prev={v['prevalence']} | ECFP(struct)={v['ECFP_auc']} "
                  f"R(rep)={v['R_auc']} name={v['name_auc']} | d(R-ECFP)={v['delta_R_minus_ECFP']} -> {v['verdict']}")
        else:
            print(f"  {k}: {v.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

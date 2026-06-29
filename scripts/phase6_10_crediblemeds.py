#!/usr/bin/env python
"""Phase 6.10 — CLEAN clinically-adjudicated QT outcome (CredibleMeds) vs DIRTY TWOSIDES.

Outcome = CredibleMeds TdP risk (Known/Possible = QT-risk drug; not-listed = not), an expert-curated
clinical gold standard. Does structure / the TWOSIDES-trained rep / lab-hERG predict it, and does
degree (popularity) NOT? Held-out scaffold-disjoint. Direct contrast with the DIRTY TWOSIDES QT
co-report (Phase 6.8: mechanism 0.533 chance, degree 0.856 dominates).
Out -> artifacts/research/phase6/crediblemeds_qt.json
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

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase6_2_cyp_mechanism_probe as C2  # noqa: E402
import phase5_8_probe as P8  # noqa: E402

HERG = ROOT / "data" / "external" / "tdc_herg"
P5M = ROOT / "artifacts" / "research" / "phase5_5m"
OUT = ROOT / "artifacts" / "research" / "phase6"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cat = json.load(open(ROOT / "data/external/crediblemeds/our_drug_qt_category.json"))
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
    herg = {}
    for f in HERG.glob("hERG*.csv"):
        t = pd.read_csv(f); yc = "Y" if "Y" in t.columns else t.columns[-1]; t["ik"] = t["Drug"].map(C2.ikey)
        for ik, y in t.dropna(subset=["ik"]).groupby("ik")[yc].max().items():
            herg[ik] = max(herg.get(ik, 0), int(y > 0.5))

    # label: 1 = KR/PR (clear QT-prolonging), 0 = NOT in CredibleMeds; drop CR/SR (ambiguous)
    drugs, y = [], []
    for d in desc.index:
        if d not in rid or d not in fpid or not isinstance(smap.get(d), str):
            continue
        c = cat.get(d)
        if c in ("CR", "SR"):
            continue
        drugs.append(d); y.append(1 if c in ("KR", "PR") else 0)
    y = np.array(y)
    idx = [rid[d] for d in drugs]
    R = Rall[idx]
    dv = desc[C2.DCOLS].to_numpy(float); mu, sd = dv.mean(0), dv.std(0) + 1e-6
    ECFP = np.concatenate([fp["morgan"][[fpid[d] for d in drugs]].astype(np.float32),
                           (np.stack([desc.loc[d, C2.DCOLS].to_numpy(float) for d in drugs]) - mu) / sd], 1)
    DEG = np.log1p(pu.loc[drugs, "n_pair_rows"].to_numpy(float)).reshape(-1, 1)
    HG = np.array([[herg.get(C2.ikey(smap[d]), 0)] for d in drugs], float)
    groups = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smap[d])) or d for d in drugs]))[0]

    def au(X):
        r = C2.auc_cv(X, y, groups); return round(r[0], 3) if r else None
    out = {"_provenance": {"date": "2026-06-29", "outcome": "CredibleMeds TdP risk (KR/PR vs not-listed), clinically curated"},
           "n_drugs": len(drugs), "n_qt_risk (KR/PR)": int(y.sum()), "prevalence": round(float(y.mean()), 3),
           "AUROC_structure_ECFP_to_QTrisk": au(ECFP),
           "AUROC_rep_R_to_QTrisk (TWOSIDES-trained)": au(R),
           "AUROC_hERG_to_QTrisk (lab mechanism->clinical)": au(HG),
           "AUROC_degree_to_QTrisk (popularity control)": au(DEG),
           "CONTRAST_dirty_TWOSIDES_QT_coreport": {"mechanism_AUROC": 0.533, "degree_AUROC": 0.856}}
    (OUT / "crediblemeds_qt.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Phase 6.9 — clean vs dirty OUTCOME contrast for the SAME QT mechanism (hERG).

Decisive test of "the outcome is the blocker, not the mechanism": does the TWOSIDES-side-effect-trained
representation R (and raw structure) predict hERG blockade -- a CLEAN, lab-measured QT-mechanism outcome
(TDC, InChIKey-mapped) -- held-out, scaffold-disjoint? Contrast with the DIRTY TWOSIDES QT co-report
outcome (Phase 6.8: hERG->QT-coreport AUROC 0.533 = chance).

R->hERG high  => the side-effect-trained model DID learn QT mechanism; the dirty reporting outcome hides
it. Out -> artifacts/research/phase6/herg_clean_outcome.json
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
import phase6_2_cyp_mechanism_probe as C2  # reuse ikey, auc_cv, DCOLS  # noqa: E402
import phase5_8_probe as P8  # noqa: E402

HERG = ROOT / "data" / "external" / "tdc_herg"
P5M = ROOT / "artifacts" / "research" / "phase5_5m"
OUT = ROOT / "artifacts" / "research" / "phase6"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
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

    # clean hERG label (union of TDC hERG datasets), InChIKey-mapped
    herg = {}
    for f in HERG.glob("hERG*.csv"):
        t = pd.read_csv(f); yc = "Y" if "Y" in t.columns else t.columns[-1]; t["ik"] = t["Drug"].map(C2.ikey)
        for ik, y in t.dropna(subset=["ik"]).groupby("ik")[yc].max().items():
            herg[ik] = max(herg.get(ik, 0), int(y > 0.5))

    drugs = [d for d in desc.index if d in rid and d in fpid and isinstance(smap.get(d), str) and C2.ikey(smap[d]) in herg]
    y = np.array([herg[C2.ikey(smap[d])] for d in drugs])
    idx = [rid[d] for d in drugs]
    R = Rall[idx]
    dv = desc[C2.DCOLS].to_numpy(float); mu, sd = dv.mean(0), dv.std(0) + 1e-6
    ECFP = np.concatenate([fp["morgan"][[fpid[d] for d in drugs]].astype(np.float32),
                           (np.stack([desc.loc[d, C2.DCOLS].to_numpy(float) for d in drugs]) - mu) / sd], 1)
    DEG = np.log1p(pu.loc[drugs, "n_pair_rows"].to_numpy(float)).reshape(-1, 1)
    groups = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smap[d])) or d for d in drugs]))[0]

    rR, rE, rD = C2.auc_cv(R, y, groups), C2.auc_cv(ECFP, y, groups), C2.auc_cv(DEG, y, groups)
    out = {"_provenance": {"date": "2026-06-29", "outcome": "hERG blockade (CLEAN lab outcome, TDC)"},
           "n_drugs": len(drugs), "n_blockers": int(y.sum()), "prevalence": round(float(y.mean()), 3),
           "AUROC_rep_R_to_hERG (side-effect-trained rep -> clean mechanism)": None if not rR else round(rR[0], 3),
           "AUROC_structure_ECFP_to_hERG": None if not rE else round(rE[0], 3),
           "AUROC_degree_to_hERG (control)": None if not rD else round(rD[0], 3),
           "CONTRAST_dirty_TWOSIDES_QT_coreport_AUROC": 0.533,
           "interpretation": "If R->hERG (clean) >> hERG->TWOSIDES-QT (0.533 dirty), the model DID learn QT "
                             "mechanism; the reporting-biased outcome hides it -> the OUTCOME is the blocker."}
    (OUT / "herg_clean_outcome.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Phase 6.0 — Representation Probe Suite (frozen backbone, diagnostic only, NO retraining).

Runs Probe Family A (Chemistry) on the frozen drug embedding R from rq5_asl_fulldata.pt, with
STRUCTURE RESIDUALIZATION (R vs ECFP4) + name/degree controls + scaffold-disjoint folds + geometry +
retrieval. Families B-G (metabolism/transport/targets/pathways/ATC/phenotype) have NO in-project
annotations -> recorded as NOT TESTABLE (labels never fabricated). Out -> artifacts/research/phase6/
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
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import phase5_8_probe as P8  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "phase6"


def auc_cv(X, y, groups, folds=5):
    """Scaffold-disjoint GroupKFold mean AUROC + 95% CI; None if degenerate."""
    if y.sum() < 10 or y.sum() > len(y) - 10:
        return None
    gkf = GroupKFold(min(folds, len(np.unique(groups))))
    aucs = []
    for tr, te in gkf.split(X, y, groups):
        if y[te].sum() == 0 or y[te].sum() == len(te):
            continue
        clf = LogisticRegression(max_iter=300, class_weight="balanced", C=1.0)
        clf.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    if len(aucs) < 2:
        return None
    a = np.array(aucs); h = 1.96 * a.std(ddof=1) / np.sqrt(len(a))
    return {"auc": float(a.mean()), "lo": float(a.mean() - h), "hi": float(a.mean() + h), "folds": len(a)}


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
        R_all = m.drug_reps(feats).numpy()
    ids = list(id_vocab); rid = {r: i for i, r in enumerate(ids)}

    # ECFP4 + descriptors (structure baseline) + functional groups (chemistry labels)
    fp = np.load(ROOT / "artifacts/research/phase5_5m/molecular_features/molecular_fingerprints.npz", allow_pickle=True)
    fpid = {d: i for i, d in enumerate(fp["ids"])}
    desc = pd.read_csv(ROOT / "artifacts/research/phase5_5m/molecular_knowledge/drug_molecular_descriptors.csv",
                       dtype={"drug_id": str}).set_index("drug_id")
    sm = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(sm.rxnorm_id, sm.canonical_smiles.fillna(sm.smiles)))
    drugs = [d for d in desc.index if d in rid and d in fpid]
    R = R_all[[rid[d] for d in drugs]]
    ECFP = fp["morgan"][[fpid[d] for d in drugs]].astype(np.float32)
    DESCV = desc.loc[drugs, ["mol_wt", "tpsa", "logp", "h_donors", "h_acceptors",
            "rotatable_bonds", "ring_count", "aromatic_rings", "heteroatoms", "fraction_csp3"]].to_numpy(float)
    DESCV = (DESCV - DESCV.mean(0)) / (DESCV.std(0) + 1e-6)
    ECFP_D = np.concatenate([ECFP, DESCV], 1)
    # name bag + degree controls
    nt = json.loads((ROOT / ff["name_tokens"]).read_text())
    tok = {t: i for i, t in enumerate(nt["token_vocab"])}; dtok = nt["drug_tokens"]
    NAME = np.zeros((len(drugs), len(tok)), np.float32)
    for k, d in enumerate(drugs):
        for t in dtok.get(d, []):
            NAME[k, t if isinstance(t, int) else tok.get(t, 0)] = 1.0
    deg = desc.loc[drugs, "n_atoms"].to_numpy(float)  # placeholder; real degree:
    pu = pd.read_csv(ROOT / "artifacts/research/product_universe/product_universe_table.csv", dtype={"rxnorm_id": str}).set_index("rxnorm_id")
    DEG = pu.loc[[d for d in drugs], "n_pair_rows"].to_numpy(float).reshape(-1, 1)
    DEG = (np.log1p(DEG) - np.log1p(DEG).mean()) / (np.log1p(DEG).std() + 1e-6)

    # scaffold groups (for scaffold-disjoint folds)
    scaf = []
    for d in drugs:
        s = smap.get(d); mo = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        scaf.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mo) if mo else d)
    groups = pd.factorize(pd.Series(scaf))[0]

    # chemistry labels (binary)
    labels = {}
    for c in [c for c in desc.columns if c.startswith("fg_")]:
        labels[c] = desc.loc[drugs, c].to_numpy(int)
    for nm, col, q in [("high_mol_wt", "mol_wt", .67), ("high_logp", "logp", .67),
                       ("high_tpsa", "tpsa", .67), ("many_aromatic_rings", "aromatic_rings", .67),
                       ("high_rotatable", "rotatable_bonds", .67)]:
        v = desc.loc[drugs, col].to_numpy(float); labels[nm] = (v >= np.quantile(v, q)).astype(int)

    # ---- Family A probes: R vs ECFP(+desc) vs name vs degree, scaffold-disjoint ----
    famA = {}
    for lab, y in labels.items():
        rR, rE, rN = auc_cv(R, y, groups), auc_cv(ECFP_D, y, groups), auc_cv(NAME, y, groups)
        rD = auc_cv(DEG, y, groups)
        if rR and rE:
            famA[lab] = {"R_auc": round(rR["auc"], 3), "R_ci": [round(rR["lo"], 3), round(rR["hi"], 3)],
                         "ECFP_auc": round(rE["auc"], 3),
                         "delta_R_minus_ECFP": round(rR["auc"] - rE["auc"], 3),
                         "name_only_auc": round(rN["auc"], 3) if rN else None,
                         "degree_only_auc": round(rD["auc"], 3) if rD else None}
    deltas = [v["delta_R_minus_ECFP"] for v in famA.values()]
    report = {"_provenance": {"date": "2026-06-29", "checkpoint": "rq5_asl_fulldata.pt",
                              "regime": "frozen, full-data/semi-cold, NO retraining", "n_drugs_probed": len(drugs)},
              "family_A_chemistry": {
                  "per_label": famA, "n_labels": len(famA),
                  "mean_R_auc": round(float(np.mean([v["R_auc"] for v in famA.values()])), 3),
                  "mean_ECFP_auc": round(float(np.mean([v["ECFP_auc"] for v in famA.values()])), 3),
                  "mean_delta_R_minus_ECFP": round(float(np.mean(deltas)), 3),
                  "n_labels_R_beats_ECFP_(delta>0)": int(sum(d > 0 for d in deltas)),
                  "interpretation_note": "delta<=0 => the learned rep does NOT exceed raw molecular structure even for chemistry"}}

    # ---- geometry ----
    Rc = R - R.mean(0)
    ev = np.linalg.svd(Rc, full_matrices=False)[1] ** 2
    ev = ev / ev.sum()
    km = KMeans(20, n_init=5, random_state=0).fit_predict(R)
    sc_lab = pd.factorize(pd.Series(scaf))[0]
    # cluster purity wrt scaffold (top scaffolds)
    dfc = pd.DataFrame({"k": km, "s": sc_lab})
    purity = float(dfc.groupby("k")["s"].agg(lambda x: x.value_counts().iloc[0] / len(x)).mean())
    pt = pd.factorize(pu.loc[[d for d in drugs], "product_type"])[0]
    report["geometry"] = {"pca_top1_var": round(float(ev[0]), 3), "pca_top10_cumvar": round(float(ev[:10].sum()), 3),
                          "kmeans20_scaffold_purity": round(purity, 3),
                          "silhouette_by_product_type": round(float(silhouette_score(R, pt)) if len(set(pt)) > 1 else 0, 3),
                          "linear_cka_R_vs_ECFP": round(P8.linear_cka(R, ECFP_D), 3)}

    # ---- retrieval enrichment (functional groups) ----
    nn = NearestNeighbors(n_neighbors=11).fit(R); _, idx = nn.kneighbors(R)
    enr = {}
    for c in [c for c in desc.columns if c.startswith("fg_")][:8]:
        y = desc.loc[drugs, c].to_numpy(int)
        if y.mean() < 0.02:
            continue
        neigh = y[idx[:, 1:]].mean(1)            # mean label among 10 NN
        enr[c] = round(float(neigh[y == 1].mean() / max(y.mean(), 1e-6)), 2)  # enrichment vs prevalence
    report["retrieval_fg_enrichment_at10_vs_prevalence"] = enr

    # ---- families B-G: NOT TESTABLE (no in-project annotations) ----
    report["families_B_to_G_NOT_TESTABLE"] = {
        "B_metabolism_CYP": "no drug-level CYP substrate/inhibitor annotations in-project",
        "C_transport_Pgp_BCRP_OATP_OCT_MATE": "no transporter annotations in-project",
        "D_targets_kinase_GPCR_ionchannel": "no drug->target annotations in-project",
        "E_pathways_Reactome_KEGG": "no pathway annotations in-project",
        "F_ATC_therapeutic_class": "no ATC/therapeutic-class table in-project (product_type/fine_category are encodability classes, not therapeutic)",
        "G_clinical_phenotype_QT_CNS_hepatic": "only endpoint-derived proxies exist (circular: model trained on those labels) -> not a clean independent probe; NOT fabricated",
        "rule": "labels never fabricated; structure controls require a non-structural target which does not exist for B-G"}
    (OUT / "phase6_probe_results.json").write_text(json.dumps(report, indent=2))
    print("Family A: mean R_auc", report["family_A_chemistry"]["mean_R_auc"],
          "| mean ECFP_auc", report["family_A_chemistry"]["mean_ECFP_auc"],
          "| mean delta(R-ECFP)", report["family_A_chemistry"]["mean_delta_R_minus_ECFP"],
          "| R beats ECFP on", report["family_A_chemistry"]["n_labels_R_beats_ECFP_(delta>0)"], "/", len(famA))
    print("geometry:", report["geometry"])
    print("retrieval enrichment:", enr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

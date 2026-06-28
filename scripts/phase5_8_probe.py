#!/usr/bin/env python
"""Phase 5.8 — representation probing of an ALREADY-TRAINED checkpoint (NO retraining, NO optimization).

Anchor checkpoint: artifacts/checkpoints/rq5_asl_fulldata.pt (trained ASL MultiModalDrugModel,
full-data / SEEN-drug / semi-cold regime). Extracts the embedding atlas and runs DIAGNOSTIC probes:
  - chemistry positive-controls (functional groups, Murcko scaffold) — NON-input properties, held-out CV
  - product_type TRIVIAL control (it IS a model input)
  - serious-rare discriminability: fresh probe on the rep vs the model's OWN head vs floor
  - pair-vs-drug information; ablation-arm CKA (modality contribution)

Bounds (loud): this is NOT the strict-cold M3/M8/M9/MB1/MB2 (in-memory, never saved); serious-rare
probes here are TRANSDUCTIVE (drugs seen). No mechanism (enzyme/target) labels exist in-project, so
MECHANISM cannot be probed — only chemistry proxies. Out -> artifacts/research/phase5_8/
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel, build_drug_feature_tensors  # noqa

RQ5 = ROOT / "artifacts" / "research" / "rq5"
CK = ROOT / "artifacts" / "checkpoints"
OUT = ROOT / "artifacts" / "research" / "phase5_8"


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]
    m = MultiModalDrugModel(cfg["n_drugs"], cfg["n_tokens"], cfg["n_categories"], cfg["n_labels"],
                            graph_dim=cfg["graph_dim"], id_dim=cfg["id_dim"], name_dim=cfg["name_dim"],
                            cat_dim=cfg["cat_dim"], rep_dim=cfg["rep_dim"], hidden=cfg["hidden"],
                            use_graph=cfg["use_graph"], use_id=cfg["use_id"],
                            use_name=cfg["use_name"], use_cat=cfg["use_cat"])
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m, ck


def cv_probe(X, y, knn=False):
    """Held-out 5-fold balanced-accuracy + AUPRC for a binary label; chance = prevalence."""
    if y.sum() < 5 or y.sum() > len(y) - 5:
        return None
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    accs, aps = [], []
    for tr, te in skf.split(X, y):
        clf = (KNeighborsClassifier(15) if knn else
               LogisticRegression(max_iter=300, C=1.0, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        accs.append(balanced_accuracy_score(y[te], p > 0.5)); aps.append(average_precision_score(y[te], p))
    return {"bal_acc": float(np.mean(accs)), "ap": float(np.mean(aps)), "prevalence": float(y.mean())}


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float((np.linalg.norm(X.T @ Y) ** 2) / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    m, ck = load_model(CK / "rq5_asl_fulldata.pt")
    ff = ck["feature_files"]
    idv = pd.read_csv(ROOT / ff["id_vocab"], dtype={"rxnorm_id": str})
    id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep = pd.read_csv(ROOT / ff["representation_map"], dtype={"rxnorm_id": str})
    feats, row_of, _, _ = build_drug_feature_tensors(rep, id_vocab, ROOT / ff["name_tokens"],
                                                     ROOT / ff["graph_emb_npz"], ff["categories"], dev)
    with torch.no_grad():
        drug_reps = m.drug_reps(feats).numpy()            # (1916, 128) ATLAS: final drug embeddings
    ids = list(id_vocab)
    rid_row = {r: i for i, r in enumerate(ids)}
    report = {"_provenance": {"date": "2026-06-28", "checkpoint": "rq5_asl_fulldata.pt",
                              "regime": "full-data / SEEN-drug / semi-cold (NOT strict-cold failure models)"},
              "atlas": {"drug_reps": list(drug_reps.shape), "id_emb": list(m.id_emb.weight.shape),
                        "rep_dim": 128, "pair_rep_dim": 512}}

    # ---- chemistry probes (POSITIVE CONTROL; non-input properties) ----
    desc = pd.read_csv(ROOT / "artifacts/research/phase5_5m/molecular_knowledge/drug_molecular_descriptors.csv",
                       dtype={"drug_id": str})
    fg_cols = [c for c in desc.columns if c.startswith("fg_")]
    sm = pd.read_csv(ROOT / "data/drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(sm.rxnorm_id, sm.canonical_smiles.fillna(sm.smiles)))
    rows = [r for r in desc.drug_id if r in rid_row]
    Xc = drug_reps[[rid_row[r] for r in rows]]
    fg = {}
    for c in fg_cols:
        y = desc.set_index("drug_id").loc[rows, c].to_numpy().astype(int)
        r = cv_probe(Xc, y)
        if r:
            fg[c] = r
    report["chemistry_positive_control"] = {
        "note": "NON-input chemistry; success = methodology works, NOT mechanism evidence (chemistry!=mechanism, Phase 5.5M)",
        "functional_groups_mean_bal_acc": round(float(np.mean([v["bal_acc"] for v in fg.values()])), 3),
        "functional_groups_mean_ap_over_prevalence": round(float(np.mean(
            [v["ap"] / max(v["prevalence"], 1e-6) for v in fg.values()])), 2),
        "n_fg_tested": len(fg), "per_fg": {k: round(v["bal_acc"], 3) for k, v in fg.items()}}

    # Murcko scaffold kNN purity (non-input)
    scaf = {}
    for r in rows:
        s = smap.get(r)
        if isinstance(s, str):
            mo = Chem.MolFromSmiles(s)
            if mo:
                scaf[r] = MurckoScaffold.MurckoScaffoldSmiles(mol=mo)
    sc_rows = [r for r in rows if r in scaf]
    sc_lab = pd.Series({r: scaf[r] for r in sc_rows})
    keep = sc_lab.value_counts()[lambda x: x >= 5].index
    sc_rows = [r for r in sc_rows if sc_lab[r] in keep]
    if len(sc_rows) > 30:
        Xs = drug_reps[[rid_row[r] for r in sc_rows]]
        yl = pd.factorize(sc_lab[sc_rows])[0]
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=2).fit(Xs); _, idx = nn.kneighbors(Xs)
        purity = float(np.mean(yl[idx[:, 1]] == yl))
        chance = float((pd.Series(yl).value_counts(normalize=True) ** 2).sum())
        report["chemistry_positive_control"]["scaffold_1nn_purity"] = round(purity, 3)
        report["chemistry_positive_control"]["scaffold_chance"] = round(chance, 3)
        report["chemistry_positive_control"]["n_scaffold_drugs"] = len(sc_rows)

    # product_type TRIVIAL control (it IS a model input)
    pu = pd.read_csv(ROOT / "artifacts/research/product_universe/product_universe_table.csv", dtype={"rxnorm_id": str})
    pt = pu.set_index("rxnorm_id")["product_type"]
    pr = [r for r in ids if r in pt.index]
    yp = pd.factorize(pt[pr])[0]
    Xp = drug_reps[[rid_row[r] for r in pr]]
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(Xp); _, idx = nn.kneighbors(Xp)
    report["product_type_TRIVIAL_control"] = {
        "note": "product_type IS a model input (use_cat) -> high purity is trivial, NOT evidence of encoding",
        "1nn_purity": round(float(np.mean(yp[idx[:, 1]] == yp)), 3)}

    # ---- serious-rare discriminability: fresh probe vs model HEAD vs floor (TRANSDUCTIVE) ----
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    li = pd.read_csv(ROOT / "artifacts/research/layers/layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    sev = np.isin(li["severity_heuristic"].to_numpy(), ["serious", "severe", "fatal"])
    band = li["frequency_band"].to_numpy()
    sr_mask = np.isin(band, ["rare", "extreme"]) & sev
    common_mask = band == "common"
    d1 = pairs.ID1.map(rid_row).to_numpy(); d2 = pairs.ID2.map(rid_row).to_numpy()
    # subsample pairs for tractable probing
    rng = np.random.default_rng(0)
    samp = rng.choice(len(pairs), size=min(40000, len(pairs)), replace=False)
    tr_s, te_s = samp[:len(samp) * 7 // 10], samp[len(samp) * 7 // 10:]
    R = drug_reps
    def prep(idx):
        r1, r2 = R[d1[idx]], R[d2[idx]]
        return np.concatenate([r1, r2, np.abs(r1 - r2), r1 * r2], 1).astype(np.float32)
    Xtr, Xte = prep(tr_s), prep(te_s)
    with torch.no_grad():
        def head_pred(idx):
            o = []
            for i in range(0, len(idx), 8192):
                j = idx[i:i + 8192]
                o.append(torch.sigmoid(m(feats, torch.tensor(d1[j]), torch.tensor(d2[j]))).numpy())
            return np.concatenate(o)
        Hte = head_pred(te_s)
    Ytr, Yte = Y[tr_s].toarray(), Y[te_s].toarray()

    def view_compare(mask, name, cap=120):
        cols = np.where(mask & (Yte.sum(0) > 0) & (Ytr.sum(0) >= 5))[0]
        if len(cols) > cap:
            cols = rng.choice(cols, cap, replace=False)
        probe_ap, head_ap, floor = [], [], []
        for c in cols:
            if Yte[:, c].sum() == 0:
                continue
            clf = LogisticRegression(max_iter=200, class_weight="balanced")
            clf.fit(Xtr, Ytr[:, c]); p = clf.predict_proba(Xte)[:, 1]
            probe_ap.append(average_precision_score(Yte[:, c], p))
            head_ap.append(average_precision_score(Yte[:, c], Hte[:, c]))
            floor.append(Yte[:, c].mean())
        return {"n_labels": len(probe_ap), "fresh_probe_macro_ap": round(float(np.mean(probe_ap)), 5),
                "model_head_macro_ap": round(float(np.mean(head_ap)), 5),
                "floor_macro_ap": round(float(np.mean(floor)), 5)}
    report["serious_rare_discriminability_TRANSDUCTIVE"] = {
        "caveat": "drugs SEEN in training -> optimistic; cannot adjudicate strict-cold failure cause; "
                  "compares fresh probe on the rep vs the model's OWN head on the same labels/pairs",
        "serious_rare": view_compare(sr_mask, "serious_rare"),
        "common_control": view_compare(common_mask, "common")}

    # ---- pair vs drug (does interaction structure add info?) ----
    def concat_only(idx):
        r1, r2 = R[d1[idx]], R[d2[idx]]
        return np.concatenate([r1, r2], 1).astype(np.float32)
    cols = np.where(common_mask & (Yte.sum(0) > 0) & (Ytr.sum(0) >= 20))[0][:60]
    pair_ap, drug_ap = [], []
    Xtr2, Xte2 = concat_only(tr_s), concat_only(te_s)
    for c in cols:
        for Xt, Xe, store in ((Xtr, Xte, pair_ap), (Xtr2, Xte2, drug_ap)):
            clf = LogisticRegression(max_iter=150, class_weight="balanced"); clf.fit(Xt, Ytr[:, c])
            store.append(average_precision_score(Yte[:, c], clf.predict_proba(Xe)[:, 1]))
    report["pair_vs_drug"] = {"note": "pair rep = [r1,r2,|r1-r2|,r1*r2] vs drug-only [r1,r2]",
                              "pair_rep_macro_ap": round(float(np.mean(pair_ap)), 5),
                              "drug_only_macro_ap": round(float(np.mean(drug_ap)), 5),
                              "n_labels": len(cols)}

    # ---- ablation CKA (ONE bounded modality study) ----
    cka = {}
    for arm in "ABCDEFGHI":
        p = CK / f"model_ablate_{arm}.pt"
        if not p.exists():
            continue
        try:
            ma, cka_ck = load_model(p)
            with torch.no_grad():
                dr = ma.drug_reps(feats).numpy()
            cka[arm] = round(linear_cka(drug_reps, dr), 3)
        except Exception as e:
            cka[arm] = f"blocked: {type(e).__name__}"
    report["ablation_cka_vs_full"] = {"note": "linear CKA of ablation-arm drug reps vs full (modality contribution)",
                                      "cka": cka}

    (OUT / "probe_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "chemistry_positive_control"}, indent=2)[:2500])
    print("FG mean bal_acc:", report["chemistry_positive_control"]["functional_groups_mean_bal_acc"],
          "| scaffold purity:", report["chemistry_positive_control"].get("scaffold_1nn_purity"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

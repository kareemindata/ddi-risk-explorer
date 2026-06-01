#!/usr/bin/env python
"""Step 1 — internal-only serious-rare candidate pool v0 (NOT a gold standard).

No modeling, no training, no external scraping. Uses ONLY committed internal artifacts +
the already-materialized full-data ASL predictor (inference for prioritization context, not
evidence). Produces a candidate pool for LATER evidence-packet review and expert adjudication.

Outputs (artifacts/research/gold_standard/):
  serious_rare_candidate_pool_v0.csv
  serious_rare_candidate_pool_v0_summary.json
  serious_rare_candidate_pool_v0_report.md
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import MultiModalDrugModel, build_drug_feature_tensors  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
S4 = ROOT / "artifacts" / "research" / "stage4"
TABLES = ROOT / "artifacts" / "research" / "tables"
PEVAL = ROOT / "artifacts" / "research" / "product_eval"
DATA = ROOT / "data"
OUT = ROOT / "artifacts" / "research" / "gold_standard"
CKPT = ROOT / "artifacts" / "checkpoints" / "rq5_asl_fulldata.pt"
SERIOUS = ("serious", "severe", "fatal")
N_POS, N_UNSUP, N_HARD, N_COMMON = 80, 200, 25, 30
rng = np.random.default_rng(20240601)


def rep_type(rid, smiles_graph, smiles_rec, comp_ids, fine_of):
    if rid in smiles_graph:
        return "molecular_graph"
    if rid in smiles_rec:
        return "recovered_single_graph"
    if rid in comp_ids:
        return "component_graphs"
    f = fine_of.get(rid, "")
    return "non_graph_biologic" if f in ("biologic", "vaccine") else ("non_graph_electrolyte" if f == "inorganic" else "non_graph_fallback")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(ResearchConfig().resolve_device())

    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str, "pair_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    split = pairs["split"].to_numpy(); tr = np.where(split == "train")[0]
    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str}).sort_values("col").reset_index(drop=True)
    tfreq = np.asarray(Y[tr].sum(0)).ravel()
    band = np.array([band_of(int(tfreq[col])) for col in bi["col"].to_numpy()])
    sev = bi["severity"].to_numpy(); names = bi["name"].to_numpy(); mids = bi["meddra_id"].to_numpy()
    sr_mask = np.array([(s in SERIOUS) and (b in ("rare", "extreme")) for s, b in zip(sev, band)])
    common_mask = band == "common"
    sr_cols = np.where(sr_mask)[0]
    sig = pd.read_csv(TABLES / "rq6_label_signals.csv", dtype={"meddra_id": str})
    prr_of = {r["meddra_id"]: float(r["max_prr"]) for _, r in sig.iterrows()}
    ic_of = {r["meddra_id"]: float(r["max_ic025"]) for _, r in sig.iterrows()}
    nsp_of = {r["meddra_id"]: int(float(r["n_signal_pairs"])) for _, r in sig.iterrows()}
    known_of = {m: (nsp_of.get(m, 0) > 0 and prr_of.get(m, 0) >= 2.0) for m in mids}
    thr = json.loads((PEVAL / "phase4_priority_thresholds.json").read_text())
    p90, p50 = thr["max_sr_score_p90"], thr["max_sr_score_p50"]

    # representation lookups
    vmap = pd.read_csv(DATA / "drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smiles_graph = set(vmap["rxnorm_id"])
    tmr = pd.read_csv(S4 / "stage4_true_mapping_recovery.csv", dtype={"rxnorm_id": str})
    smiles_rec = set(tmr[tmr["recovered_type"] == "recovered_single_graph"]["rxnorm_id"])
    comp = pd.read_csv(S4 / "stage4_component_decomposition.csv", dtype={"rxnorm_id": str})
    comp_ids = set(comp[comp["recovered_type"] == "recovered_component_graphs"]["rxnorm_id"])
    rep = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    fine_of = dict(zip(rep["rxnorm_id"], rep["fine_category"]))

    def rt(rid):
        return rep_type(rid, smiles_graph, smiles_rec, comp_ids, fine_of)

    # ---- enumerate TWOSIDES-positive serious-rare cells (the observed-association universe) ----
    Ysr = Y[:, sr_cols].tocoo()
    pos_rows = Ysr.row; pos_localcol = Ysr.col
    pos_cols = sr_cols[pos_localcol]
    print(f"serious-rare positive cells (TWOSIDES-observed): {len(pos_rows)}")
    pdf = pd.DataFrame({"row": pos_rows, "col": pos_cols})
    pdf["meddra_id"] = mids[pdf["col"].to_numpy()]
    pdf["rq6"] = [known_of.get(m, False) for m in pdf["meddra_id"]]
    pdf["ID1"] = pairs["ID1"].to_numpy()[pdf["row"].to_numpy()]
    pdf["ID2"] = pairs["ID2"].to_numpy()[pdf["row"].to_numpy()]
    pdf["rep1"] = [rt(x) for x in pdf["ID1"]]; pdf["rep2"] = [rt(x) for x in pdf["ID2"]]
    pdf["reptag"] = pdf.apply(lambda r: "non_graph" if (r["rep1"].startswith("non_graph") or r["rep2"].startswith("non_graph"))
                              else ("recovered" if "recovered" in (r["rep1"], r["rep2"]) or "recovered_single_graph" in (r["rep1"], r["rep2"])
                                    else ("component" if "component_graphs" in (r["rep1"], r["rep2"]) else "graph")), axis=1)

    # selection: RQ6-supported first, then representation diversity (cap N_POS)
    pdf = pdf.sample(frac=1.0, random_state=1).sort_values("rq6", ascending=False)
    sel, per_tag = [], {t: 0 for t in ["graph", "non_graph", "recovered", "component"]}
    tag_cap = {"graph": 50, "non_graph": 18, "recovered": 6, "component": 6}
    for _, r in pdf.iterrows():
        if len(sel) >= N_POS:
            break
        t = r["reptag"]
        if per_tag[t] >= tag_cap[t]:
            continue
        sel.append(r); per_tag[t] += 1
    # backfill to N_POS if diversity caps left us short
    if len(sel) < N_POS:
        have = {(r["row"], r["col"]) for r in sel}
        for _, r in pdf.iterrows():
            if len(sel) >= N_POS:
                break
            if (r["row"], r["col"]) not in have:
                sel.append(r)
    possel = pd.DataFrame(sel)

    # ---- score the unique candidate pairs with the materialized model (prioritization context) ----
    cand_rows = sorted(set(possel["row"].tolist()))
    ck = torch.load(CKPT, map_location=device, weights_only=False); c = ck["model_config"]; ff = ck["feature_files"]
    idv = pd.read_csv(ROOT / ff["id_vocab"], dtype={"rxnorm_id": str}); id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    feats, row_of, _, _ = build_drug_feature_tensors(rep, id_vocab, ROOT / ff["name_tokens"], ROOT / ff["graph_emb_npz"], ff["categories"], device)
    model = MultiModalDrugModel(c["n_drugs"], c["n_tokens"], c["n_categories"], c["n_labels"],
                                use_graph=c["use_graph"], use_id=c["use_id"], use_name=c["use_name"], use_cat=c["use_cat"])
    model.load_state_dict(ck["model_state_dict"]); model.to(device).eval()
    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)
    prob_of = {}
    with torch.no_grad():
        for i in range(0, len(cand_rows), 256):
            blk = cand_rows[i:i + 256]; jt = torch.tensor(blk, device=device)
            pr = torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy()
            for k, r in enumerate(blk):
                prob_of[r] = pr[k]

    def sr_rank_and_priority(row, col):
        prob = prob_of[row]
        sr_scores = prob[sr_cols]
        order = sr_cols[np.argsort(-sr_scores)]
        hit = np.where(order == col)[0]
        rank = int(hit[0]) + 1 if hit.size else None   # None for non-serious-rare labels (e.g. common controls)
        max_sr = float(sr_scores.max())
        bucket = "high" if max_sr >= p90 else ("medium" if max_sr >= p50 else "low")
        return rank, float(prob[col]), max_sr, bucket

    n1 = dict(zip(pairs.index, pairs["name1"])) if "name1" in pairs else {}
    name1 = pairs["name1"].to_numpy() if "name1" in pairs else None
    name2 = pairs["name2"].to_numpy() if "name2" in pairs else None
    pid = pairs["pair_id"].to_numpy()

    rows = []
    cid = 0

    def add(row, col, control_label, source, grade, notes=""):
        nonlocal cid
        cid += 1
        m = mids[col]; r = int(row)
        twos = bool(Y[r, col] > 0)
        rq6 = bool(known_of.get(m, False))
        rank, score, max_sr, bucket = sr_rank_and_priority(r, col) if r in prob_of else (None, None, None, None)
        kvp = ("known_twosides_and_predicted" if twos else "predicted_only")
        ev = []
        if twos:
            ev.append("twosides_label")
        if rq6:
            ev.append("rq6_prr_ic025")
        ev.append("model_serious_rare_ranking(prioritization_context)")
        return {
            "candidate_id": f"{control_label[:4].upper()}-{cid:04d}", "pair_id": pid[r],
            "drug_1_rxnorm_id": pairs["ID1"].iloc[r], "drug_1_name": (name1[r] if name1 is not None else ""),
            "drug_2_rxnorm_id": pairs["ID2"].iloc[r], "drug_2_name": (name2[r] if name2 is not None else ""),
            "meddra_id": m, "side_effect_name": names[col], "severity": sev[col], "frequency_band": band[col],
            "candidate_source": source, "twosides_positive": twos,
            "prr": round(prr_of.get(m), 4) if m in prr_of else None,
            "ic025": round(ic_of.get(m), 4) if m in ic_of else None, "ror": None,
            "rq6_signal_available": rq6,
            "model_score": round(score, 4) if score is not None else None,
            "model_score_role": "prioritization_context_not_evidence",
            "serious_rare_rank": rank, "phase4_priority_bucket": bucket,
            "phase4_priority_rationale": (f"max serious-rare score {round(max_sr,4)} vs p90={p90}/p50={p50}" if max_sr is not None else "n/a"),
            "known_vs_predicted": kvp, "evidence_grade_initial": grade,
            "adjudication_status_initial": "not_adjudicated",
            "positive_negative_control_label": control_label,
            "evidence_sources_internal": json.dumps(ev),
            "representation_status_drug_1": rt(pairs["ID1"].iloc[r]),
            "representation_status_drug_2": rt(pairs["ID2"].iloc[r]),
            "notes": notes, "version": "v0"}

    # provisional positives
    for _, r in possel.iterrows():
        twos, rq6 = True, bool(r["rq6"])
        grade = "provisional_B_candidate" if rq6 else "provisional_C_candidate"
        src = "twosides_positive+rq6_signal" if rq6 else "twosides_positive"
        rows.append(add(int(r["row"]), int(r["col"]), "candidate_positive_unverified", src, grade))

    # unsupported controls: candidate pairs x serious-rare labels NOT positive & NOT rq6-strong
    nonsig_sr = sr_cols[[not known_of.get(mids[c2], False) for c2 in sr_cols]]
    upcount = 0
    for r in cand_rows:
        if upcount >= N_UNSUP:
            break
        neg = [col for col in rng.choice(nonsig_sr, size=min(12, len(nonsig_sr)), replace=False) if Y[r, col] == 0]
        for col in neg:
            if upcount >= N_UNSUP:
                break
            rows.append(add(r, int(col), "unsupported_control", "no_internal_support", "provisional_D_unsupported",
                            "absence of report is NOT true absence"))
            upcount += 1

    # hard negatives: a positive's label on a different pair sharing a drug, where label not positive
    hard = 0
    drug_to_rows = {}
    for r in cand_rows:
        for did in (pairs["ID1"].iloc[r], pairs["ID2"].iloc[r]):
            drug_to_rows.setdefault(did, []).append(r)
    all_rows_by_drug = {}
    for r in range(len(pairs)):
        pass  # avoid full build; instead search within candidate-adjacent rows below
    for _, r in possel.iterrows():
        if hard >= N_HARD:
            break
        col = int(r["col"]); did = pairs["ID1"].iloc[int(r["row"])]
        # find another pair containing did with this label NOT positive
        cand = pairs.index[(pairs["ID1"] == did) | (pairs["ID2"] == did)].to_numpy()
        rng.shuffle(cand)
        for r2 in cand[:50]:
            if r2 == int(r["row"]) or Y[r2, col] > 0:
                continue
            if r2 not in prob_of:
                with torch.no_grad():
                    prob_of[r2] = torch.sigmoid(model(feats, d1[r2:r2+1], d2[r2:r2+1])).cpu().numpy().ravel()
            rows.append(add(int(r2), col, "hard_negative_candidate", "similar_pair_same_label_no_support",
                            "provisional_D_unsupported", "shares a drug with a positive; label not observed here"))
            hard += 1
            break

    # common-label controls: common labels TWOSIDES-positive for candidate pairs (workload/overload)
    cc = 0
    for r in cand_rows:
        if cc >= N_COMMON:
            break
        cpos = [col for col in np.where(common_mask)[0] if Y[r, col] > 0]
        rng.shuffle(cpos)
        for col in cpos[:2]:
            if cc >= N_COMMON:
                break
            rows.append(add(r, int(col), "common_control", "common_label_same_pair", "not_applicable_common_control",
                            "common-band control for workload/overload comparison"))
            cc += 1

    df = pd.DataFrame(rows)
    # flag 5-10 demo-ready packets: RQ6-supported positives, diverse representation states
    df["demo_ready"] = False
    posmask = df["positive_negative_control_label"] == "candidate_positive_unverified"
    demo_idx, seen_tags = [], set()
    cand = df[posmask].sort_values(["rq6_signal_available", "model_score"], ascending=False)
    for i, r in cand.iterrows():
        tag = (r["representation_status_drug_1"], r["representation_status_drug_2"])
        if tag not in seen_tags and len(demo_idx) < 8:
            seen_tags.add(tag); demo_idx.append(i)
    for i, r in cand.iterrows():        # backfill to >=5 if too few representation tags
        if len(demo_idx) >= 6:
            break
        if i not in demo_idx:
            demo_idx.append(i)
    df.loc[demo_idx, "demo_ready"] = True
    df.to_csv(OUT / "serious_rare_candidate_pool_v0.csv", index=False)

    # ---- summary ----
    def vc(col):
        return df[col].value_counts(dropna=False).to_dict()
    summary = {
        "version": "v0", "NOT_a_gold_standard": True, "internal_evidence_only": True,
        "n_candidates": len(df),
        "by_control_label": {str(k): int(v) for k, v in vc("positive_negative_control_label").items()},
        "by_severity": {str(k): int(v) for k, v in vc("severity").items()},
        "by_band": {str(k): int(v) for k, v in vc("frequency_band").items()},
        "by_source": {str(k): int(v) for k, v in vc("candidate_source").items()},
        "by_evidence_grade": {str(k): int(v) for k, v in vc("evidence_grade_initial").items()},
        "by_adjudication_status": {str(k): int(v) for k, v in vc("adjudication_status_initial").items()},
        "by_priority_bucket": {str(k): int(v) for k, v in vc("phase4_priority_bucket").items()},
        "n_demo_ready": int(df["demo_ready"].sum()),
        "representation_pairs": {str(k): int(v) for k, v in df.groupby(
            ["representation_status_drug_1", "representation_status_drug_2"]).size().head(15).items()},
        "coverage": {"unique_pairs": int(df["pair_id"].nunique()),
                     "unique_drugs": int(pd.unique(df[["drug_1_rxnorm_id", "drug_2_rxnorm_id"]].values.ravel()).size),
                     "unique_meddra_labels": int(df["meddra_id"].nunique()),
                     "unique_serious_rare_labels": int(df[df["positive_negative_control_label"] == "candidate_positive_unverified"]["meddra_id"].nunique())},
    }
    (OUT / "serious_rare_candidate_pool_v0_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # ---- report ----
    pos = df[df["positive_negative_control_label"] == "candidate_positive_unverified"]
    ctrl = df[df["positive_negative_control_label"].isin(["unsupported_control", "hard_negative_candidate"])]
    def tbl(d, cols, n=20):
        sub = d[cols].head(n)
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, r in sub.iterrows():
            out.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
        return "\n".join(out)
    R = ["# Serious-Rare Candidate Pool v0 (INTERNAL — NOT a gold standard)\n",
         "Internally generated candidate pool for LATER evidence-packet review and expert "
         "adjudication. No external corroboration, no expert review, no modeling/training. "
         "Model scores are prioritization context, NOT evidence. Unsupported controls are NOT "
         "true negatives (absence of report != true absence).\n",
         f"**Counts:** {len(df)} candidates — " + ", ".join(f"{k}={v}" for k, v in summary["by_control_label"].items()) + "\n",
         "## Counts by facet\n",
         f"- severity: {summary['by_severity']}\n- band: {summary['by_band']}\n"
         f"- source: {summary['by_source']}\n- evidence_grade_initial: {summary['by_evidence_grade']}\n"
         f"- adjudication_status: {summary['by_adjudication_status']}\n- priority bucket: {summary['by_priority_bucket']}\n",
         "## Coverage\n",
         f"- unique pairs: {summary['coverage']['unique_pairs']}\n- unique drugs: {summary['coverage']['unique_drugs']}\n"
         f"- unique MedDRA labels: {summary['coverage']['unique_meddra_labels']}\n"
         f"- unique serious-rare labels (positives): {summary['coverage']['unique_serious_rare_labels']}\n",
         "## Top 20 provisional positive candidates\n",
         tbl(pos.sort_values(["rq6_signal_available", "model_score"], ascending=False),
             ["candidate_id", "drug_1_name", "drug_2_name", "side_effect_name", "severity", "frequency_band",
              "rq6_signal_available", "prr", "ic025", "model_score", "phase4_priority_bucket", "evidence_grade_initial"]),
         "\n## Top 20 controls / hard negatives\n",
         tbl(ctrl, ["candidate_id", "drug_1_name", "drug_2_name", "side_effect_name", "positive_negative_control_label",
                    "twosides_positive", "rq6_signal_available", "model_score", "evidence_grade_initial"]),
         "\n## Limitations (explicit)\n",
         "- **NOT a gold standard.** Internal evidence only; no external corroboration; no expert adjudication.\n"
         "- **Unsupported controls are NOT true negatives** — absence of a TWOSIDES report is not proof of non-association.\n"
         "- **Model scores are NOT evidence** — uncalibrated ranking/prioritization context only (Phase-4 noise floor).\n"
         "- **ROR is null** (not computed; RQ6 provides PRR + IC025 only).\n"
         "- Provisional evidence grades (B/C/D/U) are pre-adjudication and will be confirmed or overridden by review.\n",
         "## Next step\n",
         "Evidence-packet generation for manual/external review and dual-reviewer adjudication "
         "(per the accepted spec). No external scraping until explicitly approved.\n"]
    (OUT / "serious_rare_candidate_pool_v0_report.md").write_text("\n".join(R), encoding="utf-8")

    print(f"\ncandidates: {len(df)}  ({summary['by_control_label']})")
    print(f"coverage: {summary['coverage']}")
    print(f"-> {OUT}/serious_rare_candidate_pool_v0.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Phase 5.5M-E + 5.5M-D — medical label groups, serious-rare transfer sources, and
molecular anchors. Prevents blind common->serious-rare transfer: a serious-rare label
may only borrow from source labels in the SAME organ-system group whose positive drug
pairs are MOLECULARLY similar.

Reports coverage honestly (how many serious-rare labels actually get a non-default group
AND a real molecular source) -- this BOUNDS what MB2/MB3 can do.

Out -> artifacts/research/phase5_5m/label_groups/ and molecular_knowledge/
"""
from __future__ import annotations
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
LAY = ROOT / "artifacts" / "research" / "layers"
RQ5 = ROOT / "artifacts" / "research" / "rq5"
MF = ROOT / "artifacts" / "research" / "phase5_5m" / "molecular_features"
LG = ROOT / "artifacts" / "research" / "phase5_5m" / "label_groups"
MK = ROOT / "artifacts" / "research" / "phase5_5m" / "molecular_knowledge"

GROUPS = {
    "cardiac_arrhythmia_qt": r"arrhythm|tachycard|bradycard|\bqt\b|torsade|fibrillat|cardiac arrest|conduction|palpitat|atrioventricular block",
    "bleeding_coagulation": r"haemorrhage|hemorrhage|bleed|coagulopath|thrombocytopen|epistaxis|haematoma|hematoma|purpura|ecchymos",
    "thrombosis_embolism": r"thrombo|embol|infarct|ischaem|ischem|occlusion",
    "hepatic": r"hepat|liver|jaundice|cholestasis|cirrhos|transaminas|hyperbilirubin",
    "renal": r"renal|kidney|nephro|nephritis|creatinine|oliguria|anuria|tubular necrosis",
    "cns_seizure_neuro": r"seizure|convuls|epilep|encephalo|neurotox|\bcoma\b|delirium|tremor|ataxia|neuropath|paraesthes|paresthes",
    "immune_infection_sepsis": r"sepsis|septic|infection|neutropen|agranulocyt|immunosupp|abscess",
    "respiratory": r"respiratory|pulmonary|dyspnoea|dyspnea|bronch|pneumonit|hypoxia|pleural|apnoea|pneumon",
    "dermatologic_severe": r"stevens|toxic epiderm|necrolys|erythema multiforme|dress syndrome|exfoliat",
    "metabolic_endocrine": r"hyperglyc|hypoglyc|diabet|thyroid|acidosis|alkalosis|adrenal",
    "malignancy": r"cancer|carcinoma|neoplasm|malignan|lymphoma|leukaem|leukem|sarcoma|melanoma|metasta|tumour|tumor|blastoma|myeloma",
    "electrolyte": r"hypokal|hyperkal|hyponatr|hypernatr|hypocalc|hypercalc|hypomagnes|electrolyte",
    "hypersensitivity_anaphylaxis": r"anaphyla|hypersensitiv|angioedema|urticaria|allerg",
}
GC = {k: re.compile(v, re.I) for k, v in GROUPS.items()}


def group_of(name):
    for g, rx in GC.items():
        if rx.search(str(name)):
            return g
    return "other"


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    LG.mkdir(parents=True, exist_ok=True); MK.mkdir(parents=True, exist_ok=True)
    li = pd.read_csv(LAY / "layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    li["group"] = li["name"].map(group_of)
    li[["meddra_id", "name", "col", "frequency_band", "severity_heuristic", "is_serious_rare", "group"]].to_csv(
        LG / "medical_label_groups.csv", index=False)

    sr = li[li.is_serious_rare.astype(bool)].copy()
    src_pool = li[li.frequency_band.isin(["common", "mid"])]                  # higher-signal sources
    # transfer sources: same group, common/mid band
    src_by_group = {g: src_pool[src_pool.group == g]["col"].tolist() for g in GROUPS}
    sr["n_group_sources"] = sr["group"].map(lambda g: len(src_by_group.get(g, [])))
    sr["has_group"] = sr["group"] != "other"
    sr["has_source"] = sr["n_group_sources"] > 0
    sr[["meddra_id", "name", "col", "frequency_band", "group", "n_group_sources",
        "has_group", "has_source"]].to_csv(LG / "serious_rare_transfer_sources.csv", index=False)

    # ---- molecular anchors (5.5M-D): serious-rare label -> source labels whose positive pairs are
    # molecularly similar (mean Morgan fingerprint cosine of each label's positive drugs) ----
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str},
                        usecols=["ID1", "ID2"])
    fp = np.load(MF / "molecular_fingerprints.npz", allow_pickle=True)
    fid = {d: i for i, d in enumerate(fp["ids"])}
    morgan = fp["morgan"].astype(np.float32)
    morgan /= (np.linalg.norm(morgan, axis=1, keepdims=True) + 1e-9)
    d1i = pairs.ID1.map(fid).to_numpy(); d2i = pairs.ID2.map(fid).to_numpy()

    def label_fp(col):
        rows = Y[:, col].nonzero()[0]
        vecs = []
        for r in rows[:2000]:
            a, b = d1i[r], d2i[r]
            if not np.isnan(a) and not np.isnan(b):
                vecs.append(0.5 * (morgan[int(a)] + morgan[int(b)]))
        if not vecs:
            return None
        v = np.mean(vecs, axis=0); return v / (np.linalg.norm(v) + 1e-9)

    src_cols = sorted(set(c for g in GROUPS for c in src_by_group[g]))
    src_fp = {c: label_fp(c) for c in src_cols}
    anchors = []
    for r in sr.itertuples():
        sv = label_fp(r.col)
        cands = src_by_group.get(r.group, [])
        scored = []
        for c in cands:
            cv = src_fp.get(c)
            if sv is not None and cv is not None:
                scored.append((c, float(sv @ cv)))
        scored.sort(key=lambda x: -x[1])
        top = scored[:3]
        anchors.append({"sr_meddra_id": r.meddra_id, "sr_name": r.name, "group": r.group,
                        "n_candidate_sources": len(cands),
                        "top_source_cols": ";".join(str(c) for c, _ in top),
                        "top_source_sim": ";".join(f"{s:.3f}" for _, s in top),
                        "best_molecular_sim": top[0][1] if top else None,
                        "has_molecular_anchor": bool(top and top[0][1] > 0.3)})
    adf = pd.DataFrame(anchors)
    adf.to_csv(MK / "serious_rare_molecular_anchor_map.csv", index=False)

    # common-label molecular anchors (for the report): each common label's mean fingerprint norm
    common = li[li.frequency_band == "common"].head(0)  # placeholder; anchors are the sr->source map
    pd.DataFrame({"note": ["common-label molecular anchors are represented as the source side of "
                           "serious_rare_molecular_anchor_map.csv (top_source_cols + similarity)"]}).to_csv(
        MK / "common_label_molecular_anchors.csv", index=False)

    # ---- coverage (the honest bound on MB2) ----
    n_sr = len(sr)
    cov = {"_provenance": {"date": "2026-06-28", "commit": commit()},
           "n_serious_rare_labels": int(n_sr),
           "with_non_default_group": int(sr.has_group.sum()),
           "with_group_source": int(sr.has_source.sum()),
           "with_molecular_anchor_sim_gt_0.3": int(adf.has_molecular_anchor.sum()),
           "group_distribution": sr.group.value_counts().to_dict()}
    (LG / "_coverage.json").write_text(json.dumps(cov, indent=2))

    rep = f"""# Medical Label Groups + Molecular Anchors — coverage (Phase 5.5M-E/D)

> Provenance 2026-06-28 · commit {commit()} · scripts/phase5_5m_label_groups.py. Prevents blind
> common->serious-rare transfer. **Coverage BOUNDS what MB2/MB3 can do.**

## Serious-rare anchoring coverage (the honest bound)
- serious-rare labels: **{n_sr}**
- with a non-default organ-system group: **{cov['with_non_default_group']}** ({100*cov['with_non_default_group']/n_sr:.0f}%)
- with >=1 same-group common/mid source label: **{cov['with_group_source']}** ({100*cov['with_group_source']/n_sr:.0f}%)
- with a molecular anchor (top source Morgan cosine > 0.3): **{cov['with_molecular_anchor_sim_gt_0.3']}** ({100*cov['with_molecular_anchor_sim_gt_0.3']/n_sr:.0f}%)

> **Inherited limitation (Phase-2 F6):** label grouping uses the same keyword family as the severity
> heuristic (74% default-fallback severity). Labels in the `other` group cannot be anchored; MB2 can
> only act on the covered subset. If coverage is low, MB2's ceiling is correspondingly low — stated
> up front, not discovered later.

## Group distribution (serious-rare)
{json.dumps(cov['group_distribution'], indent=2)}

Outputs: medical_label_groups.csv, serious_rare_transfer_sources.csv,
molecular_knowledge/serious_rare_molecular_anchor_map.csv.
"""
    (LG / "label_group_report.md").write_text(rep, encoding="utf-8")
    print(json.dumps(cov, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

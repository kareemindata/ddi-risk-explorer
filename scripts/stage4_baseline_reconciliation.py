#!/usr/bin/env python
"""Stage 4 — Baseline Representation Reconciliation Audit (NO network, NO training).

Reconciles the 417 non-graph TWOSIDES drugs against the 295 failure-file drugs so
the Stage-4 recovery pipeline starts from reconciled *baseline states*, not the raw
417 count. The 417 are NOT all mapping failures:

  417 non-graph = 178 true mapping failures (no SMILES, in failures file)
                + 239 deliberately graph-excluded by scientific class:
                      58 inorganic/electrolyte (have ion SMILES, set aside)
                      62 combination / product-level concepts
                     119 biologic / peptide / vaccine

Per-drug `baseline_state` (exactly one of five):
  1 true_mapping_failure              no usable SMILES/graph; in failures file (improvable)
  2 resolved_but_graph_excluded       has SMILES, absent from failures, graph excluded by
                                       a scientific class decision (inorganic/electrolyte)
  3 component_or_product_level_concept combination / mixture / multi-ingredient product
  4 biologic_or_peptide_or_vaccine    not suitable for an ordinary small-molecule graph
  5 already_graph_usable              has a valid molecular graph; NOT a recovery target

Outputs (artifacts/research/stage4/):
  stage4_baseline_reconciliation.csv        one row per drug (11+ columns)
  stage4_recon_table1_states.csv            state | n_drugs | n_pairs | n_assoc | examples
  stage4_recon_table2_failures_xtab.csv     encodability_class x in/not-in failures file
  stage4_recon_table3_recoverability.csv    per-category recoverability analysis
  stage4_baseline_reconciliation.json       reconciliation summary + hard assertions
  stage4_baseline_reconciliation.md         thesis-facing audit report

Run: python scripts/stage4_baseline_reconciliation.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RQ5 = ROOT / "artifacts" / "research" / "rq5"
S4 = ROOT / "artifacts" / "research" / "stage4"
DATA = ROOT / "data"

# fine_category -> the single reconciled baseline_state (by scientific class, per spec)
STATE_OF_FINE = {
    "small_molecule":          "already_graph_usable",
    "small_molecule_unmapped": "true_mapping_failure",
    "inorganic":               "resolved_but_graph_excluded",
    "combination":             "component_or_product_level_concept",
    "biologic":                "biologic_or_peptide_or_vaccine",
    "vaccine":                 "biologic_or_peptide_or_vaccine",
}
STATE_ORDER = ["already_graph_usable", "true_mapping_failure",
               "resolved_but_graph_excluded", "component_or_product_level_concept",
               "biologic_or_peptide_or_vaccine"]


def _df_to_md(df) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def _rdkit_valid(smiles: str):
    if not smiles or (isinstance(smiles, float) and np.isnan(smiles)):
        return None
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        return Chem.MolFromSmiles(str(smiles)) is not None
    except Exception:
        return False


def main() -> int:
    S4.mkdir(parents=True, exist_ok=True)
    rep = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    fails = pd.read_csv(DATA / "drug_resolution_failures.csv", dtype={"rxnorm_id": str})
    inval = pd.read_csv(DATA / "invalid_smiles.csv", dtype={"rxnorm_id": str})
    valid = pd.read_csv(DATA / "drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})

    fail_reason = dict(zip(fails["rxnorm_id"], fails["failure_reason"]))
    inval_smiles = dict(zip(inval["rxnorm_id"], inval["smiles"]))
    inval_reason = dict(zip(inval["rxnorm_id"], inval["reason"]))
    valid_smiles = dict(zip(valid["rxnorm_id"], valid["canonical_smiles"].fillna(valid["smiles"])))

    rows = []
    for _, r in rep.iterrows():
        rid = r["rxnorm_id"]; fine = r["fine_category"]; hg = bool(r["has_graph"])
        # current SMILES: prefer the validated/canonical graph SMILES, else the
        # set-aside invalid SMILES, else none.
        smi = valid_smiles.get(rid) or inval_smiles.get(rid) or ""
        smi = "" if (isinstance(smi, float) and np.isnan(smi)) else str(smi)
        has_smi = bool(smi)
        # rdkit_valid: validated graph drugs are valid by construction; invalid-file
        # drugs are re-checked honestly; no-SMILES drugs are None (not False=parse-fail).
        if hg:
            rdkit_valid = True
        elif has_smi:
            rdkit_valid = _rdkit_valid(smi)
        else:
            rdkit_valid = None
        rows.append({
            "rxnorm_id": rid, "name": r["name"], "n_pair_rows": int(r["n_pair_rows"]),
            "current_has_smiles": has_smi, "current_smiles": smi,
            "rdkit_valid": rdkit_valid, "has_graph": hg,
            "encodability_class": r["encodability_class"],
            "appears_in_failures_file": rid in fail_reason,
            "failure_reason": fail_reason.get(rid, ""),
            "representation_map_class": fine,
            "set_aside_reason": inval_reason.get(rid, ""),
            "baseline_state": STATE_OF_FINE.get(fine, "UNKNOWN"),
        })
    drec = pd.DataFrame(rows)
    drec.to_csv(S4 / "stage4_baseline_reconciliation.csv", index=False)

    # ---------- hard reconciliation assertions (no silent gap / mislabel) ----------
    assert (drec["baseline_state"] == "UNKNOWN").sum() == 0, "unmapped fine_category"
    st = drec.groupby("baseline_state").size().to_dict()
    n_total = len(drec)
    n_graph = int(drec["has_graph"].sum())
    assert st["already_graph_usable"] == n_graph
    assert n_total - n_graph == 417, f"non-graph != 417 ({n_total-n_graph})"
    # state-evidence consistency
    tmf = drec[drec["baseline_state"] == "true_mapping_failure"]
    assert tmf["appears_in_failures_file"].all() and not tmf["current_has_smiles"].any(), \
        "true_mapping_failure must be in failures file with no SMILES"
    rge = drec[drec["baseline_state"] == "resolved_but_graph_excluded"]
    assert rge["current_has_smiles"].all() and not rge["appears_in_failures_file"].any(), \
        "resolved_but_graph_excluded must have SMILES and be absent from failures file"
    # cross-check: 417 = 178 + 58 + 62 + 119
    assert st["true_mapping_failure"] == 178 and st["resolved_but_graph_excluded"] == 58 \
        and st["component_or_product_level_concept"] == 62 \
        and st["biologic_or_peptide_or_vaccine"] == 119

    # ---------- Table 1: per-state drug/pair/association footprint ----------
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                        dtype={"ID1": str, "ID2": str, "pair_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    assoc_per_pair = np.asarray(Y.sum(1)).ravel()          # associations (SE labels) per unique pair
    s1 = pairs["fine1"].map(STATE_OF_FINE); s2 = pairs["fine2"].map(STATE_OF_FINE)
    t1 = []
    for s in STATE_ORDER:
        sub = drec[drec["baseline_state"] == s]
        mask = ((s1 == s) | (s2 == s)).to_numpy()
        ex = ", ".join(sub.sort_values("n_pair_rows", ascending=False)["name"].head(4).tolist())
        t1.append({"baseline_state": s, "n_drugs": int(len(sub)),
                   "n_pairs_touched": int(mask.sum()),
                   "n_associations_touched": int(assoc_per_pair[mask].sum()),
                   "examples": ex})
    t1 = pd.DataFrame(t1); t1.to_csv(S4 / "stage4_recon_table1_states.csv", index=False)

    # ---------- Table 2: encodability_class x in/not-in failures file ----------
    x = drec.copy()
    x["in_failures"] = np.where(x["appears_in_failures_file"], "in_failures_file", "not_in_failures_file")
    t2 = (x.pivot_table(index="encodability_class", columns="in_failures",
                        values="rxnorm_id", aggfunc="count", fill_value=0)
          .reset_index())
    for c in ("in_failures_file", "not_in_failures_file"):
        if c not in t2:
            t2[c] = 0
    t2["total"] = t2["in_failures_file"] + t2["not_in_failures_file"]
    t2 = t2[["encodability_class", "in_failures_file", "not_in_failures_file", "total"]]
    t2.to_csv(S4 / "stage4_recon_table2_failures_xtab.csv", index=False)

    # ---------- Table 3: per-category recoverability analysis (authored) ----------
    t3 = pd.DataFrame([
        {"current_category": "already_graph_usable (small_molecule)",
         "scientifically_recoverable": "N/A (already usable)",
         "recovery_route": "none",
         "should_become_graph": "already a graph",
         "notes": "excluded from recovery; 1499 validated molecular graphs."},
        {"current_category": "true_mapping_failure (unmapped small molecule)",
         "scientifically_recoverable": "YES (likely name-mapping gap)",
         "recovery_route": "RxNav ingredient/precise-ingredient -> PubChem/UniChem/ChEMBL/DrugCentral SMILES -> RDKit validate",
         "should_become_graph": "YES (ordinary small molecules)",
         "notes": "highest-value lane: these are drug-like molecules we failed to map by name; improvable."},
        {"current_category": "resolved_but_graph_excluded (inorganic/electrolyte)",
         "scientifically_recoverable": "PARTIALLY (chemically representable, weak as a drug-like graph)",
         "recovery_route": "3-way compare: (a) ion/formula graph, (b) electrolyte category embedding, (c) current id/name/category fallback",
         "should_become_graph": "NOT as an ordinary drug-like molecule",
         "notes": "a single Na+/Cl-/K+ ion graph carries little structural signal; do NOT treat as ordinary molecules; decide by comparison, do not bake in."},
        {"current_category": "component_or_product_level_concept (combination)",
         "scientifically_recoverable": "YES (decomposable to ingredients)",
         "recovery_route": "RxNav SCD/SBD -> ingredient RxCUIs / DailyMed SPL -> per-ingredient SMILES -> COMPONENT graphs (a set, never one fused fake graph)",
         "should_become_graph": "PARTLY (multiset of ingredient graphs, not a single graph)",
         "notes": "represent as a bag of ingredient graphs + combination flag; preserves no-drop."},
        {"current_category": "biologic_or_peptide_or_vaccine",
         "scientifically_recoverable": "PARTIALLY (non-graph representation)",
         "recovery_route": "recover sequence (UniProt/peptide) / biologic category / mechanism-target; else biologic category + id/name embedding",
         "should_become_graph": "NO (do not force fake small-molecule graphs)",
         "notes": "vaccines especially -> antigen/category representation only; 119 drugs (99 biologic + 20 vaccine)."},
    ])
    t3.to_csv(S4 / "stage4_recon_table3_recoverability.csv", index=False)

    # ---------- JSON summary ----------
    recon = {
        "inventory_total": n_total, "graph": n_graph, "non_graph": n_total - n_graph,
        "non_graph_breakdown": {"true_mapping_failure": int(st["true_mapping_failure"]),
                                "resolved_but_graph_excluded": int(st["resolved_but_graph_excluded"]),
                                "component_or_product_level_concept": int(st["component_or_product_level_concept"]),
                                "biologic_or_peptide_or_vaccine": int(st["biologic_or_peptide_or_vaccine"])},
        "with_smiles": int(drec["current_has_smiles"].sum()),
        "no_smiles": int((~drec["current_has_smiles"]).sum()),
        "rdkit_valid_among_with_smiles": int((drec["rdkit_valid"] == True).sum()),  # noqa: E712
        "failures_file_count": int(drec["appears_in_failures_file"].sum()),
        "key_finding": ("417 non-graph != 295 failures. Only 178 (true_mapping_failure) are "
                        "improvable mapping failures; the other 239 are deliberately "
                        "graph-excluded by scientific class (58 inorganic, 62 combination, "
                        "119 biologic/vaccine) and must route to non-small-molecule-graph "
                        "representations."),
        "state_table": t1.to_dict("records"),
        "reconciles": True,
    }
    (S4 / "stage4_baseline_reconciliation.json").write_text(json.dumps(recon, indent=2, default=str))

    # ---------- Markdown report ----------
    md = ["# Stage 4 — Baseline Representation Reconciliation Audit\n",
          "Reconciles the 417 non-graph drugs against the 295 failure-file drugs. "
          "The 417 are NOT all mapping failures; recovery must start from reconciled "
          "baseline states, not the raw count.\n",
          f"**Inventory:** {n_total} drugs — {n_graph} already-graph-usable, "
          f"{n_total-n_graph} non-graph.\n",
          "**Non-graph reconciliation:** 178 true mapping failures (no SMILES, in "
          "failures file) + 239 deliberately graph-excluded by scientific class "
          "(58 inorganic/electrolyte with ion SMILES, 62 combination/product-level, "
          "119 biologic/peptide/vaccine).\n",
          "## Table 1 — Baseline states (drug / pair / association footprint)\n",
          _df_to_md(t1),
          "\n## Table 2 — Encodability class x failures-file membership\n",
          _df_to_md(t2),
          "\n## Table 3 — Per-category recoverability analysis\n",
          _df_to_md(t3),
          "\n## Key finding\n",
          "- **Do not treat all 417 as mapping failures.** Only **178** "
          "(`true_mapping_failure`) are improvable name-mapping gaps that should become "
          "single graphs.\n"
          "- **58** inorganic/electrolytes have ion SMILES but are graph-excluded by a "
          "scientific decision — evaluate via a 3-way comparison, do not force drug-like graphs.\n"
          "- **62** combinations are product-level concepts — decompose to component graphs, "
          "never one fused fake graph.\n"
          "- **119** biologics/peptides/vaccines route to sequence/category/target "
          "representations — never fake small-molecule graphs.\n"
          "- The Stage-4 recovery pipeline starts from these reconciled states.\n"]
    (S4 / "stage4_baseline_reconciliation.md").write_text("\n".join(md), encoding="utf-8")

    print("=" * 80)
    print(" STAGE 4 — BASELINE REPRESENTATION RECONCILIATION AUDIT (no network, no training)")
    print("=" * 80)
    print(f"  {n_total} drugs: {n_graph} graph-usable | {n_total-n_graph} non-graph")
    print(f"  non-graph 417 = 178 true_mapping_failure + 58 inorganic + 62 combination + 119 biologic/vaccine")
    print("\n[Table 1] baseline states\n" + t1.to_string(index=False))
    print("\n[Table 2] encodability x failures file\n" + t2.to_string(index=False))
    print(f"\n  with_smiles={recon['with_smiles']}  no_smiles={recon['no_smiles']}  "
          f"rdkit_valid(with smiles)={recon['rdkit_valid_among_with_smiles']}")
    print(f"  -> {S4}/stage4_baseline_reconciliation.{{csv,json,md}} + table1/2/3 csvs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

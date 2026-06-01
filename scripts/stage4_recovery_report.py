#!/usr/bin/env python
"""Stage 4 recovery report generator (reads committed artifacts; no training, no network).
Emits artifacts/research/stage4/stage4_recovery_report.md answering the four audit
questions, documenting the correction history + provenance, and stating the controlled
experiment proposal (NOT run)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S4 = ROOT / "artifacts" / "research" / "stage4"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main() -> int:
    t1 = pd.read_csv(S4 / "stage4_recovery_summary.csv")
    t2 = pd.read_csv(S4 / "stage4_pair_representation_coverage_before_after.csv")
    t3 = pd.read_csv(S4 / "stage4_association_impact.csv")
    t4 = pd.read_csv(S4 / "stage4_label_reachability_before_after.csv")
    t5 = pd.read_csv(S4 / "stage4_unresolved_after_recovery.csv")
    prov = json.loads((S4 / "stage4_recovery_provenance.json").read_text())

    def cell(state, col):
        r = t1[t1["baseline_state"] == state]
        return int(r[col].iloc[0]) if len(r) else 0
    sg = cell("true_mapping_failure", "recovered_single_graph")
    cg = cell("component_or_product_level_concept", "recovered_component_graphs")
    r4 = t4.iloc[0]
    both_b = int(t2[t2.pair_representation_type == "both_graph"]["before_pairs"].iloc[0])
    both_a = int(t2[t2.pair_representation_type == "both_graph"]["after_pairs"].iloc[0])
    n_unavoid = int(t5[t5["scientifically_unavoidable_or_improvable"] == "scientifically_unavoidable"]["n_drugs"].sum())
    n_improv = int(t5[t5["scientifically_unavoidable_or_improvable"] == "improvable"]["n_drugs"].sum())

    md = []
    md.append("# Stage 4 — Intermediate-Source Representation Recovery: Audit Report\n")
    md.append("Recovers the best scientifically valid representation per reconciled "
              "`baseline_state` (not the raw 417). No training. No silent drops. No fake "
              "graphs for biologics/vaccines. No single fused graph for combinations. "
              "Electrolytes are a comparison lane. Every source hit/miss is cached, "
              "resumable, and persisted with provenance; source disagreements are recorded "
              "as conflicts, never overwritten.\n")

    md.append("## Required outputs (12 artifacts)\n")
    md.append(
        "- `stage4_recovery_summary.csv` — Table 1 (drug recovery by baseline_state)\n"
        "- `stage4_drug_representation_after_recovery.csv` — per-drug before→after representation\n"
        "- `stage4_true_mapping_recovery.csv` — lane 1 (small-molecule recovery / reclassification)\n"
        "- `stage4_component_decomposition.csv` — lane 2 (per-drug component decomposition)\n"
        "- `stage4_component_graph_map.csv` — lane 2 (product → ingredient component graphs)\n"
        "- `stage4_inorganic_representation_options.csv` — lane 3 (electrolyte 3-way options)\n"
        "- `stage4_biologic_representation_map.csv` — lane 4 (biologic subclass + representation)\n"
        "- `stage4_pair_representation_coverage_before_after.csv` — Table 2\n"
        "- `stage4_label_reachability_before_after.csv` — Table 4\n"
        "- `stage4_association_impact.csv` — Table 3\n"
        "- `stage4_unresolved_after_recovery.csv` / `stage4_unresolved_drugs.csv` — Table 5 (+ per-drug)\n"
        "- `stage4_recovery_provenance.json` — every source hit/miss + conflicts\n")

    md.append("## No-drop assertions (enforced in code, run aborts on violation)\n")
    md.append(
        f"- **Pair coverage did not decrease:** both_graph {both_b:,} → {both_a:,} "
        f"(+{both_a-both_b:,}); the runner asserts `after_both_graph >= before_both_graph`.\n"
        f"- **Label reachability did not decrease:** {int(r4['labels_before']):,} → "
        f"{int(r4['labels_after']):,} (+{int(r4['delta_labels'])}); asserts `reach_after >= reach_before`.\n"
        f"- **Serious-rare reachability did not decrease:** {int(r4['serious_rare_before']):,} → "
        f"{int(r4['serious_rare_after']):,} (+{int(r4['delta_serious_rare'])}).\n"
        f"- **All unresolved drugs are explicitly counted with reasons** (Table 5; "
        f"{n_unavoid + n_improv} drugs split into {n_improv} improvable + {n_unavoid} "
        "scientifically-unavoidable).\n")

    md.append("## Main finding\n")
    md.append("Intermediate-source recovery improves representation coverage but does NOT "
              "magically convert every non-graph drug into a valid molecular graph. Most of "
              "the original 417 non-graph drugs are non-graph for sound scientific reasons "
              "(biologics, polymers, electrolytes, product-level concepts); recovery upgrades "
              "the genuinely-recoverable minority and represents the rest faithfully in a "
              "non-graph form, with the tail reachability essentially unchanged.\n")

    md.append("### Specific results (corrected — see correction note)\n")
    md.append(
        f"- **{sg}/178 true mapping failures recovered as single graphs** (e.g. Vitamin D, "
        "doxorubicin/morphine liposomal → small-molecule active, cetostearyl alcohol).\n"
        f"- **{cg}/62 component/product concepts recovered as component graphs** (e.g. "
        "Aminophylline → theophylline + ethylenediamine; Calcium Gluconate → gluconate).\n"
        "- **58 inorganic/electrolytes remain a controlled 3-way representation comparison "
        "lane** (category vs ion/formula vs ion-graph-ablation; no choice baked in).\n"
        "- **119 biologics/vaccines remain non-graph biologic representations** (subclass + "
        "id/name; no fake small-molecule graphs).\n"
        f"- **both_graph pairs increased {both_b:,} → {both_a:,}** (+{both_a-both_b:,}).\n"
        f"- **label reachability increased {int(r4['labels_before']):,} → {int(r4['labels_after']):,}** "
        f"(+{int(r4['delta_labels'])}).\n"
        f"- **serious-rare reachability increased {int(r4['serious_rare_before']):,} → "
        f"{int(r4['serious_rare_after']):,}** (+{int(r4['delta_serious_rare'])}).\n")

    md.append("### Correction note (rigor / no fake graphs)\n")
    md.append(
        "An initial run used ChEMBL's **fuzzy** `search?q=` endpoint, which returned an "
        "unrelated small molecule for biologic names — wrongly counting **Filgrastim** "
        "(protein), **Enoxaparin/Dalteparin** (heparins), and **Lactobacillus acidophilus** "
        "(organism) as 'recovered single graphs' (67/178). This violated the no-fake-graphs "
        "rule and was corrected before commit by (1) requiring an **exact** ChEMBL name match "
        "with **`molecule_type == 'Small molecule'`** (rejects Protein/Antibody/Oligosaccharide), "
        "and (2) a polymer/enzyme/mineral **name guard** (cellulose, colestipol, kaolin, "
        "amylase, …) so a representative-monomer SMILES does not become a fake drug graph. "
        f"The corrected, committed figure is **{sg}/178** genuine single-graph recoveries. The "
        "earlier 67/178 (and the pair/label deltas derived from it) are superseded by this report.\n")

    md.append("## Tables\n")
    md.append("### Table 1 — Drug-level recovery by baseline_state\n" + md_table(t1) + "\n")
    md.append("### Table 2 — Pair-level representation improvement\n" + md_table(t2) + "\n")
    md.append("### Table 3 — Association-level impact of recovered (upgraded) drugs\n" + md_table(t3) + "\n")
    md.append("### Table 4 — Label reachability before/after\n" + md_table(t4) + "\n")
    md.append("### Table 5 — Remaining failures (improvable vs scientifically unavoidable)\n" + md_table(t5) + "\n")

    md.append("## Conflicts & provenance note\n")
    ss = prov.get("source_status_counts", {})
    md.append(
        f"- **{prov.get('n_conflicts', 0)} source conflict(s)** (PubChem vs ChEMBL InChIKey "
        "connectivity disagreement) were **recorded, not silently overwritten** (PubChem kept, "
        "ChEMBL value preserved in `stage4_recovery_provenance.json`).\n"
        "- **All API responses are cached and the pipeline is resumable** "
        "(`data/stage4_cache/http_cache.json`); a re-run performs zero live calls.\n"
        f"- Source hit/miss tallies: `{json.dumps(ss)}`. Note `chembl:miss_nonsmall` = exact "
        "name matched but molecule_type was NOT a small molecule (used as positive evidence "
        "that a drug is scientifically unavoidable as a graph).\n"
        "- Sources used: RxNav/RxNorm (ingredient normalization), PubChem (primary structure), "
        "ChEMBL (exact + molecule_type-gated structure), UniChem (InChIKey cross-reference), "
        "DailyMed SPL (component fallback). DrugCentral was not integrated (no clean per-name "
        "REST); recorded as a documented gap, not silently claimed.\n")

    md.append("## Audit questions answered\n")
    md.append(
        f"1. **How many drugs upgraded from fallback to graph/component/biologic?** "
        f"{sg} single graphs + {cg} component-graph sets = **{sg+cg} drugs upgraded to "
        "graph-capable representations**; 58 electrolytes upgraded to an explicit 3-way option "
        "set; 119 biologics upgraded to structured biologic representations.\n"
        f"2. **How many pairs gain stronger representations?** both_graph pairs +{both_a-both_b:,} "
        f"(to {both_a:,}; {float(t2[t2.pair_representation_type=='both_graph']['percent_of_all_pairs'].iloc[0])}% "
        f"of all pairs); recovered drugs touch {int(t3.iloc[0]['n_pairs']):,} pairs / "
        f"{int(t3.iloc[0]['n_associations']):,} associations (Table 3).\n"
        f"3. **Do serious-rare labels gain better representation coverage?** Yes, marginally: "
        f"serious-rare reachable +{int(r4['delta_serious_rare'])} ({int(r4['serious_rare_before'])} → "
        f"{int(r4['serious_rare_after'])}); recovered drugs touch "
        f"{int(t3.iloc[0]['serious_rare_labels_touched'])} serious-rare labels.\n"
        f"4. **Are remaining failures unavoidable or mapping gaps?** Of {n_unavoid+n_improv} "
        f"unresolved: **{n_unavoid} scientifically unavoidable** (biologics/polymers/proteins — "
        "confirmed by ChEMBL molecule_type or name) and **{0} improvable mapping gaps**".format(n_improv)
        + " (natural-product mixtures, placebo, USP extracts). The unavoidable share dominates, "
        "confirming the Stage-4 baseline reconciliation: most non-graph drugs are non-graph by "
        "scientific class, not by mapping failure.\n")

    md.append("## Controlled experiment proposal (NOT run — awaiting approval)\n")
    md.append(
        "**Experiment:** current full-data hybrid baseline **vs** Stage-4 "
        "recovered-representation hybrid.\n\n"
        "**Research question:** Does improved representation recovery increase rare, extreme, "
        "and serious-rare performance beyond the current full-data system?\n\n"
        "**Design (identical RQ5 protocol — fixed cold-drug split, same label bands, same "
        "unified eval, multi-seed CIs):** rebuild the drug feature tensors with the recovered "
        "representations (the "
        f"{sg} recovered single graphs added to the graph branch; the {cg} component-graph "
        "products represented as a multiset of ingredient graphs + combination flag; "
        "electrolytes via the chosen option from the 3-way lane; biologics unchanged), then "
        "train the SAME selected architectures and compare to the current-representation runs:\n"
        "- **Stage 2 ASL baseline** (current vs recovered representation),\n"
        "- **Stage 3B transfer architecture** (current vs recovered representation),\n"
        "- multi-seed CIs (5 seeds) so any rare/extreme/serious-rare delta is significance-tested.\n\n"
        "**Pre-registered bound (honest expectation):** recovered drugs touch "
        f"~{int(t3.iloc[0]['n_pairs']):,} pairs and {int(t3.iloc[0]['serious_rare_labels_touched'])} "
        "serious-rare labels, and serious-rare reachability rises by only "
        f"+{int(r4['delta_serious_rare'])}; so the expected serious-rare lift is SMALL and must "
        "be measured with CIs, not assumed. The experiment tests whether better representation "
        "for a bounded set of drugs yields a detectable, seed-stable tail improvement.\n\n"
        "**Decision rule:** adopt the recovered representation only if it improves rare/extreme/"
        "serious-rare within multi-seed CIs without degrading common/micro; otherwise keep it as "
        "a documented representation-quality improvement with no modeling claim.\n")

    (S4 / "stage4_recovery_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Stage 4 recovery report -> {S4/'stage4_recovery_report.md'}")
    print(f"  recovered: {sg} single graphs, {cg} component graphs | both_graph +{both_a-both_b}")
    print(f"  unresolved: {n_improv} improvable + {n_unavoid} unavoidable | conflicts {prov.get('n_conflicts')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

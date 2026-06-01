# External Evidence Integration Plan v0 (approved; plan-first)

Fills the `external_evidence_RESERVED` fields of the serious-rare candidate packets with
**freely-accessible** external corroboration, for LATER human adjudication. No modeling.

## Hard rules (carried forward)
- External evidence is **RECORDED for the human adjudicator** — it does **NOT** auto-upgrade
  the provisional grade or change `adjudication_status` (still `not_adjudicated`).
- **Absence** of external evidence ≠ true negative (controls are not promoted to verified
  negatives without an explicit non-association statement).
- Computed external disproportionality (e.g. FAERS PRR/ROR) is a **statistical signal**, not
  proof of causation or DDI-specificity.
- All HTTP cached + resumable; every hit/miss recorded with provenance; conflicts recorded,
  not overwritten.

## Source-by-source plan

| Source | Access | Role | Strength | Limits / caveats | Provenance stored |
|---|---|---|---|---|---|
| **openFDA FAERS** (`/drug/event`) | **free public API** | independent spontaneous-report disproportionality for the drug-pair → event | moderate (reporting bias, not pair-causal) | ~240 req/min, ~1000/day w/o key (get a free key for full run); name matching imperfect | query URL, co-report count, pair count, event count, total, computed PRR/ROR, fetch date |
| **openFDA Drug Labels** (`/drug/label`) | **free public API** | authoritative interaction / warning statement in the SmPC/label | high (when present) | coverage gaps; section parsing; brand vs generic | setid, matched section, text snippet, whether the other drug / event is mentioned |
| **PubMed E-utilities** (`esearch`) | **free (NCBI)** | literature / case-report corroboration | high per case, sparse | query precision; no full-text; counts not causation | query, result count, top PMIDs, fetch date |
| **MedDRA** | **LICENSED** | PT/LLT normalization + hierarchy | high | **not scraped — requires MedDRA license** | reserved: `requires_licensed_access` |
| **UMLS** | **LICENSED (API key)** | concept normalization / relations | high | **not integrated — requires UMLS license/API key** | reserved: `requires_licensed_access` |
| **Commercial interaction DBs** | **LICENSED** | curated known-interaction route | high | **not integrated — licensing** | reserved: `requires_licensed_access` |

## What gets written per candidate (into `external_evidence`)
- `faers_disproportionality`: {coreport_count, pair_report_count, event_report_count,
  total_reports, computed_prr, computed_ror, query, fetched_at} or `{status: no_data}`.
- `drug_label_statement`: {drug_checked, other_drug_mentioned, event_term_mentioned,
  section, snippet, setid} or `{status: not_found}`.
- `literature_case_reports`: {count, top_pmids, query, fetched_at} or `{status: none}`.
- `meddra_umls_mapping`, `expert_clinical_plausibility`, `interaction_database_entry`:
  `{status: requires_licensed_access_or_human}`.
- `external_evidence_conflicts`: notes where sources disagree (e.g. FAERS signal but no label
  mention, or label statement but no FAERS co-reports).

## Scope & sequencing
1. **Validate on the 8 demo-ready candidates first** (this commit): confirm parsers, rate
   limits, provenance, and that grades are NOT changed.
2. **Full fan-out** to the 80 positives + controls (controls included — to test whether
   "unsupported" survives external lookup) — separate run; an openFDA API key is recommended
   to stay within rate limits (~335 × ~4 calls ≈ 1340/day).
3. Output an updated packet set (`evidence_packets_v0/` filled) + an external-evidence index +
   provenance log + a report. The candidate pool CSV gains external-summary columns; grades
   stay provisional pending human adjudication.

## Stop point
Validate on demo-ready, commit, and STOP for review before the full fan-out.

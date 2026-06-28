# Medical Label Groups + Molecular Anchors — coverage (Phase 5.5M-E/D)

> Provenance 2026-06-28 · commit 2b93e44 · scripts/phase5_5m_label_groups.py. Prevents blind
> common->serious-rare transfer. **Coverage BOUNDS what MB2/MB3 can do.**

## Serious-rare anchoring coverage (the honest bound)
- serious-rare labels: **1098**
- with a non-default organ-system group: **899** (82%)
- with >=1 same-group common/mid source label: **899** (82%)
- with a molecular anchor (top source Morgan cosine > 0.3): **874** (80%)

> **Inherited limitation (Phase-2 F6):** label grouping uses the same keyword family as the severity
> heuristic (74% default-fallback severity). Labels in the `other` group cannot be anchored; MB2 can
> only act on the covered subset. If coverage is low, MB2's ceiling is correspondingly low — stated
> up front, not discovered later.

## Group distribution (serious-rare)
{
  "malignancy": 452,
  "other": 199,
  "respiratory": 96,
  "hepatic": 94,
  "renal": 85,
  "thrombosis_embolism": 60,
  "bleeding_coagulation": 46,
  "immune_infection_sepsis": 29,
  "cns_seizure_neuro": 19,
  "cardiac_arrhythmia_qt": 9,
  "metabolic_endocrine": 6,
  "hypersensitivity_anaphylaxis": 2,
  "dermatologic_severe": 1
}

Outputs: medical_label_groups.csv, serious_rare_transfer_sources.csv,
molecular_knowledge/serious_rare_molecular_anchor_map.csv.

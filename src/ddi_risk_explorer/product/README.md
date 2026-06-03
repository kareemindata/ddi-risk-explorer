# DDI Risk Explorer — Product Demo

**AI-assisted pharmacovigilance evidence review and DDI risk triage.**
*(Not a validated clinical decision system. Not diagnosis or treatment advice. Not deployment-ready.)*

A local, industry-facing prototype that shows how a **safety reviewer** investigates drug-pair
adverse-event risks using **model ranking + FAERS / PubMed / drug-label evidence + provenance +
representation status**, over the committed research artifacts.

## Sales story (the demo workflow)
1. **search a drug pair** → 2. **ranked serious-rare risks** → 3. **open the evidence drawer**
(FAERS PRR/ROR + counts, drug-label/PubMed pointers, internal RQ6 signal, provenance) →
4. **understand uncertainty / indication confounding / representation limits** → 5. **export a
safety-review report**. The dashboard ships a **10-case industry demo set**
(`industry_demo_set_v0.json`): corroborated serious-rare, flagged indication confounding,
thin-evidence, no-drop non-graph, recovered representation, control-purity surprise, and
common-label workload cases. Honest framing: the model **ranks serious-rare events weakly**
(noise floor) — the product's value is the **evidence integration + flagging + provenance** layer
that lets a reviewer triage them, not the raw model score.

## Problem
Conventional DDI checkers and ML pipelines are frequency-biased: they over-alert on common
interactions and silently drop the **rare and serious** combinations — and they are weak on
non-small-molecule drugs (biologics, electrolytes, combinations). Safety teams need a tool
that *preserves and surfaces* rare serious risks with traceable evidence and honest
uncertainty.

## Target users
Pharmacovigilance teams, hospital medication-safety teams, clinical pharmacy teams, DDI
database vendors, and regulatory/scientific-affairs teams (see
`artifacts/research/reports/industry_product_reframing_audit.md`).

## Value proposition
- **No-drop, severity-aware triage** — serious/rare/fatal risks elevated, not hidden behind a macro average.
- **Representation integrity** — every drug is resolved and routed (molecular graph /
  recovered graph / component graphs / audited non-graph fallback); **no fake biologic graphs**.
- **Known vs predicted** — model scores shown alongside observed pharmacovigilance
  disproportionality signals (PRR / IC025, RQ6).
- **Provenance + honest uncertainty** — resolution source, representation status, and
  confidence level on every card; conflicts recorded, never overwritten.

## What the demo shows
- `GET /health`, `GET /drugs/search?q=`, `POST /risk/pair`, `POST /risk/medication-list`,
  `GET /risk/report/{id}`, `GET /demo/pairs`, and a dashboard at `/`.
- Risk cards: predicted side effects + severity/band, **serious-rare flags**, model score,
  known PV signal, representation status, provenance, review priority, disclaimers.
- A dashboard shell: pair / med-list input, risk cards, **serious-rare filter**,
  evidence/provenance drawer, representation badge, **export report (HTML)**.
- 5 curated demo cases: common, serious-rare signal, **non-graph biologic** (now predicted by
  the full-data model via id/name/category — no fake graph; representation-limited confidence),
  **combination/product**, **recovered representation** (predictable but flagged).

Run: `python scripts/run_product_demo.py` → http://127.0.0.1:8077

## What it does NOT claim
- NOT for diagnosis; NOT a clinical decision by itself; the model does not replace clinicians.
- NOT clinically deployment-ready; NO regulatory approval.
- NO proven serious-rare superiority (multi-seed CIs: unresolved).
- NO claim that Stage-4 recovered representations improve prediction (Stage-4 experiment was
  a statistical **null**) — recovery here serves **coverage/provenance/integrity**, not accuracy.

## Prediction engine (Phase 2)
- **Default = the full-data no-drop Stage-2 ASL model** (`artifacts/checkpoints/rq5_asl_fulldata.pt`,
  materialized from the accepted committed configuration — `materialize_rq5_asl_fulldata.py` +
  `rq5_asl_fulldata_manifest.json`). It serves the **full reachable label set** (12,725 labels,
  **not** threshold-deleted, **not** graph-only). Every response reports
  `model_family="RQ5 full-data no-drop"`, `default_model="Stage 2 ASL"`,
  `label_space="full reachable label set"`, `tail_preservation=true`.
- **No-drop in practice:** because the model is multi-modal (frozen GINE graph + id + name +
  category + modality flags), it predicts for **every resolved drug — including non-graph
  biologics / electrolytes — via the id/name/category modalities, with the graph slot honestly
  zeroed (NO fake graph)**. Such pairs are returned with `confidence=reduced` and an explicit
  "representation-limited" note.
- **Stage-4 recovered** representations are predictable but flagged `confidence=reduced` (the
  Stage-4 predictive gain is NOT established — null).
- **Legacy frequency-thresholded Layer-2 model is now `legacy_mode=true` only** — NOT the
  product default; its responses are clearly labeled threshold-deleted / `tail_preservation=false`.

## Risk-card fields (Phase 3 — explainability)
Top-level: `model_family`, `default_model`, `label_space`, `tail_preservation`, `legacy_mode`,
`recommended_review_priority`, `review_priority_rationale` (priority + factors + rule +
disclaimer), `serious_rare_flags`, `representation_status`, `provenance_summary`,
`evidence_drawer`, `warnings`.

Per predicted side effect: `name`, `meddra_id`, `severity`, `band`, `model_score` (an
uncalibrated model output, **not** a probability), `rank`, `serious_rare`, `known_signal`
(PRR/IC025/n_signal_pairs from RQ6), `known_vs_predicted`, and an **`explanation`** object:
- `why_flagged` — the triggers (severity / band / model rank / known signal);
- `evidence_summary` — predicted-only vs known+predicted;
- `model_signal_summary` — the model score + "not a calibrated probability";
- `known_signal_summary` — the PV disproportionality numbers (or "none");
- `representation_limitations` — graph / recovered / non-graph caveat;
- `uncertainty_reason` — tail-sparsity + uncalibrated + representation caveats;
- `recommended_review_action` — the suggested triage action.

**Review-priority logic (Phase-4 validated, transparent, NOT a calibrated probability):**
the model's GLOBAL top-K is 100% common-band, so priority is driven by the **serious-rare-
restricted** max model score vs percentile thresholds validated on the cold-drug test set:
HIGH = score ≥ p90 (**~2.18× enriched** for a true serious-rare event vs base), MEDIUM = ≥ p50
(~base), LOW otherwise (0.77×). Known PV signal and severity are shown as **context** — they
are non-discriminative at the pair level (~99% of pairs carry a known serious-rare label).
Thresholds: `artifacts/research/product_eval/phase4_priority_thresholds.json`.

## Score interpretation & calibration status (Phase 4)
- **`model_score` is an UNCALIBRATED ranking signal, NOT a probability.** Calibration audit
  (cold-drug test set): mean predicted ≈0.22 vs true positive rate ≈0.015; ECE 0.14–0.28. This
  is expected — ASL deliberately distorts the probability scale for extreme imbalance.
  Future remedy (not applied/claimed): isotonic/Platt recalibration, re-measured with CIs.
- **Use the serious-rare view, not global Top-K.** Global Top-K is 100% common-band (serious-
  rare Recall@K = 0). The **serious-rare-restricted** ranking (`serious_rare_only=true`) is the
  usable triage view; absolute retrieval is low (Recall@15 ~0.02, @50 ~0.07 — noise floor),
  so treat it as a RANKING aid, not a detector.
- **High / Medium / Low** = a triage *ordering* over serious-rare model scores (High is ~2.18×
  enriched). It does **not** mean a calibrated risk level, a diagnosis, or a treatment decision.
See `artifacts/research/product_eval/phase4_report.md` for the full audit.

## Current limitations (Phase 3)
- Stage 3B transfer serving is NOT exposed yet (optional aggregate comparison, later).
- **No calibration yet** — `model_score` and review priority are uncalibrated triage signals,
  not probabilities; cold-drug research metrics are NOT deployment accuracy.
- Component-graph products are scored via id/name/category (the single-graph slot is not yet
  pooled end-to-end); flagged representation-limited.
- In-memory report store; no auth/persistence.

## Next step
Phase 4 (calibration + top-K triage) is **done** — see `phase4_report.md`. The honest finding:
scores are uncalibrated ranking signals and serious-rare discrimination is at the noise floor;
the product is positioned as a **no-drop coverage + serious-rare-restricted ranking + known-PV-
evidence triage** tool, not a probability/decision system. Future work (each gated on multi-seed
CIs): **probability calibration** (isotonic/Platt), **higher-signal serious-rare modeling** (rich
clinical label semantics / encoder fine-tuning), and **external validation**.

## Next steps (per the product audit, section J)
1. Build the demo shell + API (this commit). 2. Expose the **full-data no-drop** model as the
servable predictor. 3. Richer risk-card explanations. 4. Calibration + top-K serious-rare
triage. 5. Investor/advisor demo. 6. Only then, more modeling.

*Backed by committed artifacts: `label_index.csv`, `rq6_label_signals.csv`,
`drug_smiles_map_validated.csv`, `rq5_drug_representation_map.csv`, `stage4_*`,
`artifacts/checkpoints/{model.pt,twosides_head.pt}`.*

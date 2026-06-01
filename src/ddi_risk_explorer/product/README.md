# DDI Risk Explorer — Product Demo (Phase 1 skeleton)

**Tail-preserving clinical safety intelligence for drug–drug adverse-event risk triage.**

A local, industry-facing prototype that demonstrates the product workflow over the
**committed research artifacts** and the current side-effect model. Decision-support /
pharmacovigilance triage only.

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
- 5 curated demo cases: common, serious-rare signal, **non-graph biologic** (prediction
  unavailable — no fake graph), **combination/product** (component decomposition),
  **recovered representation** (predictable but flagged).

Run: `python scripts/run_product_demo.py` → http://127.0.0.1:8077

## What it does NOT claim
- NOT for diagnosis; NOT a clinical decision by itself; the model does not replace clinicians.
- NOT clinically deployment-ready; NO regulatory approval.
- NO proven serious-rare superiority (multi-seed CIs: unresolved).
- NO claim that Stage-4 recovered representations improve prediction (Stage-4 experiment was
  a statistical **null**) — recovery here serves **coverage/provenance/integrity**, not accuracy.

## Current limitations (Phase 1)
- **Prediction engine = the committed graph-based, frequency-thresholded Layer-2 model.**
  It is the only servable predictor today and, by design of that older model, under-represents
  the tail — so its top predictions skew common-band. The product's **serious-rare triage +
  known-evidence (RQ6) layer is what surfaces the tail** regardless; integrating the full-data
  **no-drop** RQ5 model as a servable predictor is the first modeling-side follow-up.
- Component-graph products are not yet scored end-to-end (the single-SMILES model takes one
  graph per drug); they are correctly reported as `pair_predictable=False` with known evidence.
- In-memory report store; no auth/persistence; no calibration; cold-drug research metrics are
  not deployment accuracy.

## Next steps (per the product audit, section J)
1. Build the demo shell + API (this commit). 2. Expose the **full-data no-drop** model as the
servable predictor. 3. Richer risk-card explanations. 4. Calibration + top-K serious-rare
triage. 5. Investor/advisor demo. 6. Only then, more modeling.

*Backed by committed artifacts: `label_index.csv`, `rq6_label_signals.csv`,
`drug_smiles_map_validated.csv`, `rq5_drug_representation_map.csv`, `stage4_*`,
`artifacts/checkpoints/{model.pt,twosides_head.pt}`.*

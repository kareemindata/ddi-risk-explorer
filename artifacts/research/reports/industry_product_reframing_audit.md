# Industry Product Reframing Audit — DDI Risk Explorer

**DDI Risk Explorer — a tail-preserving clinical safety intelligence platform for
drug–drug adverse-event risk triage.**

Writing/strategy artifact only. No new modeling. Reframes the committed RQ1–RQ6 / RQ5 /
Stage-4 research as the **trust, audit, and governance layer** of an industry product:
no silent deletion of rare serious risks, full-data no-drop modeling, representation
integrity for graph and non-graph drugs, no fake biologic graphs, provenance + conflict
tracking, multi-seed confidence checks, and a hard separation between
representation-quality improvements and predictive-performance claims.

### Twelve questions → where answered

| # | Question | Section |
|---|---|---|
| 1 | What is the product? | A |
| 2 | Who is the target customer? | B |
| 3 | What pain point does it solve? | A, B |
| 4 | What is the MVP workflow? | C |
| 5 | What are the core product modules? | D |
| 6 | Which research artifacts become product features? | E |
| 7 | Which academic results help sales/trust, which don't? | E, G, K |
| 8 | What demo should be built? | H |
| 9 | What must be added before industry-presentable? | F |
| 10 | Shortest path to a sellable prototype? | J |
| 11 | What should the PhD thesis claim become? | I |
| 12 | What should we stop doing? | K |

---

## A. Product thesis

DDI Risk Explorer ingests a drug pair or a full medication list and returns a **ranked,
severity-aware triage of drug–drug interaction adverse-event risks** — with explicit
emphasis on the **rare and serious** signals that conventional frequency-filtered systems
silently drop. Its differentiator is not a single accuracy number but a **governance
layer**: every drug is resolved and representation-routed with provenance (graph,
component-graph, or audited non-graph fallback — never a fake biologic graph); every risk
is shown with its known pharmacovigilance evidence (disproportionality signals) *and* a
model-predicted score carrying an explicit confidence/representation flag; nothing rare or
serious is hidden behind a macro average. It is a **decision-support and safety-review
intelligence tool**, not a diagnostic or autonomous system — the audit trail is the
product.

**Pain point:** existing DDI databases are static, frequency-biased, and weak on rare
serious combinations and non-small-molecule drugs; ML approaches are opaque and routinely
delete the tail. Safety teams need a tool that *preserves and surfaces* the rare serious
risks with traceable evidence and honest uncertainty.

---

## B. Target customers

| Segment | Problem | Buyer / User | Value proposition | Evidence they need |
|---|---|---|---|---|
| **Pharma pharmacovigilance (PV)** | signal detection misses rare serious co-medication AEs; manual disproportionality is slow | Buyer: Head of PV / Drug Safety. User: PV scientist | tail-preserving risk triage + disproportionality (PRR/ROR/IC025) + provenance, faster signal review | benchmark vs current signal-detection workflow; auditability; reproducibility |
| **Hospital medication-safety teams** | polypharmacy risk review is manual; rare serious interactions slip through | Buyer: Patient Safety Officer / P&T committee. User: safety pharmacist | rank a patient's med list by serious-rare DDI risk with evidence cards | validation on real med lists; clinician trust study; clear non-diagnostic disclaimer |
| **Clinical pharmacy teams** | static interaction checkers over-alert on common, under-flag rare serious | Buyer: Pharmacy Director. User: clinical pharmacist | severity-weighted top-K triage that reduces alert fatigue and elevates serious-rare | precision/recall@K on serious labels; calibration; expert review |
| **DDI database / drug-interaction vendors** | coverage gaps on non-small-molecule drugs; no representation provenance | Buyer: Product/Data lead. User: content/curation team | representation-integrity layer + recovery pipeline + provenance ledger as a content-enrichment engine | coverage delta; provenance completeness; conflict-tracking audit |
| **Regulatory / scientific affairs** | must justify inclusion/exclusion of risks to regulators | Buyer: Reg Affairs lead. User: medical writer / reg scientist | defensible, no-drop, auditable evidence chain (why a risk is kept, with provenance) | full audit trail; documented methodology; no silent deletions |

---

## C. MVP workflow

1. User enters a **drug pair** or uploads a **medication list** (names or RxNorm IDs).
2. System **normalizes/resolves** each drug and **routes its representation** (graph /
   component-graph / audited non-graph fallback), showing a representation-confidence flag.
3. System **ranks DDI side-effect risks** for the pair(s).
4. **Highlights serious / rare / fatal** risks (severity-weighted triage), not just common ones.
5. For each risk, shows **known evidence** (disproportionality: PRR/ROR/IC025, observed
   counts) **and** the **model-predicted** score.
6. Shows **representation confidence** and **prediction uncertainty** (multi-seed-informed;
   "low-confidence — non-graph fallback" where applicable).
7. Shows a **provenance ledger** (which source resolved the drug, any conflicts).
8. **Exports a safety-review report** (PDF/HTML) with disclaimer.

---

## D. Product modules

| Module | Role | Backed by (today) |
|---|---|---|
| **Drug normalization / resolution** | name/ID → canonical drug + ingredients | `drug_resolver`, Stage-4 RxNav/PubChem/ChEMBL/UniChem/DailyMed pipeline |
| **Representation router** | route to graph / component-graph / non-graph fallback | multi-modal `has_graph` routing + Stage-4 recovery (`stage4_*`) |
| **DDI risk prediction engine** | per-(pair, side-effect) risk score | RQ5 full-data multi-modal model (Stage 2 ASL / Stage 3B) |
| **Serious-rare triage layer** | severity-weighted ranking; elevate rare/serious | severity weights, per-band + serious-rare AUPRC, Recall/Precision@K |
| **Evidence / provenance ledger** | known PV evidence + resolution provenance + conflicts | RQ6 disproportionality (PRR/ROR/IC025) + `stage4_recovery_provenance.json` |
| **Uncertainty / confidence layer** | representation confidence + prediction stability | multi-seed CIs + representation flags (graph/recovered/fallback); calibration = TODO |
| **Clinical review dashboard** | risk cards, evidence cards, triage view | **to build** |
| **Report export** | exportable safety-review report + disclaimer | **to build** |

---

## E. Current assets → product features

| Research asset | Becomes product feature | Sales/trust value |
|---|---|---|
| **RQ1** data auditability gate | "we only run on data we can audit" governance badge | HIGH (trust) |
| **RQ2** threshold sensitivity | justification for *not* deleting the tail | HIGH (differentiator) |
| **RQ3** rare-tail = serious conditions | the core "don't drop serious rare risks" message | HIGH (positioning) |
| **RQ6** disproportionality (PRR/ROR/IC025) | the **evidence ledger** (known-signal column) | HIGH (clinician-credible) |
| **RQ5 full-data model** | the prediction engine over ALL pairs/labels | HIGH (coverage claim) |
| **Stage 2 ASL** | deployable conservative clinical-tail baseline | MEDIUM (stable default) |
| **Stage 3B transfer** | best-aggregate architecture option | MEDIUM (engineering depth) |
| **Stage 4 recovery** | representation-integrity + coverage-enrichment engine | HIGH (vendors; trust) |
| **Multi-seed CIs** | the confidence/uncertainty layer + honesty proof | HIGH (trust; defensibility) |
| **Thesis/synthesis artifacts** | the audit dossier / methodology white-paper | MEDIUM (reg/PV credibility) |

**Useful for sales/trust:** the governance story (RQ1–RQ3, RQ6), full-data coverage
(RQ5), representation integrity + provenance (Stage 4), and the CI-gated honesty
(multi-seed). **Not useful for sales (keep internal):** the absolute AUPRC numbers, the
ASL-vs-3B internal tradeoff, the Stage-4 predictive null — these are scientific
self-checks, not selling points (and must never be spun as performance wins).

---

## F. What is missing for industry

- **UI / dashboard** (risk cards, evidence cards, triage view) — none today.
- **API endpoint** (pair / med-list → ranked risks + provenance JSON).
- **Report generator** (PDF/HTML safety-review export).
- **Calibration** (turn ranking scores into trustworthy probabilities / alert thresholds).
- **Top-K review mode** (serious-rare-first triage to cut alert fatigue).
- **External validation** (independent DDI source; real med lists).
- **Clinical terminology enrichment** (MedDRA hierarchy / UMLS for human-readable grouping).
- **Security / privacy positioning** (no PHI stored; on-prem / VPC option; audit logging).
- **Deployment architecture** (containerized API + dashboard; model-versioning; provenance store).
- **User study / expert review** (clinical pharmacist evaluation of triage usefulness).

---

## G. What NOT to claim (hard guardrails)

- NOT clinically deployment-ready.
- NO diagnostic authority; decision-**support** only.
- NO proven serious-rare superiority (multi-seed: unresolved).
- NO claim that recovered representations improve prediction (Stage-4 experiment: NULL).
- The model does NOT replace clinicians.
- NO regulatory approval / clearance.
- NO "validated accuracy" framing on cold-drug AUPRC (it is a hard inductive research metric).

These guardrails ARE the product's credibility — surfaced as explicit disclaimers, they
differentiate a trustworthy safety tool from over-claiming ML vendors.

---

## H. Sellable demo plan (2-week MVP shell)

**Goal:** a clickable, honest demo over the existing model + artifacts — no new modeling.

- **Week 1 — backend + data shell:** wrap the committed RQ5 model behind a thin API
  (pair / small med-list → ranked side-effect risks); join RQ6 disproportionality +
  Stage-4 provenance per drug; precompute a curated demo set.
- **Week 2 — dashboard + report:** 
  - **Pages:** (1) input (drug pair or med list), (2) risk triage table (severity-sorted),
    (3) risk-card detail, (4) provenance view, (5) exported report.
  - **Sample drug pairs:** 8–12 curated pairs spanning common, serious-rare, a non-graph
    drug (electrolyte/biologic), and a recovered drug (e.g. Vitamin D, Aminophylline).
  - **Risk cards:** side-effect name + severity badge + predicted score + known-evidence
    (PRR/IC025) + representation-confidence flag.
  - **Evidence cards:** disproportionality numbers + observed counts + source.
  - **Exportable PDF/HTML report:** triage summary + risk cards + provenance + disclaimer.
  - **Model disclaimer:** decision-support only; not diagnostic; serious-rare unresolved.
  - **Provenance view:** drug resolution source, representation type, any conflicts.

**Demo narrative:** "Here is a serious-rare risk that a frequency-filtered checker would
have dropped — with its evidence, its provenance, and an honest confidence flag."

---

## I. PhD thesis reframing

**Thesis title/claim:** *Design and validation of a no-drop, audit-controlled DDI risk
intelligence system for preserving and triaging rare serious adverse-event signals.*

The thesis contribution is reframed from "rare data matters" (descriptive) to **"a
governable system design that preserves, represents, and triages rare serious DDI risk
with auditable evidence and honest uncertainty."** The RQ1–RQ6 / RQ5 / Stage-4 work
becomes the **trust-and-governance methodology** validating the product's safety layer:
no silent deletion, representation integrity, provenance, conflict tracking, multi-seed
confidence, and the disciplined separation of representation-quality from
predictive-performance claims. Academic rigor (CI-gating, honest nulls) is repositioned as
the **defensibility evidence** an industry medical-AI product requires.

---

## J. Immediate next actions (shortest path to a sellable prototype)

1. **Build the product demo shell** (dashboard pages + risk/evidence cards) over existing artifacts.
2. **Expose the current model as an API** (pair / med-list → ranked risks + provenance).
3. **Build risk-card explanations** (predicted score + disproportionality evidence + representation-confidence flag).
4. **Add calibration + top-K serious-rare triage** (trustworthy thresholds; alert-fatigue reduction).
5. **Prepare the investor/advisor demo** (curated pairs + narrative + exported report + disclaimers).
6. **Only then consider more modeling** (the future-work roadmap in `rq5_final_consolidation.md`).

---

## K. What to stop doing (does not serve the industry goal)

- Stop framing the work as a purely academic "proof that rare data matters."
- Stop chasing marginal modeling deltas (the multi-seed tail is unresolved; further
  head/loss/seed tweaks are low-ROI until product + calibration + external validation exist).
- Stop treating absolute AUPRC or the ASL-vs-3B internal contest as headline outcomes.
- Stop expanding the recovery sources for prediction's sake (Stage-4 predictive null);
  recovery now serves **coverage/provenance** (a vendor feature), not an accuracy claim.
- Redirect effort to: API + dashboard + calibration + a credible demo + expert review.

---

*Governance-as-product framing: the audit trail, the no-drop guarantee, the honest
uncertainty, and the provenance ledger are the differentiators a medical-safety buyer
pays for — built on, but not over-claiming, the committed research evidence.*

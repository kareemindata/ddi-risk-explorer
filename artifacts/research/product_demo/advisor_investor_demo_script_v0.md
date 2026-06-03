# DDI Risk Explorer — Advisor / Investor Demo Script & Live Walkthrough (v0)

A 7–10 minute live demo of DDI Risk Explorer as an **AI-assisted pharmacovigilance evidence-review
and DDI risk-triage** product. Script only — no slides, no Docker yet.

---

## 1. One-sentence product opening
> "DDI Risk Explorer is an **AI-assisted pharmacovigilance evidence-review platform** that helps
> safety reviewers **surface, prioritize, explain, and audit** candidate drug-drug adverse-event risks."

## 2. Problem framing (the buyer pain — 45 sec)
- DDI safety review is **evidence-heavy and slow**: a reviewer hand-assembles FAERS, drug labels,
  literature, and internal stats for each drug pair.
- The **rare, serious** co-medication signals that matter most are **buried under common effects**.
- Existing interaction-alert systems create **alert overload** and miss the tail.
- Safety teams need **traceability, uncertainty, and evidence** — not just a model score.

## 3. Product promise (what the demo shows — 30 sec)
Drug-pair search · ranked adverse-event risks · **serious-rare restricted view** · **FAERS / label /
PubMed / internal evidence** in one drawer · **representation-status transparency** · transparent
**review-priority logic** · **exportable safety-review report**.

## 4. The 7–10 minute live demo (talking points + click path)

> Setup: terminal already running `python scripts/run_product_demo.py`; browser at
> `http://127.0.0.1:8077`. Have the curated demo pills visible in the left panel.

**(0:00) Open the dashboard.**
- Say: "This is the safety-reviewer's screen. One claim up top — *AI-assisted PV evidence review and
  risk triage* — and a hard disclaimer: **not a clinical decision system**. The 5-step reviewer
  workflow is right there in the banner."

**(0:45) Live search — show the workflow.** Type **Aspirin** / **Warfarin**, click *Assess pair risk*.
- Say: "Enter any pair. We score over the **full, no-drop label space** — every reachable adverse
  event, every drug, nothing silently dropped. Each row is a candidate risk with a **review priority**
  and an evidence drawer."
- Point at the **priority badge** and the **model/label-space/tail-preservation** line.

**(1:45) Toggle 'serious-rare only'.**
- Say: "Common effects dominate any ranking — that's the alert-overload problem. This toggle restricts
  to **serious / severe / fatal × rare / extreme** events: the tail a frequency-filtered checker drops.
  This is the triage that protects reviewer attention."

**(2:30) Open a risk card's evidence drawer** (expand 'evidence drawer / why flagged / action').
- Say: "Here's the core: **external evidence** — FAERS co-reports + computed PRR/ROR — alongside the
  **internal RQ6 signal**, a **why-flagged** explanation, the **representation** caveat, an
  **uncertainty** note, and a **recommended review action**. Every number has provenance."

**(3:30) Switch to the proof cases — click the first curated pill (Captopril + atorvastatin).**
- Say: "These ten cases are pre-assembled investigations. Case one: a serious arrhythmia event for
  this pair. **Watch the model row — it ranks this event low.** That's honest: our model is a *triage
  prefilter*, not a detector. **But FAERS PRR is ~580** with an internal signal agreeing — the
  **evidence layer** surfaces a real tail risk the score alone would miss. *That convergence is the product.*"

**(4:45) Representation status.** Click the **no-drop non-graph** case (Teriparatide + Vitamin D).
- Say: "One drug is a **biologic with no molecular graph**. We don't fake one — we score it via
  id/name/category features and **label it representation-limited**. Coverage without over-claiming."

**(5:30) The trust moment — a confounding case.** Click **Doxorubicin + rituximab**.
- Say: "Huge FAERS PRR (~580) for 'lymphoma recurrent.' A naive tool screams 'signal!'. We **flag it
  as likely indication confounding** — two cancer drugs co-reported with disease progression, *not* a
  drug interaction. **The system warns instead of over-claiming.** That's the difference a safety lead pays for."

**(6:45) Export the safety-review report.** Click **Export report (HTML)** on a case.
- Say: "One click produces an auditable **safety-review report** — the evidence, the caveats, and the
  disclaimer — for the file."

**(7:30) Close on value.**
- Say: "So: we **surface** the buried serious-rare risks, **prioritize** them, **explain and
  provenance** the evidence, and **flag confounding and uncertainty** — making a reviewer faster and
  more consistent. The model is a prefilter; the **evidence-integration + flagging + audit layer is
  the value.**" (Hand them the one-pager.)

## 5. Demo case talk tracks (the 10-case industry set)

| # | Case (click the pill) | Why chosen | What to notice | Claims | Does NOT claim |
|---|---|---|---|---|---|
| 1 | **Captopril + atorvastatin → Reperfusion arrhythmia** | corroborated serious-rare | model ranks it LOW; FAERS PRR ~580 + RQ6 agree | "evidence converges on a tail risk worth review" | not causation; not a probability |
| 2 | **Folic Acid + Allopurinol → Ischaemic nephropathy** | corroborated serious-rare | strong FAERS PRR; clean (non-malignancy) | "independent corroboration of a serious-rare risk" | not a verified DDI; needs expert review |
| 3 | **Diazepam + Citalopram → Congenital pulmonary hypertension** | corroborated serious-rare | serious event, FAERS signal | "surfaced + corroborated for triage" | not diagnosis/treatment |
| 4 | **Doxorubicin + rituximab → DLBCL recurrent** | flagged confounding | PRR ~582 **but** confounding flag on | "we flag likely indication confounding" | not a DDI claim despite the big number |
| 5 | **pegfilgrastim + Prednisone → T-cell lymphoma recurrent** | flagged confounding | oncology/supportive-care + cancer event | "transparent about disease/treatment confounding" | not causation |
| 6 | **Amlodipine + Mirtazapine → GI mucosal necrosis** | thin evidence | internal flag, **no** FAERS/label/PubMed | "we show when external evidence is absent" | does not overstate a weak signal |
| 7 | **Teriparatide + Vitamin D → Endometrial cancer metastatic** | no-drop non-graph | biologic scored without a fake graph; representation-limited | "no-drop coverage of non-structural drugs" | score is representation-limited, not reliable here |
| 8 | **Vitamin D + Atenolol → Stoma site haemorrhage** | recovered representation | Stage-4 recovered graph; reduced confidence | "representation integrity with provenance" | recovery is data-quality, NOT a predictive gain |
| 9 | **Aspirin + Alendronate → Tendon necrosis** | control-purity surprise | item we called 'no signal' has FAERS PRR ~84 | "the evidence layer catches our own blind spots" | not adjudicated; flags for review |
| 10 | **Calcium Chloride + Sodium Chloride → Weight increased** | common-label workload | common, low-severity, ranks high everywhere | "shows why the serious-rare filter exists" | routine; not a priority alert |

## 6. Objection handling

- **"Is this a clinical decision system?"** No. It is decision-**support** for evidence review and
  triage. It does not make or recommend clinical decisions; a clinician/PV expert always decides.
- **"Are the scores probabilities?"** No — they are **uncalibrated ranking signals**. We say so on
  every card. Calibration is on the roadmap, gated on a gold-standard set.
- **"Has this been clinically validated?"** Not yet. It's built on the real TWOSIDES/FAERS evidence
  base; clinical validation (expert adjudication, external + prospective) is the explicit next phase.
- **"Why trust it if the model isn't a detector yet?"** You're not trusting the model — you're trusting
  the **evidence**. The model only prefilters candidates; the value is FAERS/label/PubMed/internal
  integration + confounding flags + provenance, which are verifiable, not black-box.
- **"What's the value if it doesn't replace clinicians?"** Speed and consistency: it compresses
  hours of manual multi-source evidence-gathering per pair into one auditable screen, and elevates the
  serious-rare risks that get buried — so experts spend time judging, not hunting.
- **"How is this different from a drug-interaction database?"** Databases list *known* interactions;
  we **surface candidate signals** (including rare/serious and non-graph drugs), bring **live
  disproportionality + literature** evidence together, **flag confounding/uncertainty**, and produce
  an **audit trail** — a review workflow, not a static lookup.
- **"What data sources does it use?"** Internal: TWOSIDES associations, RQ6 disproportionality
  (PRR/IC025), a full-data no-drop model. External (free, cached): **openFDA FAERS**, **openFDA drug
  labels**, **PubMed**. Licensed sources (MedDRA/UMLS/commercial DBs) are **reserved, not scraped**.
- **"What would a pilot look like?"** A small, scoped pilot: your PV/safety reviewers run ~20–30 of
  your real drug pairs through the tool, judge usefulness/time saved, and we measure agreement +
  evidence sufficiency (we already have a 28-candidate pilot protocol + reviewer materials ready).

## 7. Buyer-specific closings (15 sec each)
- **Pharma PV team:** "Faster, auditable serious-rare signal review across your co-medication space —
  with confounding flagged before it reaches a signal-management meeting."
- **Hospital medication-safety team:** "Surface the rare serious risks in a patient's med list that
  static checkers bury, with the evidence and the caveats attached — review triage, not alert noise."
- **Clinical pharmacy group:** "A triage front-end that elevates serious-rare interactions and hands
  the pharmacist the evidence + provenance to decide quickly."
- **Drug-interaction database vendor:** "A candidate-signal + representation-integrity engine that
  extends your coverage to rare/serious and non-graph drugs, with provenance for curation."
- **Investor / advisor:** "An evidence-integration moat in a safety-critical workflow, built on an
  honest, CI-gated research base with a clear validation path toward a detector/CDS — we're raising
  support to build the gold-standard evaluation set that unlocks that path."

## 8. Demo checklist
- **Run:** `python scripts/run_product_demo.py`  → **URL:** `http://127.0.0.1:8077`
- **Health check:** `GET http://127.0.0.1:8077/health` → expect `status: ok`, `fulldata_model_loaded: true`, `n_drugs: 1916`.
- **Backup cases** (if a pill fails): **Folic Acid + Allopurinol** (corroborated), **Aspirin +
  Alendronate** (control-purity surprise), **Calcium Chloride + Sodium Chloride** (common workload).
- **Screenshots to capture:** (1) dashboard + workflow banner; (2) ranked risk cards; (3) serious-rare
  toggle on; (4) expanded evidence drawer (FAERS PRR + provenance); (5) confounding case with the
  warning; (6) exported HTML report.
- **State these limitations honestly:** scores are uncalibrated ranking signals (not probabilities);
  the model ranks serious-rare events weakly — it's a **prefilter**, the evidence layer is the value;
  FAERS is a statistical signal, not proof; external evidence is populated for the curated/candidate
  pairs; **not clinically validated; not a clinical decision system.**

## 9. The ask
Close with ONE concrete ask, matched to the audience:
- **Advisor feedback** on positioning + the evidence-first framing,
- a **pilot partner** (a PV/safety team to run their real pairs),
- **clinical reviewer introductions** for the adjudication pilot,
- **access to better evidence sources** (FAERS-pro / licensed labels / interaction DBs),
- or **investment / support for the validation phase** (gold-standard set → calibration → external validation).
> "What I'd value most from you today is **[the matched ask]** — to take this from an honest
> evidence-review assistant toward a validated serious-rare DDI detector."

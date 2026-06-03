# DDI Risk Explorer — Sales One-Pager (v0)

**AI-assisted pharmacovigilance evidence review & drug-drug-interaction risk triage.**

> A safety reviewer enters a drug pair and, in seconds, gets a ranked shortlist of serious, rare
> adverse-event risks — each one pre-assembled with **FAERS disproportionality, drug-label and
> literature pointers, internal signals, provenance, and explicit confounding/uncertainty flags** —
> then exports a safety-review report. We compress hours of manual evidence-gathering into one screen.

## The problem
Pharmacovigilance and medication-safety teams must investigate drug-pair adverse-event risks across
**fragmented sources** — FAERS, drug labels, literature, internal signal stats — by hand. The rare,
serious co-medication risks that matter most are exactly the ones conventional frequency-filtered
checkers **drop**, and manual evidence assembly per pair is slow and inconsistent.

## What we do (the value is the evidence layer)
DDI Risk Explorer is an **evidence-aggregation and triage engine**:
1. **Search a drug pair** (or a medication list).
2. **Rank serious-rare risks** — a triage prefilter over the full, no-drop label space (every
   reachable adverse event, every drug — including non-graph biologics/electrolytes — never silently dropped).
3. **Open the evidence drawer** — FAERS co-reports + computed PRR/ROR, drug-label / PubMed pointers,
   internal disproportionality (PRR/IC025), and full **provenance** for every number.
4. **See the caveats up front** — uncertainty, **indication-confounding flags**, and
   representation limits, so a reviewer trusts the right signals and discounts the wrong ones.
5. **Export a safety-review report** for the file.

**Positioning:** the ML model is a *triage prefilter*; the product's defensible value is the
**evidence integration + flagging + provenance** that makes a reviewer faster and more consistent —
not a black-box score.

## Proof points (from the live 10-case demo)
- **Corroborated serious-rare risk surfaced:** Captopril + atorvastatin → an arrhythmia event the
  model would bury, but FAERS PRR ≈ 580 + an internal signal converge — the engine brings it together.
- **Honest confounding flag:** Doxorubicin + rituximab → "lymphoma recurrent" shows a huge FAERS PRR,
  and the engine **flags it as likely indication confounding** (shared cancer treatment, not a DDI) —
  a trust feature competitors lack.
- **Catches its own blind spots:** an item the internal pipeline labeled "no signal" is re-flagged
  when external FAERS evidence disagrees — a built-in safety net.
- **No-drop coverage:** scores non-graph biologics/electrolytes via non-structural features (no fake
  molecular graphs), clearly marked representation-limited.

## Buyers
Pharma pharmacovigilance teams · hospital medication-safety teams · clinical pharmacy · DDI database
vendors · regulatory/scientific-affairs. **Value:** faster, more consistent, auditable serious-rare
risk review; nothing rare or serious silently dropped; every recommendation traceable.

## What it IS / what it is NOT
**IS:** a decision-**support** evidence-review & triage assistant with an auditable trail, honest
uncertainty, and no-drop coverage.
**IS NOT:** a validated clinical decision system; a diagnosis or treatment recommendation; a
calibrated probability; a replacement for clinician/expert judgement; a regulated/deployed device.
Model scores are **uncalibrated ranking signals**; FAERS disproportionality is a **statistical
signal, not proof of causation**; external keyword hits are weak until read. Expert review required.

## Try it
`python scripts/run_product_demo.py` → http://127.0.0.1:8077 — pick any of the 10 curated cases or
enter a drug pair, open the evidence drawer, and export a report.

## Where this is going (roadmap, gated on validation)
Probability **calibration** → richer clinical semantics & **higher-signal serious-rare modeling** →
a **gold-standard evaluation set** (expert-adjudicated, in progress) → **external validation** →
clinician-in-the-loop study. Detector / clinical-decision-support claims are made **only after** the
matching validation exists (see `clinical_decision_system_roadmap.md`). Today's honest, sellable
claim is the evidence-review & triage assistant — and that stands on its own.

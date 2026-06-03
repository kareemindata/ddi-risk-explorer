# Reviewer Outreach Message + Instruction Checklist (Pilot v0.1)

Sendable materials to recruit and brief two independent reviewers for the 28-candidate adjudication
pilot. Research only — not clinical care, no patient-specific decision, no diagnosis/treatment.

---

## Part A — Outreach message (email/DM ready)

> **Subject:** Invitation — short research pilot: expert review of drug–drug-interaction evidence
>
> Hi [Name],
>
> I'm building a research **evaluation set of serious, rare drug–drug-interaction (DDI) adverse
> events**, and I'd be grateful for your expert review as one of two independent reviewers on a
> small pilot.
>
> **What it is.** ~**28 candidate signals** (a drug pair → a side effect). For each, I've pre-assembled
> an evidence packet — observed co-reports (TWOSIDES), pharmacovigilance disproportionality
> (FAERS PRR/IC025), and drug-label / PubMed pointers — plus a short guide. You judge how well the
> evidence supports a real serious-rare DDI, on a simple form.
>
> **Time.** About **3–6 minutes per candidate** (~**1.5–3 hours total**), whenever suits you. You can
> stop and resume.
>
> **Important.** This is a **research pilot only**. It is **not clinical care**, **no patient-specific
> decision is being made**, and there is **no diagnosis or treatment advice** involved. There are **no
> patient identifiers** — the materials are aggregate drug-pair / adverse-event evidence packets. A
> second reviewer assesses each candidate independently; a senior adjudicator resolves any
> disagreements.
>
> **Ideal background** (any one): clinical pharmacist, pharmacovigilance specialist, medication-safety
> physician, clinical pharmacologist, or senior pharmacy resident with DDI experience.
>
> If you're willing, just reply and I'll send the guide, the form, and the packets, with a one-page
> checklist. I'd welcome your feedback on the materials too — that's part of the pilot.
>
> Thank you very much,
> [Your name / role / affiliation]

---

## Part B — One-page instruction checklist (send with the materials)

**You'll receive:** the reviewer guide, the adjudication form (`adjudication_form_v0_1.csv`), the
allowed-values list, the evidence packets (one Markdown file per candidate), and the subset list
(`reviewer_pilot_candidate_subset_v0_1.csv`).

**Before you start**
- [ ] Read `adjudication_reviewer_guide_v0_1.md` once (≈10 min) — especially *why FAERS ≠ causality*,
      *why the model score is not evidence*, and *why "unsupported controls" are not true negatives*.
- [ ] Skim the allowed values for each field.
- [ ] Review **independently** — please don't discuss candidates with the other reviewer during the pilot.

**For each of the 28 candidates**
- [ ] Open its packet: `adjudication_package_v0_1/packets/<candidate_id>.md`.
- [ ] Read the candidate, internal evidence, **external evidence**, representation, and reviewer questions.
- [ ] Decide and record in the form row for that `candidate_id`:
      - [ ] `adjudication_status` — confirmed / probable / possible / unsupported / insufficient_evidence
      - [ ] `evidence_grade_final` — A / B / C / D / U
      - [ ] `confidence` — low / medium / high
      - [ ] `ddi_specificity` — definite / probable / possible / unlikely / unclear
      - [ ] `confounding_risk` — low / medium / high (set **high** for cancer/disease-progression
            events with an oncology or supportive-care drug — likely shared indication, not a DDI)
      - [ ] `evidence_sources_used`, `rationale`, `reviewer_notes`, `review_date`, `reviewer_id`
- [ ] **Rationale is required** when you choose confirmed, probable, or unsupported.
- [ ] It is fine — and expected — to choose **insufficient_evidence** when the packet doesn't let you decide.
- [ ] Note your **time** for the candidate and any packet/form confusion (free text in `reviewer_notes`).

**When done**
- [ ] Save your form as `reviewer_1_completed_form.csv` (or `reviewer_2_…`) and return it.
- [ ] Send brief **feedback**: Was the packet clear? Was the evidence enough? What was missing? Any
      form fields to add/clarify?

**Please do NOT**
- [ ] Do not change the provisional grade in the packet (it's input, not your output).
- [ ] Do not treat the model score or a keyword match as proof — verify before relying on it.
- [ ] Do not coordinate answers with the other reviewer.

**Guardrails:** research/methodology validation only; not a gold standard; not clinical care; no
patient data. Your judgements + a second reviewer's, reconciled by a senior adjudicator, are what
create labels later — never code.

---

## Coordinator notes (not for reviewers)
- Assign two reviewers per candidate and record them in
  `adjudication_package_v0_1/adjudication_tracking_v0_1.csv`.
- When both forms return, run:
  `python scripts/ingest_adjudication_reviews_v0_1.py --reviewer1 r1.csv --reviewer2 r2.csv`
  → QC report, agreement table, consensus queue. Do NOT create final labels until both reviews pass
  QC, disagreements are reviewed, and consensus / senior adjudication is complete.

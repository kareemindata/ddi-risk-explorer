# Phase 5.75 — Biological Justification (Deliverable 3)

> No code. Provenance 2026-06-28. Reviewed against molecular pharmacology / clinical pharmacology /
> toxicology. Careful language: these are *mechanistic hypotheses for how DDI risk SIGNALS may be
> mediated*; we never assert in-vivo bond formation or clinical causality.

## Why labels cannot be the knowledge source
An observed side effect (MedDRA PT) is a **clinical endpoint**, the noisy bottom of the causal chain
and subject to reporting bias. Many distinct mechanisms converge on one label (e.g. "rhabdomyolysis"
arises from CYP3A4-mediated statin accumulation, from additive myotoxins, from electrolyte
disturbance). One mechanism diverges into many labels (CYP3A4 inhibition → dozens of substrate-specific
events). So a label is a **many-to-many, lossy projection** of mechanism. Routing on labels mixes
unrelated biology and splits related biology — biologically unjustified.

## The two mechanism classes that actually generate clinical DDIs
1. **Pharmacokinetic (PK) — shared ADME machinery.** Drug A alters drug B's exposure:
   - **CYP450 competition/inhibition/induction** (3A4, 2D6, 2C9, 2C19, 1A2): the dominant clinical DDI
     mechanism. Inhibitor + substrate → ↑substrate exposure → dose-dependent toxicity.
   - **Transporters** (P-gp/ABCB1, OATP1B1, BCRP): altered absorption/distribution/elimination.
   - **UGT / phase-II** conjugation competition.
   *Routing key:* each drug's **enzyme/transporter substrate & inhibitor/inducer role** (drug-intrinsic).
2. **Pharmacodynamic (PD) — shared target/pathway.** Additive or opposing action:
   - **hERG / QT** (many non-cardiac drugs prolong QT) → torsade.
   - **Serotonergic** tone (SSRIs+MAOIs+triptans) → serotonin syndrome.
   - **Coagulation** cascade (anticoagulants+antiplatelets+NSAIDs) → bleeding.
   - **CNS depression** (opioids+benzodiazepines+alcohol) → respiratory depression.
   *Routing key:* each drug's **molecular targets and the pathways those targets belong to**
   (drug-intrinsic).

## Why this explains the Phase-5.5M failure precisely
Structural similarity ≠ shared enzyme/target:
- **False negatives of structure:** ketoconazole and ritonavir are structurally very different yet
  both potent CYP3A4 inhibitors → a structure router never connects them; a mechanism router does.
- **False positives of structure:** two close analogues can be metabolised by different enzymes or
  hit different receptors → structure routes them together wrongly.
So a fingerprint/anchor router (5.5M) cannot recover the PK/PD axis even in principle; its failure is
**expected**, not surprising — and is itself evidence that the *mechanism* axis (untested) is the
scientifically correct one.

## Where knowledge must NEVER flow (biological guardrails)
- Never label→label (endpoints are not causes).
- Never along **indication confounding** masquerading as mechanism: **malignancy = 41% of serious-rare
  labels** (Phase 5.5M) — these co-report because patients share the cancer, not because the drugs
  interact. A mechanism router must exclude/flag indication-confounded labels or it will "succeed" for
  the wrong reason.
- Never via **pair-level DDI assertions** (answer-key leakage on a drug-disjoint cold split).
- Never from structure alone (proven insufficient).

## Honest biological caveats (do not oversell)
- TWOSIDES O is a **reporting-biased spontaneous-report signal**, not adjudicated mechanism. Even a
  perfect mechanism router predicts *observed-signal structure*, not clinical truth.
- Mechanism annotations themselves are incomplete/curated with bias (well-studied drugs over-annotated).
- Many serious-rare events are **idiosyncratic** (HLA-linked hypersensitivity, idiosyncratic DILI) with
  **no shared-enzyme/target mechanism** — for these, routing is biologically inapplicable and should
  predict "no mechanism," not a false route.

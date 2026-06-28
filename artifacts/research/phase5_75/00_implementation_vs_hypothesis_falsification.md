# Phase 5.75 — What Phases 5 / 5.5M Actually Falsified (document this FIRST)

> Chief-Scientist blueprint. **No code, no training, no paper edits in this phase.** Provenance
> 2026-06-28. Grounded in the committed empirical record (Phases 2–5.5M) + DDI pharmacology.

## The distinction that governs the entire phase
Phases 5 and 5.5M did **not** falsify the original hypothesis. They falsified **two specific
implementations** of it:

| # | implementation tested | mechanism of "transfer" | result | what it did NOT test |
|---|---|---|---|---|
| 1 | **Frequency-layer transfer** (M9) | copy the common-head trunk into rarer heads, grouped by **frequency band** | UNSUPPORTED (M9−M3 serious-rare CI⊇0; **hurts** common micro-AP −0.063) | any mechanism; transfer was label-frequency-keyed |
| 2 | **Molecular-feature / anchor transfer** (MB1/MB2) | augment with fingerprints/descriptors; route serious-rare labels to **structurally similar** common-label logits | UNSUPPORTED (verdict C; MB2−MB1≈0, gate→0; MB1 no held-out gain over ASL) | mechanism; transfer was **structural-similarity-keyed** |

Both keyed transfer on the **wrong variable** (frequency, then molecular structure). Neither tested
**mechanism-aware knowledge routing**, where the routing key is the *biological mechanism* a drug pair
acts through.

## Why this distinction is not a rhetorical escape hatch — it has a causal explanation
Clinically important DDIs are almost never a direct **A × B chemical reaction in vivo** (a claim we
explicitly forbid). They are overwhelmingly:
- **Pharmacokinetic (PK):** one drug changes the other's *exposure* by competing for a **shared
  metabolic enzyme or transporter** — CYP3A4/2D6/2C9/1A2, UGTs, P-glycoprotein, OATP. (e.g.
  clarithromycin inhibits CYP3A4 → ↑ simvastatin → rhabdomyolysis.)
- **Pharmacodynamic (PD):** both drugs act on a **shared target or pathway**, additively or
  antagonistically — hERG (QT prolongation), serotonergic tone (serotonin syndrome), the coagulation
  cascade (bleeding), the GABA/CNS axis (sedation).

**Therefore structural similarity is a poor proxy for the true mechanism variable.** Two structurally
*dissimilar* drugs can both be CYP3A4 substrates; two near-*identical* drugs can hit different targets.
This is **exactly why Phase 5.5M failed**: it equated *molecular = mechanism*, and that equation is
false for PK/PD interactions. The load-bearing variables are **enzyme substrate/inhibitor/inducer
status and target/pathway membership**, not fingerprints.

## Consequence for this phase
The hypothesis can only be honestly re-tested if "mechanism" is operationalised as **PK/PD
shared-enzyme/target/pathway membership** — which is **not present in TWOSIDES or derivable from
SMILES** and must come from **external, drug-intrinsic biomedical knowledge**. The rest of this
blueprint redesigns the hypothesis around that correction and pre-registers a scientific test of
whether the dataset can support it at all (`13_mechanism_recoverability_probe_PREREGISTERED.md`).

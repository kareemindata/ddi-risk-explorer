# Don't Drop the Tail: Disproportionality-Aware, Severity-Weighted Long-Tailed Learning for Drug–Drug Interaction Side Effects

*Working manuscript (v0). All quantitative claims trace to committed artifacts in this
repository; where a single-seed development value and a multi-seed confidence interval disagree,
the multi-seed CI is authoritative.*

---

## Abstract

Polypharmacy drug–drug interaction (DDI) side-effect prediction is an extreme long-tailed,
multi-label problem in which the clinically most important events — serious, rare adverse
reactions — are precisely those that conventional pipelines discard. The standard practice of
deleting low-frequency labels (e.g. a frequency cut at ≥200 occurrences) removes 58–63% of the
TWOSIDES label space, including the entire serious/severe/fatal tail, while inflating
row-weighted metrics. We argue this is not data cleaning but a clinical-safety decision in
disguise, and we build a **full-data, no-drop** system that retains all 211,989 drug pairs and
all 12,725 reachable side-effect labels, representing non-graph-encodable drugs (biologics,
vaccines, electrolytes, fixed-dose combinations) through multi-modal features rather than
deleting them. We evaluate, under a hard cold-drug inductive split and with multi-seed
confidence intervals, (i) imbalance-aware losses, (ii) frequency-stratified decoupled heads with
transfer initialization, (iii) lexical label semantics, and (iv) intermediate-source
representation recovery. Our central findings are deliberately and rigorously **negative or
unresolved**: asymmetric loss (ASL) improves tail preservation over BCE; transfer-initialized
stratified heads recover starved tail-head signal and lead on aggregate metrics that survive
multi-seed testing (common AUPRC, Precision@15); but the **serious-rare clinical-tail
superiority between the two strongest models is statistically unresolved** (paired Δ confidence
intervals include zero; seed winners flip), lexical label semantics is net-harmful, and a
controlled representation-recovery experiment yields a **predictive null**. An operating-point
analysis confirms the model's scores are uncalibrated ranking signals at the serious-rare noise
floor (expected calibration error 0.14–0.28; global top-K retrieval is 100% common-band). The
contribution is therefore methodological: a reproducible, CI-gated, audit-controlled pipeline
that preserves and triages rare serious DDI signals honestly, and an explicit evidence/validation
pathway — including an expert-adjudication protocol and external pharmacovigilance corroboration —
from no-drop triage toward a future validated serious-rare DDI detector.

---

## 1. Introduction

Drug–drug interactions are a major source of preventable adverse drug events. Large
spontaneous-report resources such as **TWOSIDES** (derived from the FDA Adverse Event Reporting
System) quantify, for ~211,989 drug pairs, the side effects co-reported above chance, across
12,725 named MedDRA terms. The label-frequency distribution spans four orders of magnitude, and
the conventional response is to keep only frequent labels. We make three observations that
motivate this work:

1. **Deletion is a safety decision.** A ≥200-frequency cut removes 58–63% of labels while
   retaining ~99% of positive rows; row-weighted metrics improve, but the deleted labels include
   the serious/severe/fatal events (cancers, organ failure, fatal arrhythmias) that occur at
   frequency 1. Calling these "outliers" mislabels a clinical-safety choice as data cleaning.
2. **Non-graph drugs are not noise.** Biologics, vaccines, peptides, electrolytes, and fixed-dose
   combinations cannot be encoded as small-molecule graphs, but they participate in real,
   serious interactions. Dropping them (≈25% of pairs in a graph-only design) silently narrows
   the clinical scope.
3. **The tail is hard, and honesty about that is the contribution.** At a realistic cold-drug
   inductive split, serious-rare performance sits at the noise floor. A tier-1 contribution here
   is not a single accuracy headline but a **rigorous, reproducible, audit-controlled
   methodology** that never lets the tail hide behind a macro average.

We organize the work around seven research questions (RQ1 auditability, RQ2 thresholding, RQ3
outlier framing, RQ4 benchmark sufficiency, RQ5 long-tail modeling, RQ6 disproportionality, RQ7
severity-weighted evaluation) and answer each with computed evidence rather than assertion.

---

## 2. Related work

**Long-tailed multi-label learning.** Re-weighting and re-sampling, focal loss (Lin et al.,
2017), asymmetric loss (Ben-Baruch et al., 2021), and distribution-balanced loss (Wu et al.,
2020) address head/tail imbalance; decoupling representation from classifier learning (Kang et
al., 2020) motivates frequency-stratified heads. **Molecular representation.** GINE-style graph
encoders represent small molecules; nothing graph-based represents biologics or mixtures, which
prior DDI work typically excludes. **Pharmacovigilance.** Disproportionality statistics — PRR
(Evans et al., 2001), ROR, and the Bayesian IC/IC025 (Norén et al.) — are the standard signal-
detection bars; we use them both as an inclusion criterion (RQ6) and as independent external
corroboration. Our work differs in *refusing the deletion shortcut* and in *gating every claim
on multi-seed confidence intervals and an explicit validation pathway.*

---

## 3. Data and problem formulation

We ingest the version-pinned TWOSIDES release (42.9M associations) through a Phase-0 audit gate
that rejects unfit data (a broken cached copy is rejected; the pinned release passes — RQ1). After
RxNorm→SMILES resolution (PubChem/DrugBank) and an RDKit QC gate, the inventory is **1,916 drugs**
(1,499 with validated molecular graphs; 417 non-graph: 178 unresolved small molecules, 99
biologics, 62 combinations, 58 inorganic/electrolytes, 20 vaccines). The modeling dataset is the
full **211,989 unique pairs × 12,725 reachable labels**; duplicate (pair, side-effect) rows are
binarized. Labels are assigned to frequency bands from **training** prevalence (common ≥200, mid
50–200, rare 10–50, extreme 1–10, absent 0→routed to extreme), and to severity categories
(mild→fatal) via an auditable keyword map. The primary split is a **cold-drug inductive split**
(15% of drugs held out → test): train 119,810 / valid 38,139 / test 54,040 pairs — generalization
to *unseen* drugs. A random split is used only as a sanity check.

---

## 4. Methods

### 4.1 Full-data no-drop multi-modal model
Each drug is represented by a fused embedding: a **frozen GINE molecular-graph** branch where a
structure exists, plus a learned **RxNorm-id** embedding, a **name-token** EmbeddingBag, a
**drug-category** embedding, and explicit **modality flags**; the graph slot is zeroed (not
faked) for non-graph drugs. A pair is scored from `[r1, r2, |r1−r2|, r1·r2]` through an MLP head
over the full 12,725-label space (`MultiModalDrugModel`). This lets the system predict for *every*
drug — including biologics and electrolytes via non-structural modalities — with no pair or label
deleted.

### 4.2 Losses and stratified heads
We compare BCE, weighted-BCE, focal, **asymmetric loss (ASL)**, and distribution-balanced loss
(Stage 2). For decoupling, `StratifiedMultiModalModel` adds parallel band-specific heads over a
shared pair representation; **transfer initialization** (Stage 3B) warm-starts the starved
mid/rare/extreme head trunks from the trained common head, leaving the final classifiers fresh
(bias-leak-guarded). Stage 3C adds a lexical MedDRA-name (char-n-gram TF-IDF → LSA) label-semantic
projection.

### 4.3 Multi-seed protocol
Training/optimization are fixed (AdamW lr 1e-3 / wd 1e-5, batch 4096, ASL γ⁻=4/γ⁺=1/clip=0.05,
40-epoch / patience-5 early stopping; 3B two-phase 15/4→warm-start→30/5). We retrain the two
serious contenders on **5 seeds** (42/123/456/789/1000); only training/init randomness varies.
Confidence intervals are Student-t two-sided 95%; model-vs-model contrasts are paired (3B−ASL).
A unified evaluation protocol computes per-label AP once; "absent" labels are kept as a separate
untrainable band (not folded into extreme); serious-rare = severity∈{serious,severe,fatal} ∧
band∈{rare,extreme}.

### 4.4 Intermediate-source representation recovery (Stage 4)
For the 417 non-graph drugs we attempt class-appropriate recovery via RxNav ingredient
normalization, PubChem/ChEMBL (exact-name + `molecule_type` gated) structure mapping, UniChem
cross-reference, and DailyMed; biologics/electrolytes are explicitly **not** forced into fake
graphs. Recovered single graphs and mean-pooled component graphs are inserted via the same frozen
GINE encoder, and a controlled 2×2 experiment ({current, recovered} × {ASL, 3B}) re-tests under
the identical multi-seed protocol.

### 4.5 Metrics
Per-band macro-AUPRC, serious-rare AUPRC, macro/micro AUPRC, Recall@15/Precision@15, AP-threshold
counts, expected calibration error (ECE)/Brier, and disproportionality (PRR/ROR/IC025).

---

## 5. Results

### 5.1 Thresholding and outlier framing (RQ2, RQ3)
A ≥200 cut deletes 58–63% of labels including the entire serious tail; its high common-band macro
is computed over the retained slice only and predicts none of the deleted labels. ~one-third of
the deleted labels are strong PRR/IC025 disproportionality signals (RQ6), so frequency is a
scientifically weaker inclusion rule than disproportionality.

### 5.2 No-drop feasibility and loss selection (RQ5, Stage 1–2)
Full-data no-drop modeling is feasible: the multi-modal hybrid keeps every pair and label.
Weighted-BCE is rejected (micro collapse 0.135 vs 0.350 — unstable). **ASL** improves tail
preservation over BCE and is selected as the conservative clinical-tail baseline.

### 5.3 Stratified heads and transfer (Stage 3)
Stratified heads from scratch (3A) are under-signaled (rare/extreme heads starved). **Transfer
initialization (3B)** recovers that signal 4–5× and is the strongest aggregate architecture.
Lexical label semantics (3C) is **net-harmful** to the tail (275 serious-rare labels helped, 546
hurt) — lexical name overlap aligns with clinical relatedness only sometimes (cancer families)
and otherwise injects noise.

### 5.4 Multi-seed confidence intervals (the central result)
Across 5 seeds:

| Model | Common | Rare | Extreme | Serious-Rare | Macro | Micro | P@15 |
|---|---|---|---|---|---|---|---|
| Stage 2 ASL | 0.0656±0.0053 | 0.0014±0.0004 | 0.0008±0.0002 | **0.0008±0.0002** | 0.0294±0.0023 | 0.3249±0.0181 | 0.6724±0.0015 |
| Stage 3B transfer | 0.0709±0.0053 | 0.0020±0.0014 | 0.0011±0.0004 | **0.0015±0.0012** | 0.0320±0.0021 | 0.3105±0.0265 | 0.6748±0.0006 |

The paired serious-rare difference is **Δ(3B−ASL) = +0.0007, 95% CI [−0.0006, +0.0020] — includes
zero**, and seed-by-seed winners **flip** (3B 4 / ASL 1; 3B's mean inflated by one high-variance
seed). Rare and extreme paired CIs also include zero. **Conclusion: ASL-vs-3B clinical-tail
superiority is statistically unresolved.** Reported separately, 3B is significantly better on
**common** (+0.0053) and **Precision@15** (+0.0023), with macro marginal; **micro and Recall@15
are not stable wins** (micro point-estimate leans ASL). ASL is retained as the conservative
clinical-tail baseline on **stability** grounds (serious-rare std 0.0002 vs 3B 0.0010), not proven
superiority.

### 5.5 Representation recovery (Stage 4)
Recovery is honest and class-aware: **5/178** true-mapping-failure drugs become genuine single
graphs, **27/62** combinations become component-graph sets; 58 electrolytes and 119
biologics/vaccines remain non-graph (no fake graphs). Coverage improves with the no-drop invariant
intact (both-graph pairs 157,889→161,346; reachable labels 12,503→12,520; serious-rare reachability
+2). Of the remaining unresolved drugs, **142 are scientifically unavoidable** (biologics/polymers/
proteins, confirmed by ChEMBL molecule_type) and 58 are improvable mapping gaps. A controlled 2×2
experiment (5 seeds) yields a **predictive null**: serious-rare/rare/extreme paired CIs include
zero for both ASL and 3B; common/micro are not degraded. Recovery is a **representation-quality /
auditability** gain, not a predictive gain. (A correction is reported transparently: an initial run
mis-counted single-graph recoveries because fuzzy ChEMBL search matched biologics to unrelated
small molecules; exact-name + molecule_type gating reduced 67→5.)

### 5.6 Calibration and operating-point triage (RQ7)
On the held-out test set, mean predicted score ≈0.22 vs true positive rate ≈0.015 (rare/extreme
predict ~0.14 where observed ≈0.0001); **ECE 0.14–0.28** — expected, since ASL deliberately
distorts the probability scale for imbalance. Global top-K retrieval is **100% common-band**
(serious-rare Recall@K = 0; true serious-rare labels rank ~7,000–12,000 globally). The serious-rare
**restricted** ranking is the usable view but low (Recall@15 ≈0.02, @50 ≈0.07). A naive global-top-K
review-priority heuristic collapses (100% one bucket); a revised heuristic ranking by the serious-
rare-restricted score is validated (top decile **2.18× enriched** for a true serious-rare event vs
a 2.6% base). **Scores are uncalibrated ranking signals, not probabilities.**

### 5.7 External corroboration and a gold-standard pathway
We assemble a 335-candidate serious-rare evaluation pool (not yet a gold standard) and corroborate
each against **openFDA FAERS, drug labels, and PubMed** (licensed MedDRA/UMLS/commercial DBs
reserved). FAERS disproportionality discriminates the design: provisional positives carry a PRR≥2
signal at **0.525** vs **0.095** for unsupported controls and 0.0 for hard negatives. Two honest
caveats emerge: 30/80 positives are malignancy events whose high PRR likely reflects **indication
confounding**, and 19/200 unsupported controls carry an unexpected external signal and require
reclassification. A dual-reviewer adjudication protocol + ingestion/QC harness are prepared;
no final labels are produced by code.

---

## 6. Discussion

The work's value is its **discipline**. Every superiority claim is gated on multi-seed confidence
intervals; honest negatives (3A under-signaled, 3C lexical-harmful) and an unresolved central
comparison are reported as evidence, not buried. The recurring theme — across multi-seed CIs, the
Stage-4 experiment, calibration, and global-top-K retrieval — is a single coherent truth:
**serious-rare DDI prediction at a realistic cold-drug split is at the noise floor.** This is not a
failure of the no-drop thesis; deletion *cannot* predict the tail at all, whereas the full-data
system at least preserves and triages it with severity-aware ranking and known-signal evidence.

The most defensible pipeline keeps the full label space, gates inclusion by disproportionality
(reliability) rather than frequency, weights evaluation by severity (importance), models the tail
with transfer-initialized decoupled heads, and reports per-band + severity-weighted metrics so the
tail can never hide behind a macro average.

---

## 7. Limitations

Single cold-drug split (delete-vs-keep pattern confirmed on a random split, but not a substitute
for external validation); frozen-feature / head-level experiments (the GINE encoder is not
fine-tuned); lexical-only label semantics (MedDRA names, no definitions/UMLS relations);
extreme serious-rare sparsity (≈2 train positives per extreme label) makes tail metrics fragile;
low absolute AUPRC in the honest inductive regime; uncalibrated scores; and an evaluation set that
is not yet expert-adjudicated. External corroboration uses free public sources only and is subject
to FAERS reporting bias and indication confounding.

---

## 8. Conclusion and future work

Full-data, no-drop, severity-aware modeling of long-tailed DDI side effects is feasible and
preserves the serious-rare signals that frequency deletion discards. Under multi-seed confidence
intervals, asymmetric loss is the most stable conservative clinical-tail baseline and transfer-
initialized stratified heads are the strongest aggregate architecture on the metrics that survive
seeds, but **serious-rare superiority between them is statistically unresolved**, lexical semantics
is insufficient, and intermediate-source representation recovery is a data-quality gain with **no
seed-stable predictive effect**. The contribution is a reproducible, CI-gated, audit-controlled
methodology and an explicit pathway from no-drop pharmacovigilance triage toward a validated
serious-rare DDI detector. Future work, each gated on multi-seed CIs: a **gold-standard serious-rare
evaluation set** (expert adjudication, in progress), **rich clinical label semantics** (MedDRA
hierarchy / UMLS / biomedical encoders), **encoder fine-tuning**, **probability calibration**
(isotonic/Platt), and **external/prospective validation**.

---

## Reproducibility

All results derive from committed artifacts: Phase-0 data card and provenance; the full-data RQ5
dataset, representation map, and band index; per-stage metrics (Stage 1–3C); multi-seed summary /
pairwise / stability / per-label AP and sanity (5 seeds, clean); the Stage-4 recovery report,
manifest, and controlled-experiment tables; the calibration/triage (`product_eval/`) artifacts;
and the gold-standard candidate pool, external-evidence summary, and adjudication harness.
Materialization, training, and evaluation scripts, model checkpoints, and the synthesis generators
are included. Git identity and commit history provide the audit trail.

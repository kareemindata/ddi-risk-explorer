# Keep the Fatal Few: Disproportionality-Aware, Severity-Weighted, Full-Data Learning of Long-Tailed Drug–Drug-Interaction Side Effects

*IEEE-format manuscript (v1). Every quantitative value traces to a committed artifact in this
repository and is reproducible from the named file. Where a single-seed development value and a
multi-seed confidence interval disagree, **the multi-seed CI is authoritative** and the
disagreement is footnoted as a known RNG-state effect, not a transcription error.*

**Author:** Kareem Khaled. Prepared as a full research manuscript for IEEE submission.

---

## Abstract

Polypharmacy drug–drug-interaction (DDI) side-effect prediction on TWOSIDES is an extreme
long-tailed, multi-label problem in which the clinically most important events — serious, rare
adverse reactions — are precisely those that conventional pipelines discard. The standard practice
of deleting low-frequency labels (a frequency cut at ≥200 occurrences) removes 58–63% of the
TWOSIDES label space, *including the entire serious/severe/fatal tail*, while inflating
row-weighted metrics computed only over the retained slice. We argue this is not data cleaning but
a clinical-safety decision in disguise, and we build a **full-data, no-drop** system that retains
all 211,989 drug pairs and all 12,725 reachable side-effect labels, representing non-graph-encodable
drugs (biologics, vaccines, electrolytes, fixed-dose combinations) through multi-modal features
rather than deleting them. Under a hard cold-drug inductive split and **multi-seed confidence
intervals (5 seeds)**, we evaluate (i) imbalance-aware losses, (ii) frequency-stratified decoupled
heads with transfer initialization, (iii) lexical label semantics, and (iv) intermediate-source
representation recovery. Our central findings are deliberately and rigorously **negative or
unresolved**: asymmetric loss (ASL) lifts serious-rare band AUPRC ≈ 3.4× over BCE *(single-seed
development)*; transfer-initialized stratified heads recover starved tail-head signal ≈ 4–5× over
from-scratch heads *(single-seed development)* and lead on the aggregate metrics that survive
multi-seed testing (common AUPRC, Precision@15); but the **serious-rare clinical-tail superiority
between the two strongest models is statistically unresolved under multi-seed testing** (paired Δ
confidence intervals include zero, seed winners flip), lexical label
semantics is net-harmful, and a controlled representation-recovery experiment yields a **predictive
null**. An operating-point analysis confirms the scores are uncalibrated ranking signals at the
serious-rare noise floor (expected calibration error 0.14–0.28; global top-K retrieval is 100%
common-band). The contribution is therefore methodological: a reproducible, CI-gated, audit-
controlled pipeline that preserves and triages rare serious DDI signals honestly, plus an explicit
evidence/validation pathway — expert-adjudication protocol and external pharmacovigilance
corroboration — from no-drop triage toward a future validated serious-rare DDI detector. Under the
field-standard balanced/frequent-label protocol, the same model is competitive with prior work,
exceeding the foundational Decagon result (matched-protocol macro-AUROC 0.900 / macro-AUPRC 0.908 vs
0.872 / 0.832) while remaining below specialized tensor-factorization methods.

**Index Terms** — drug–drug interaction, pharmacovigilance, long-tailed learning, multi-label
classification, asymmetric loss, decoupled classifiers, disproportionality analysis, TWOSIDES,
graph neural networks, model calibration, severity-weighted evaluation.

---

## I. Introduction

Drug–drug interactions are a major source of preventable adverse drug events. The TWOSIDES
resource [1], mined from the FDA Adverse Event Reporting System (FAERS), quantifies for ≈211,989
drug pairs the side effects co-reported above chance across 12,725 named MedDRA [15] terms. The
label-frequency distribution spans four orders of magnitude, and the conventional response — in DDI
side-effect modeling [2], [3] and long-tailed learning practice alike — is to keep only frequent
labels. We make three observations that motivate this work.

1. **Deletion is a safety decision, not data cleaning.** A ≥200-frequency cut removes 58–63% of
   labels while retaining ≈99% of positive rows; row-weighted metrics improve, but the deleted
   labels include the serious/severe/fatal events (cancers, organ failure, fatal arrhythmias) that
   occur at frequency 1. In our committed run the threshold-delete arm evaluates **0** serious-rare
   labels (serious-rare AUPRC = NaN) versus 771 for the full-data arm (§VI-A). Calling the deleted
   labels "outliers" mislabels a clinical-safety choice as preprocessing.
2. **Non-graph drugs are not noise.** Biologics, vaccines, peptides, electrolytes, and fixed-dose
   combinations cannot be encoded as small-molecule graphs, but they participate in real, serious
   interactions. A graph-only design drops ≈25.5% of pairs (§VI-A, arm D), silently narrowing the
   clinical scope.
3. **The tail is hard, and honesty about that is the contribution.** At a realistic cold-drug
   inductive split, serious-rare performance sits at the noise floor. The tier-1 contribution is
   not a single accuracy headline but a **rigorous, reproducible, audit-controlled methodology**
   that never lets the tail hide behind a macro average and never converts a statistical signal
   into a clinical claim by code.

We organize the work around seven research questions — RQ1 auditability, RQ2 thresholding, RQ3
outlier framing, RQ4 benchmark sufficiency, RQ5 long-tail modeling, RQ6 disproportionality, RQ7
severity-weighted evaluation — and answer each with computed evidence rather than assertion. The
narrative motivation for each RQ is provided in the companion document; this paper reports the
evidence.

---

## II. Related Work

**Polypharmacy DDI side-effect prediction.** Decagon [2] models polypharmacy side effects as a
multi-relational link-prediction problem over a protein–drug–side-effect graph; DeepDDI [3]
predicts interaction types from structural similarity profiles. Both, and most successors (including
tensor-factorization methods that report ≈0.97 AUROC/AUPRC), restrict the label space to frequent
side effects and the drug space to structurally encodable molecules. Equally important — and rarely
foregrounded — is their **evaluation protocol**: scores are reported over ≈963–964 frequent
side-effect types with **balanced 1:1 negative sampling** (base rate 0.5) under a **transductive**
split. That protocol makes the headline AUPRC numbers attractive but optimistic: a balanced test set
removes the very class imbalance that dominates the real problem, and a transductive split never
tests unseen drugs. **Our work differs by refusing the label/drug restrictions** (we keep every
reachable label and every drug, and treat the deletion shortcut itself as the object of study —
RQ2/RQ3) **and by evaluating under the full natural imbalance and a cold-drug inductive split.** For
a comparable number we also re-score our model under the field's own balanced/frequent-label
protocol (§VI-H), where it exceeds the foundational Decagon result while remaining below the
specialized factorization SOTA.

**Long-tailed and imbalanced multi-label learning.** Re-weighting and re-sampling, focal loss [5],
asymmetric loss (ASL) [4], and distribution-balanced loss [6] address head/tail imbalance.
Decoupling representation learning from classifier learning [7] — the observation that a good
representation can be paired with a re-balanced classifier — motivates our frequency-stratified
heads. Deep long-tailed learning surveys [8] frame these as competing inductive biases; we adopt
ASL and decoupled heads and, crucially, **gate every comparison on multi-seed confidence
intervals**, which long-tailed papers rarely do for the extreme tail.

**Molecular representation.** GIN [10] and its edge-aware pre-trained variant (GINE) [9] encode
small molecules; nothing graph-based represents biologics or mixtures, which prior DDI work
typically excludes. We use a *frozen* GINE branch and route non-graph drugs through non-structural
modalities (§IV-A).

**Pharmacovigilance signal detection.** Disproportionality statistics — the proportional reporting
ratio (PRR) [11], the reporting odds ratio (ROR) [12], and the Bayesian confidence propagation
neural network information component IC/IC025 [13], [14] (see also [25]) — are the standard signal-
detection bars. We use them both as a scientific inclusion criterion (RQ6) and as independent
external corroboration (§VI-G), while stating explicitly that disproportionality is a statistical
signal, not proof of causation.

---

## III. Data and Problem Formulation

We ingest the version-pinned TWOSIDES release through a Phase-0 audit gate (RQ1) that rejects unfit
data: a broken cached copy is rejected, the pinned release passes, and the decision is recorded in
`phase0_data_card.json`. After RxNorm [16]→SMILES resolution (PubChem [17] / DrugBank [19]) and an
RDKit [20] QC gate (`smiles_qc.py`), the drug inventory is **1,916 drugs**:

| Class | Count | Graph-encodable |
|---|---|---|
| Validated molecular graph | 1,499 | yes |
| Unresolved small molecule | 178 | no (mapping gap) |
| Biologic / macromolecule | 99 | no (not a small molecule) |
| Fixed-dose combination | 62 | no (multi-component) |
| Inorganic / electrolyte | 58 | no (no informative graph) |
| Vaccine | 20 | no |
| **Total** | **1,916** | **1,499 / 417** |

The modeling dataset is the full **211,989 unique pairs × 12,725 reachable labels**; duplicate
(pair, side-effect) rows are binarized. Labels are assigned to frequency bands from **training**
prevalence (common ≥200, mid 50–200, rare 10–50, extreme 1–10, **absent** 0 → kept as a separate
untrainable band, *not* folded into extreme), and to severity categories (mild→fatal) via an
auditable keyword map (`severity.py`). The primary split is a **cold-drug inductive split** (15% of
drugs held out → test): **train 119,810 / valid 38,139 / test 54,040 pairs** — generalization to
*unseen* drugs (`rq5_train_val_test_split.csv`). A random split is used only as a sanity check
(`*_random` artifacts). **serious-rare** is defined as severity ∈ {serious, severe, fatal} ∧ band ∈
{rare, extreme}; 771 such labels are evaluable on the full-data arm.

---

## IV. Methods

### A. Full-data no-drop multi-modal model

Each drug is represented by a fused embedding (`MultiModalDrugModel` in `research/multimodal.py`):
a **frozen GINE** [9] molecular-graph branch where a structure exists, plus a learned **RxNorm-id**
embedding, a **name-token** `EmbeddingBag`, a **drug-category** embedding, and explicit **modality
flags**. For non-graph drugs the graph slot is **zeroed, not faked**, and the modality flag records
the absence. A pair is scored from `[r1, r2, |r1−r2|, r1·r2]` through an MLP head over the full
12,725-label space. This lets the system predict for *every* drug — including biologics and
electrolytes via non-structural modalities — with no pair or label deleted (the "no-drop"
mechanism). The graph-only configuration (arm D) is retained as an **ablation**, never the system.

### B. Losses and stratified heads

On the full label space we compare BCE, weighted-BCE, focal [5], **ASL** [4], and
distribution-balanced loss [6] (Stage 2). For decoupling [7], `StratifiedMultiModalModel` adds
parallel band-specific heads over a shared pair representation. **Transfer initialization (Stage
3B)** warm-starts the starved mid/rare/extreme head *trunks* from the trained common head, leaving
the final classifiers fresh and zero-biased; a bias-leak guard verifies the final rare classifier
is not copied from the common head (`PASS` recorded in `rq5_stage3b_metrics.json`). Stage 3C adds a
lexical MedDRA-name label-semantic projection (char-n-gram TF-IDF → LSA), with a learned semantic
scale.

### C. Multi-seed protocol

Optimization is fixed: AdamW [23] (lr 1e-3, wd 1e-5), batch 4096, ASL γ⁻=4 / γ⁺=1 / clip=0.05,
40-epoch budget with patience-5 early stopping; Stage 3B is two-phase (common-head pretrain →
warm-start → stratified fine-tune). We retrain the two serious contenders (Stage-2 ASL single head,
Stage-3B transfer) on **5 seeds** (42 / 123 / 456 / 789 / 1000); only training/initialization
randomness varies, the cold-drug split is fixed. Confidence intervals are Student-t two-sided 95%;
model-vs-model contrasts are **paired** (3B−ASL). A unified evaluation computes per-label AP once;
the absent band is kept separate.

### D. Intermediate-source representation recovery (Stage 4)

For the 417 non-graph drugs we attempt **class-appropriate** recovery via RxNav ingredient
normalization, PubChem/ChEMBL [18] (exact-name + `molecule_type`-gated) structure mapping, UniChem
cross-reference, and DailyMed. Biologics and electrolytes are explicitly **not** forced into fake
graphs. Recovered single graphs and mean-pooled component graphs are inserted through the same
frozen GINE encoder, and a controlled **2×2 experiment** ({current, recovered} × {ASL, 3B}) re-tests
under the identical multi-seed protocol.

### E. Metrics

Per-band macro-AUPRC, serious-rare AUPRC, macro/micro AUPRC, Recall@15 / Precision@15, AP-threshold
counts (labels with AP>0.05/0.1/0.2), expected calibration error (ECE) and Brier score [24] for the
operating-point analysis, and disproportionality (PRR [11] / ROR [12] / IC025 [14]) for RQ6 and
external corroboration. **All AUPRC values are reported with their evaluation denominator** (number
of labels evaluated, number of serious-rare labels evaluated) so that aggregate numbers across arms
with different label spaces are never silently compared.

---

## V. Experimental Setup

All Stage 1–4 runs execute on a single NVIDIA GeForce RTX 3070 Laptop GPU. Representative cost: the
full-data ASL arm trains in 8 epochs / 44.6 s / 4.14 GB at ≈3.97 M parameters; the heaviest arm
(distribution-balanced loss) runs 26 epochs / 116.9 s. Per-arm epochs, best validation loss,
runtime, memory, and parameter counts are committed in `rq5_full_metrics.json → costs`. The
multi-seed runs and their per-label AP, raw, sanity, pairwise, stability, and serious-rare-seed
tables are committed under `artifacts/research/rq5/rq5_multiseed_*`.

---

## VI. Results

### A. Thresholding and outlier framing (RQ2, RQ3) — and the denominator caveat

Stage-1/2 single-seed results on the cold split (`rq5_full_metrics.json`):

| Arm | Labels eval. | Serious-rare eval. | Common AP | Rare AP | Serious-rare AP | Macro AP | Micro AP | P@15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A — threshold-delete (≥200, BCE) | 4,684 | **0** | 0.0714 | — | **NaN** | **0.0714** | 0.3513 | 0.6740 |
| B — id/name/cat (BCE) | 10,773 | 771 | 0.0511 | 0.00067 | 0.00072 | 0.0227 | 0.3327 | 0.6750 |
| C — hybrid (BCE) | 10,773 | 771 | 0.0701 | 0.00093 | 0.00060 | 0.0312 | 0.3502 | 0.6762 |
| D — graph-only ablation (BCE) | 10,565 | 724 | 0.0664 | 0.00111 | 0.00074 | 0.0302 | 0.3449 | 0.6906 |
| E — hybrid + **ASL** | 10,773 | 771 | 0.0649 | **0.00390** | **0.00203** | 0.0304 | 0.3372 | 0.6695 |
| F — hybrid + weighted-BCE | 10,773 | 771 | 0.0688 | 0.00077 | 0.00056 | 0.0305 | **0.1348** | 0.5218 |
| G — hybrid + focal | 10,773 | 771 | 0.0724 | 0.00257 | 0.00148 | 0.0330 | 0.3430 | 0.6743 |
| H — hybrid + DB-loss | 10,773 | 771 | 0.0641 | 0.00110 | 0.00076 | 0.0287 | 0.3345 | 0.6755 |

> **Denominator caveat (critical for honest reading).** Arm A's macro-AP (0.0714) is *higher* than
> the full-data ASL macro (0.0304) **only because it is averaged over 4,684 retained labels with
> serious-rare AUPRC undefined (0 serious-rare labels evaluated)**, whereas the full-data arms
> average over 10,773 labels including 771 serious-rare labels. Arm A predicts **none** of the
> deleted tail and reports a `missed_serious_rate` of 0.967. The two macros are **not comparable**;
> the higher number is the artifact of a smaller, easier denominator, which is exactly RQ3's point.

Roughly one-third of the deleted labels are strong PRR/IC025 disproportionality signals (RQ6), so
**frequency is a scientifically weaker inclusion rule than disproportionality**.

### B. No-drop feasibility and loss selection (RQ5, Stage 1–2)

Full-data no-drop modeling is feasible: the multi-modal hybrid (arm C) is the best keep-all BCE
configuration, and the graph-only ablation (arm D) achieves a *higher Precision@15* (0.6906) only
by dropping 25.5% of pairs (88,201 train / 40,973 test) and 47 serious-rare labels — coverage paid
for in scope. Weighted-BCE (arm F) is **rejected**: micro-AP collapses to 0.135 vs 0.337
(unstable). **ASL** (arm E) lifts serious-rare AUPRC to 0.00203 — **≈3.4× over the BCE hybrid**
(0.00060) and ≈2.8× over id/name/cat — and raises the count of rare labels with AP>0.05 from 1 to
**44** (and AP>0.2 from 0 to 9). ASL is selected as the conservative clinical-tail baseline. Focal
(arm G) is a close sensitivity, not selected.

### C. Stratified heads and transfer (Stage 3, single-seed)

`rq5_stage3{a,b,c}_metrics.json` (cold, single seed):

| Stage | Common | Rare | Extreme | Serious-rare | Macro | Micro |
|---|---:|---:|---:|---:|---:|---:|
| 2 — ASL single head | 0.0649 | 0.00390 | 0.00197 | 0.00203 | 0.0304 | 0.3372 |
| 3A — stratified, **from scratch** | 0.0606 | 0.00049 | 0.00025 | 0.00038 | 0.0268 | 0.3333 |
| 3B — stratified, **transfer-init** | 0.0739 | 0.00233 | 0.00113 | 0.00166 | 0.0336 | 0.3411 |
| 3C — 3B + **lexical semantics** | 0.0738 | 0.00042 | 0.00021 | 0.00036 | 0.0326 | 0.3420 |

Stratified heads from scratch (3A) are **under-signaled** (rare/extreme heads starved of positive
signal). **Transfer initialization (3B) recovers that signal ≈4–5× *relative to 3A*** (rare
0.00049→0.00233 = 4.8×; serious-rare 0.00038→0.00166 = 4.4×; extreme 0.00025→0.00113 = 4.5×) and is
the strongest aggregate architecture. Lexical label semantics (3C) is **net-harmful** to the tail
(275 serious-rare labels helped, 546 hurt; `rq5_stage3c_helped_nothelped.csv`), collapsing
serious-rare to 0.00036 — *below 3A* — because lexical name overlap aligns with clinical relatedness
only sometimes (cancer families) and otherwise injects noise.

> **Single-seed ⇄ multi-seed footnote (1/2).** At this single development seed, Stage-2 ASL
> serious-rare (0.00203) *exceeds* Stage-3B (0.00166). The multi-seed estimate (§VI-D) reverses the
> direction (3B 0.0015 > ASL 0.0008). This is a known RNG-state effect (isolated-seed vs sequential
> initialization changes the fragile tail; the stable metrics reproduce); the multi-seed CI is
> authoritative. The "4–5× recovery" claim is **3A→3B**, never Stage-2→3B.

### D. Multi-seed confidence intervals — the central result (RQ5)

Across 5 seeds (`rq5_multiseed_summary.csv`, `_pairwise.csv`, `_stability.csv`):

| Metric | Stage-2 ASL (mean±95% CI) | Stage-3B transfer (mean±95% CI) | Paired Δ (3B−ASL) | Verdict |
|---|---|---|---|---|
| Common | 0.0656±0.0053 | 0.0709±0.0053 | +0.0053 ± 0.0046 | **3B (CI excl. 0)** |
| Mid | 0.0025±0.0005 | 0.0033±0.0010 | +0.0008 ± 0.0011 | unresolved |
| Rare | 0.0014±0.0004 | 0.0020±0.0014 | +0.0006 ± 0.0015 | unresolved |
| Extreme | 0.0008±0.0002 | 0.0011±0.0004 | +0.0003 ± 0.0004 | unresolved |
| **Serious-rare** | **0.0008±0.0002** | **0.0015±0.0012** | **+0.0007 ± 0.0013** | **UNRESOLVED** |
| Macro | 0.0294±0.0023 | 0.0320±0.0021 | +0.0026 ± 0.0022 | 3B (marginal) |
| Micro | 0.3249±0.0181 | 0.3105±0.0265 | −0.0144 ± 0.0232 | unresolved (leans ASL) |
| Recall@15 | 0.1430±0.0009 | 0.1435±0.0002 | +0.0005 ± 0.0009 | unresolved |
| Precision@15 | 0.6724±0.0015 | 0.6748±0.0006 | +0.0023 ± 0.0013 | **3B (CI excl. 0)** |

The paired serious-rare difference **includes zero**, and seed-by-seed winners **flip** (3B 4 / ASL
1; 3B's mean is inflated by one high-variance seed, 1000: 0.0031 vs its own 0.0007–0.0018). Rare and
extreme paired CIs also include zero. **Conclusion: ASL-vs-3B clinical-tail superiority is
statistically unresolved.** 3B is significantly better only on **common** and **Precision@15**
(macro marginal); micro and Recall@15 are not stable wins (micro point-estimate leans ASL). ASL is
retained as the conservative clinical-tail baseline on **stability** grounds (serious-rare std
0.0002 vs 3B 0.0010), *not* on proven superiority.

### E. Representation recovery (Stage 4) — a predictive null

Recovery is honest and class-aware (`stage4_recovery_report.*`): **5/178** true-mapping-failure
drugs become genuine single graphs, **27/62** combinations become component-graph sets; 58
electrolytes and 119 biologics/vaccines remain non-graph (no fake graphs). Coverage improves with
the no-drop invariant intact (both-graph pairs 157,889→161,346; reachable labels 12,503→12,520;
serious-rare reachability +2). Of the remaining unresolved drugs, **142 are scientifically
unavoidable** (biologics/polymers/proteins, confirmed by ChEMBL `molecule_type`) and 58 are
improvable mapping gaps. A controlled 2×2 experiment (5 seeds) yields a **predictive null**:
serious-rare/rare/extreme paired CIs include zero for both ASL and 3B; common/micro are not
degraded. **Recovery is a representation-quality / auditability gain, not a predictive gain.**

> **Transparency correction.** An initial run mis-counted single-graph recoveries (67) because a
> fuzzy ChEMBL search matched biologics (e.g. Filgrastim, Enoxaparin) to unrelated small molecules.
> Exact-name + `molecule_type=="Small molecule"` gating plus a polymer/enzyme name guard reduced
> this to the correct **5**. The error was surfaced and fixed *before* the result was committed.

### F. Calibration and operating-point triage (RQ7)

On the held-out test set, mean predicted score ≈0.22 vs true positive rate ≈0.015 (rare/extreme
predict ≈0.14 where observed ≈0.0001); **ECE 0.14–0.28** — expected, since ASL deliberately
distorts the probability scale for imbalance. Global top-K retrieval is **100% common-band**
(serious-rare Recall@K = 0; true serious-rare labels rank ≈7,000–12,000 globally). The serious-rare
**restricted** ranking is the usable view but low (Recall@15 ≈0.02, @50 ≈0.07). A naive global-top-K
review-priority heuristic collapses to a single bucket; a revised heuristic ranking by the
serious-rare-restricted score is validated — its top decile is **2.18× enriched** for a true
serious-rare event versus a 2.6% base rate (`phase4_priority_thresholds.json`,
`phase4_report.md`). **Scores are uncalibrated ranking signals, not probabilities.**

### G. External corroboration and a gold-standard pathway

We assemble a **335-candidate** serious-rare evaluation pool (explicitly *not yet* a gold standard)
and corroborate each against **openFDA FAERS, drug labels, and PubMed** [21] (licensed
MedDRA/UMLS/commercial DBs reserved, not scraped). FAERS disproportionality **discriminates the
design**: provisional positives carry a PRR≥2 signal at **0.525** vs **0.095** for unsupported
controls and **0.0** for hard negatives. Two honest caveats emerge: **30/80 positives are
malignancy events** whose high PRR likely reflects **indication confounding** (shared disease/
treatment, not a DDI), and **19/200 unsupported controls** carry an unexpected external signal and
require reclassification. A dual-reviewer adjudication protocol and an ingestion/QC harness are
prepared; **no final labels are produced by code.**

### H. Comparison to prior work under a matched evaluation protocol

Our default evaluation (all 12,725 labels, full natural class imbalance, base rate ≈ 0.016) is
deliberately harsher than, and not directly comparable to, the field-standard protocol of Decagon [2]
and tensor-factorization successors, which evaluate **frequent side effects only** (≈963–964 types)
with **balanced 1:1 negative sampling** (base rate 0.5) in a **transductive** setting. To enable an
honest, comparable number, we re-score our full-data multi-modal ASL model — trained on the warm
(transductive) split — under that exact protocol (`run_benchmark_protocol.py`): restricting to
frequent labels and, per label, evaluating all positives against an equal number of sampled
negatives (mean ± std over five negative-sampling seeds).

| Method | Setting | #labels | macro-AUROC | macro-AUPRC |
|---|---|---:|---:|---:|
| Decagon [2] (published) | balanced 1:1, transductive | 964 | 0.872 | 0.832 |
| Tensor-factorization SOTA (published) | balanced 1:1, transductive | 963 | ≈0.98 | ≈0.97 |
| **Ours (matched protocol)** | balanced 1:1, transductive | 964 (top-frequency) | **0.900 ± 0.000** | **0.908 ± 0.000** |
| **Ours (matched protocol)** | balanced 1:1, transductive | 3,472 (freq ≥ 500) | **0.941 ± 0.000** | **0.942 ± 0.000** |

Under the field's own protocol, our general multi-modal model **exceeds the foundational Decagon
result** (macro-AUROC 0.900 vs 0.872; macro-AUPRC 0.908 vs 0.832) while remaining below the
specialized tensor-factorization SOTA (≈0.97). **Two honesty caveats are essential.** (i) This is a
*protocol-matched* comparison on our own version-pinned TWOSIDES curation, **not** a reproduction on
an identical benchmark; absolute numbers depend on the exact label/drug set, so it is *indicative*,
and a same-dataset re-run of the baselines is future work. (ii) The comparison concerns only the
*frequent-label, balanced, transductive* slice; our contribution is that we **additionally** report
the full 12,725-label space (including the serious-rare tail) and the inductive cold-drug split — the
settings the field excludes by construction (§VI-A, §VI-D). The low absolute serious-rare cold AUPRC
elsewhere in this paper is therefore not a deficit relative to the field; it measures a strictly
harder problem the field does not attempt.

---

## VII. Discussion

The work's value is its **discipline**. Every superiority claim is gated on multi-seed confidence
intervals; honest negatives (3A under-signaled, 3C lexical-harmful) and an unresolved central
comparison are reported as evidence, not buried. The recurring theme — across the multi-seed CIs,
the Stage-4 experiment, the calibration audit, and global-top-K retrieval — is a single coherent
truth: **serious-rare DDI prediction at a realistic cold-drug split is at the noise floor.** This is
*not* a failure of the no-drop thesis. Deletion *cannot predict the tail at all*; the full-data
system at least preserves and triages it with severity-aware ranking and known-signal evidence.

The most defensible pipeline therefore keeps the full label space, gates inclusion by
disproportionality (reliability) rather than frequency, weights evaluation by severity (importance),
models the tail with transfer-initialized decoupled heads, and reports per-band + severity-weighted
metrics so the tail can never hide behind a macro average.

---

## VIII. Limitations

Single cold-drug split (the delete-vs-keep pattern is confirmed on a random split, but that is not
a substitute for external validation); frozen-feature / head-level experiments (the GINE encoder is
not fine-tuned); lexical-only label semantics (MedDRA names, no definitions / UMLS relations);
extreme serious-rare sparsity (≈2 train positives per extreme label) makes tail metrics fragile;
low absolute AUPRC in the honest inductive regime; uncalibrated scores; and an evaluation set that
is **not yet expert-adjudicated**. External corroboration uses free public sources only and is
subject to FAERS reporting bias and indication confounding.

---

## IX. Conclusion and Future Work

Full-data, no-drop, severity-aware modeling of long-tailed DDI side effects is feasible and
preserves the serious-rare signals that frequency deletion discards. Under multi-seed confidence
intervals, asymmetric loss is the most stable conservative clinical-tail baseline and
transfer-initialized stratified heads are the strongest aggregate architecture on the metrics that
survive seeds, but **serious-rare superiority between them is statistically unresolved**, lexical
semantics is insufficient, and intermediate-source representation recovery is a data-quality gain
with **no seed-stable predictive effect**. The contribution is a reproducible, CI-gated,
audit-controlled methodology and an explicit pathway from no-drop pharmacovigilance triage toward a
validated serious-rare DDI detector. Future work, each gated on multi-seed CIs: a **gold-standard
serious-rare evaluation set** (expert adjudication, in progress); **rich clinical label semantics**
(MedDRA hierarchy / UMLS / biomedical encoders — the highest-value lever, since lexical failed);
**encoder fine-tuning**; **probability calibration** (isotonic/Platt); and **external/prospective
validation**.

---

## Reproducibility

All results derive from committed artifacts: the Phase-0 data card and provenance
(`phase0_data_card.json`, `twosides_provenance.json`); the full-data RQ5 dataset, representation
map, and band index (`rq5_full_pairs_dataset.csv`, `rq5_drug_representation_map.csv`,
`rq5_full_label_band_index.csv`); per-stage metrics (`rq5_full_metrics.json`,
`rq5_stage3{a,b,c}_metrics.json`); the multi-seed summary / pairwise / stability / per-label-AP /
sanity tables (`rq5_multiseed_*`); the Stage-4 recovery report, manifest, and 2×2 experiment
tables; the calibration/triage artifacts (`product_eval/`); and the candidate pool, external-
evidence summary, and adjudication harness. Materialization, training, and evaluation scripts,
checkpoints, and synthesis generators are included. Figures 1–3 and Tables 1–3 are rendered from
the committed CSVs by `scripts/render_paper_figures.py`. Git identity and commit history provide
the audit trail.

---

## References

[1] N. P. Tatonetti, P. P. Ye, R. Daneshjou, and R. B. Altman, "Data-driven prediction of drug
effects and interactions," *Sci. Transl. Med.*, vol. 4, no. 125, p. 125ra31, 2012,
doi: 10.1126/scitranslmed.3003377.

[2] M. Zitnik, M. Agrawal, and J. Leskovec, "Modeling polypharmacy side effects with graph
convolutional networks," *Bioinformatics*, vol. 34, no. 13, pp. i457–i466, 2018,
doi: 10.1093/bioinformatics/bty294.

[3] J. Y. Ryu, H. U. Kim, and S. Y. Lee, "Deep learning improves prediction of drug–drug and
drug–food interactions," *Proc. Natl. Acad. Sci. USA*, vol. 115, no. 18, pp. E4304–E4311, 2018.

[4] T. Ridnik, E. Ben-Baruch, N. Zamir, A. Noy, I. Friedman, M. Protter, and L. Zelnik-Manor,
"Asymmetric loss for multi-label classification," in *Proc. IEEE/CVF Int. Conf. Comput. Vis.
(ICCV)*, 2021, pp. 82–91.

[5] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object
detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017.

[6] T. Wu, Q. Huang, Z. Liu, Y. Wang, and D. Lin, "Distribution-balanced loss for multi-label
classification in long-tailed datasets," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2020.

[7] B. Kang, S. Xie, M. Rohrbach, Z. Yan, A. Gordo, J. Feng, and Y. Kalantidis, "Decoupling
representation and classifier for long-tailed recognition," in *Proc. Int. Conf. Learn. Represent.
(ICLR)*, 2020.

[8] Y. Zhang, B. Kang, B. Hooi, S. Yan, and J. Feng, "Deep long-tailed learning: A survey," *IEEE
Trans. Pattern Anal. Mach. Intell.*, vol. 45, no. 9, pp. 10795–10816, 2023,
doi: 10.1109/TPAMI.2023.3268118.

[9] W. Hu, B. Liu, J. Gomes, M. Zitnik, P. Liang, V. Pande, and J. Leskovec, "Strategies for
pre-training graph neural networks," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.
(GINE edge-aware convolution.)

[10] K. Xu, W. Hu, J. Leskovec, and S. Jegelka, "How powerful are graph neural networks?," in
*Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.

[11] S. J. W. Evans, P. C. Waller, and S. Davis, "Use of proportional reporting ratios (PRRs) for
signal generation from spontaneous adverse drug reaction reports," *Pharmacoepidemiol. Drug Saf.*,
vol. 10, no. 6, pp. 483–486, 2001, doi: 10.1002/pds.677.

[12] K. J. Rothman, S. Lanes, and S. T. Sacks, "The reporting odds ratio and its advantages over
the proportional reporting ratio," *Pharmacoepidemiol. Drug Saf.*, vol. 13, no. 8, pp. 519–523,
2004, doi: 10.1002/pds.1001.

[13] A. Bate, M. Lindquist, I. R. Edwards, S. Olsson, R. Orre, A. Lansner, and R. M. De Freitas,
"A Bayesian neural network method for adverse drug reaction signal generation," *Eur. J. Clin.
Pharmacol.*, vol. 54, no. 4, pp. 315–321, 1998, doi: 10.1007/s002280050466.

[14] G. N. Norén, A. Bate, R. Orre, and I. R. Edwards, "Extending the methods used to screen the
WHO drug safety database towards analysis of complex associations and improved accuracy for rare
events," *Stat. Med.*, vol. 25, no. 21, pp. 3740–3757, 2006.

[15] E. G. Brown, L. Wood, and S. Wood, "The medical dictionary for regulatory activities
(MedDRA)," *Drug Saf.*, vol. 20, no. 2, pp. 109–117, 1999.

[16] S. J. Nelson, K. Zeng, J. Kilbourne, T. Powell, and R. Moore, "Normalized names for clinical
drugs: RxNorm at 6 years," *J. Am. Med. Inform. Assoc.*, vol. 18, no. 4, pp. 441–448, 2011,
doi: 10.1136/amiajnl-2011-000116.

[17] S. Kim, J. Chen, T. Cheng, et al., "PubChem 2023 update," *Nucleic Acids Res.*, vol. 51,
no. D1, pp. D1373–D1380, 2023, doi: 10.1093/nar/gkac956.

[18] D. Mendez, A. Gaulton, A. P. Bento, et al., "ChEMBL: Towards direct deposition of bioassay
data," *Nucleic Acids Res.*, vol. 47, no. D1, pp. D930–D940, 2019, doi: 10.1093/nar/gky1075.

[19] D. S. Wishart, Y. D. Feunang, A. C. Guo, et al., "DrugBank 5.0: A major update to the DrugBank
database for 2018," *Nucleic Acids Res.*, vol. 46, no. D1, pp. D1074–D1082, 2018,
doi: 10.1093/nar/gkx1037.

[20] G. Landrum, *RDKit: Open-Source Cheminformatics*. [Online]. Available: https://www.rdkit.org

[21] T. A. Kass-Hout, Z. Xu, P. Mohebbi, et al., "OpenFDA: An innovative platform providing access
to a wealth of FDA's publicly available data," *J. Am. Med. Inform. Assoc.*, vol. 23, no. 3,
pp. 596–600, 2016.

[22] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks,"
in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2017.

[23] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf.
Learn. Represent. (ICLR)*, 2019.

[24] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Mon. Weather
Rev.*, vol. 78, no. 1, pp. 1–3, 1950.

[25] E. P. van Puijenbroek, A. Bate, H. G. M. Leufkens, M. Lindquist, R. Orre, and A. C. G.
Egberts, "A comparison of measures of disproportionality for signal detection in spontaneous
reporting systems for adverse drug reactions," *Pharmacoepidemiol. Drug Saf.*, vol. 11, no. 1,
pp. 3–10, 2002, doi: 10.1002/pds.668.

*FAERS — U.S. FDA Adverse Event Reporting System (public resource). TWOSIDES/OFFSIDES [1].
Locators for [1]–[25] were verified against the publisher records; database resources
([17]–[19]) should be re-pinned to the exact edition used at camera-ready time.*

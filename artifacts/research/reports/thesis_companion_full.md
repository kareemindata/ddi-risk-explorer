# Thesis Companion — "Don't Drop the Tail": Full Details, Metrics, Artifacts, Stories, Validation & Differentiation

*Companion to `paper_ieee_dont_drop_the_tail.md`. This is the complete behind-the-paper record:
every metric with its denominator, every committed artifact and what it proves, the narrative
motivation behind each research question, the story behind each result (including the honest
negatives and the corrections), what still must be confirmed, exactly what a pharmacist must
validate, and what differentiates this research. All numbers trace to committed files; nothing here
upgrades a statistical signal to a clinical claim.*

**Reading rule applied throughout:** an AUPRC is meaningless without its denominator. Every
aggregate below carries *(labels evaluated / serious-rare labels evaluated)* so arms with different
label spaces are never silently compared.

---

## PART A — Complete Metrics Register

### A.1 Stage 1–2: full-data losses & ablations (cold split, single seed) — `rq5_full_metrics.json`

| Arm | Loss | Labels eval | SR eval | Common | Mid | Rare | Extreme | SR-AP | Macro | Micro | R@15 | P@15 | Missed-serious | Rare AP>0.05 / >0.1 / >0.2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** threshold-delete (≥200) | BCE | 4,684 | **0** | 0.0714 | — | — | — | **NaN** | **0.0714** | 0.3513 | 0.1428 | 0.6740 | 0.967 | 0/0/0 |
| **B** id/name/cat | BCE | 10,773 | 771 | 0.0511 | 0.00138 | 0.00067 | 0.00054 | 0.00072 | 0.0227 | 0.3327 | 0.1433 | 0.6750 | 0.966 | 3/1/0 |
| **C** hybrid (graph+id/name/cat) | BCE | 10,773 | 771 | 0.0701 | 0.00215 | 0.00093 | 0.00060 | 0.00060 | 0.0312 | 0.3502 | 0.1436 | 0.6762 | 0.968 | 1/1/0 |
| **D** graph-only ablation | BCE | 10,565 | 724 | 0.0664 | 0.00225 | 0.00111 | 0.00068 | 0.00074 | 0.0302 | 0.3449 | 0.1379 | **0.6906** | 0.969 | 6/2/0 |
| **E** hybrid + **ASL** ✅ | ASL | 10,773 | 771 | 0.0649 | 0.00531 | **0.00390** | 0.00197 | **0.00203** | 0.0304 | 0.3372 | 0.1420 | 0.6695 | 0.968 | **44/31/9** |
| **F** hybrid + weighted-BCE ❌ | wBCE | 10,773 | 771 | 0.0688 | 0.00189 | 0.00077 | 0.00044 | 0.00056 | 0.0305 | **0.1348** | 0.1078 | 0.5218 | 0.970 | 0/0/0 |
| **G** hybrid + focal | focal | 10,773 | 771 | 0.0724 | 0.00449 | 0.00257 | 0.00129 | 0.00148 | 0.0330 | 0.3430 | 0.1437 | 0.6743 | 0.970 | 21/7/1 |
| **H** hybrid + DB-loss | DB | 10,773 | 771 | 0.0641 | 0.00248 | 0.00110 | 0.00090 | 0.00076 | 0.0287 | 0.3345 | 0.1433 | 0.6755 | 0.969 | 7/1/0 |

**Absent band** (frequency 0, kept separate, never folded into extreme): **457 labels, 97
serious**. **D drops 25.5% of pairs** (88,201 train / 40,973 test vs 119,810 / 54,040). **Costs**
(`…json→costs`, NVIDIA RTX 3070 Laptop GPU): E = 8 ep / 44.6 s / 4.14 GB / 3.97 M params; H = 26 ep
/ 116.9 s; A = 9 ep / 12.9 s / 1.90 M params (only 4,684 outputs).

**Reads:** ASL lifts SR-AP **3.4× over C** (0.00203 vs 0.00060) and rare **4.2×**; the AP>0.05 rare
count jumps 1→44. Weighted-BCE is rejected on micro collapse. Graph-only's higher P@15 is bought by
dropping a quarter of the data. **Arm A's macro 0.0714 > E's 0.0304 is the denominator artifact, not
a win** (4,684 easy labels, 0 serious-rare, 96.7% of serious events missed).

### A.2 Stage 3: stratified heads & semantics (cold split, single seed) — `rq5_stage3{a,b,c}_metrics.json`

| Stage | Common | Mid | Rare | Extreme | SR-AP | Macro | Micro | R@15 | P@15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 — ASL single head | 0.0649 | 0.00531 | 0.00390 | 0.00197 | 0.00203 | 0.0304 | 0.3372 | 0.1420 | 0.6695 |
| 3A — stratified **scratch** | 0.0606 | 0.00142 | 0.00049 | 0.00025 | 0.00038 | 0.0268 | 0.3333 | 0.1397 | 0.6656 |
| 3B — stratified **transfer** | 0.0739 | 0.00426 | 0.00233 | 0.00113 | 0.00166 | 0.0336 | 0.3411 | 0.1433 | 0.6746 |
| 3C — 3B + **lexical sem.** | 0.0738 | 0.00211 | 0.00042 | 0.00021 | 0.00036 | 0.0326 | 0.3420 | 0.1436 | 0.6748 |

**3A→3B recovery (the "4–5×" claim):** rare ×4.8, serious-rare ×4.4, extreme ×4.5. Bias-leak guard
`PASS` on 3B and 3C. **3C lexical harm:** SR 0.00166→0.00036 (below 3A); 275 helped / 546 hurt;
learned semantic scale 0.116. *Single-seed only — superseded by §A.3 for ASL-vs-3B.*

### A.3 Multi-seed (5 seeds: 42/123/456/789/1000) — authoritative — `rq5_multiseed_*.csv`

| Metric | ASL (mean±95%CI) | 3B (mean±95%CI) | Δ(3B−ASL) | Δ CI ½-width | Verdict |
|---|---|---|---|---|---|
| Common | 0.0656±0.0053 | 0.0709±0.0053 | +0.0053 | 0.0046 | **3B** |
| Mid | 0.0025±0.0005 | 0.0033±0.0010 | +0.0008 | 0.0011 | unresolved |
| Rare | 0.0014±0.0004 | 0.0020±0.0014 | +0.0006 | 0.0015 | unresolved |
| Extreme | 0.0008±0.0002 | 0.0011±0.0004 | +0.0003 | 0.0004 | unresolved |
| **Serious-rare** | **0.0008±0.0002** | **0.0015±0.0012** | **+0.0007** | **0.0013** | **UNRESOLVED** |
| Macro | 0.0294±0.0023 | 0.0320±0.0021 | +0.0026 | 0.0022 | 3B (marginal) |
| Micro | 0.3249±0.0181 | 0.3105±0.0265 | −0.0144 | 0.0232 | unresolved (leans ASL) |
| Recall@15 | 0.1430±0.0009 | 0.1435±0.0002 | +0.0005 | 0.0009 | unresolved |
| Precision@15 | 0.6724±0.0015 | 0.6748±0.0006 | +0.0023 | 0.0013 | **3B** |

**Seed winners on serious-rare:** 3B 4 / ASL 1; 3B mean inflated by seed 1000 (0.0031 vs own
0.0007–0.0018). **Stability:** ASL SR-std 0.0002 vs 3B 0.0010 → ASL retained as the *stable*
baseline, not the *superior* one. **Only 3 metrics are seed-stable wins for 3B: common, macro
(marginal), Precision@15.**

> **Single-seed ⇄ multi-seed reconciliation (read once, applies everywhere).** §A.2 single-seed has
> ASL SR 0.00203 > 3B 0.00166; §A.3 multi-seed has 3B 0.0015 > ASL 0.0008. **Direction flips.** Cause:
> the extreme-tail AP is fragile (≈2 train positives/label); isolated-seed vs sequential
> initialization shifts it, while stable metrics reproduce exactly. **Multi-seed is authoritative.**
> Figures 2 (single-seed timeline) and 3 (multi-seed forest) therefore differ on the tail *by design*.

### A.4 Stage 4 representation recovery — `stage4_recovery_report.*`

Single-graph recoveries **5/178**; combination→component-graph **27/62**; remain non-graph: 58
electrolytes + 119 biologics/vaccines. Coverage: both-graph pairs 157,889→**161,346**; reachable
labels 12,503→**12,520**; serious-rare reachability **+2**. **142 scientifically unavoidable**
(ChEMBL `molecule_type`), 58 improvable. **2×2 × 5-seed experiment = predictive null** (SR/rare/
extreme CIs include 0; common/micro not degraded). **Correction logged:** fuzzy-ChEMBL false
positives 67→5 after exact-name + molecule_type gating.

### A.5 Calibration & triage (RQ7) — `product_eval/phase4_*`

Mean predicted ≈0.22 vs TPR ≈0.015; **ECE 0.14–0.28**; Brier reported per bin. Global top-K =
**100% common-band** (SR Recall@K=0). SR-restricted Recall@15 ≈0.02, @50 ≈0.07. Revised priority:
top decile **2.18× enriched** vs 2.6% base (p90/p50 in `phase4_priority_thresholds.json`).

### A.6 External corroboration (RQ6 fan-out) — `external_evidence_summary_v0.csv`, packets

335 candidates. FAERS PRR≥2 signal rate: **positives 0.525 / unsupported-controls 0.095 / hard-neg
0.0** (design discriminates). **30/80 positives = malignancy (indication confounding suspected);
19/200 controls carry unexpected signal → reclassify.** Sources: openFDA FAERS + drug labels +
PubMed (free). Licensed MedDRA/UMLS/commercial reserved.

---

## PART B — Artifact Register (what each file proves)

### B.1 Data & provenance (RQ1)
| Artifact | Proves |
|---|---|
| `phase0_data_card.json`, `twosides_provenance.json` | version-pinned ingest; broken cache rejected, pinned release accepted (auditability) |
| `rq5_drug_representation_map.csv` | 1,916 drugs routed to graph / id-name-cat / recovered; the no-drop routing table |
| `rq5_full_label_band_index.csv`, `rq5_reachable_labels.csv`, `rq5_unreachable_labels.csv` | band assignment from train prevalence; absent band kept separate (457/97 serious) |
| `rq5_train_val_test_split.csv` | cold-drug inductive split 119,810 / 38,139 / 54,040 |
| `rq5_exclusion_ledger.csv`, `rq5_excluded_pairs_ledger.csv` | every excluded item is logged, not silently dropped |

### B.2 Modeling evidence (RQ5)
| Artifact | Proves |
|---|---|
| `rq5_full_metrics.json` (+ `_random`) | Stage 1–2 arms A–H, costs, counts, denominators; loss selection |
| `rq5_stage2_loss_comparison.csv`, `rq5_stage2_selection.json` | ASL selection over BCE/wBCE/focal/DB |
| `rq5_stage3{a,b,c}_metrics.json`, `*_delta.csv`, `*_perlabel_ap.csv` | scratch starvation, transfer recovery, lexical harm |
| `rq5_stage3c_helped_nothelped.csv` | 275 helped / 546 hurt — the lexical-semantics negative |
| `rq5_multiseed_summary.csv` / `_pairwise.csv` / `_stability.csv` / `_serious_rare.csv` | the central CI result; paired deltas; seed-flip |
| `rq5_multiseed_perlabel_ap_{ASL,3B}_{seed}.csv` (10), `_raw.json`, `_sanity.json` | per-seed reproducibility + clean sanity gate |
| `rq5_full_perlabel_ap_*` (A–H) | per-label AP behind every band aggregate |

### B.3 Representation recovery (Stage 4)
| Artifact | Proves |
|---|---|
| `stage4_baseline_reconciliation.*` | 5-state taxonomy before any external call |
| `stage4_recovery_report.*`, `rq5_drug_graph_emb_recovered.npz` | 5 single / 27 component recoveries; 142 unavoidable; correction log |
| `stage4_run_experiment` outputs | 2×2 × 5-seed predictive null |

### B.4 Calibration / triage / product (RQ7 + productization)
| Artifact | Proves |
|---|---|
| `product_eval/phase4_report.md`, `phase4_priority_thresholds.json` | ECE 0.14–0.28; global-top-K all-common; 2.18× enriched priority |
| `artifacts/checkpoints/rq5_asl_fulldata.pt` + manifest | serving-materialized ASL (sanity matches committed: SR 0.0010, micro 0.3372) |
| `industry_demo_set_v0.json`, product `static/index.html` | 10-case PV-review demo (corroborated / confounding / thin / no-drop / recovered / control-surprise / common) |

### B.5 Evidence & gold-standard pathway (RQ6)
| Artifact | Proves |
|---|---|
| candidate pool v0, evidence packets v0 | 335-candidate internal pool (NOT a gold standard) |
| `external_evidence_summary_v0.csv`, provenance | FAERS/label/PubMed corroboration; design discriminates |
| post-fanout refinement, adjudication package, ingestion/QC harness | confounding/control-purity flags; dual-reviewer protocol; **no labels by code** |

### B.6 Synthesis & paper assets
| Artifact | Proves |
|---|---|
| `paper_ieee_dont_drop_the_tail.md` | the IEEE manuscript |
| `paper_dont_drop_the_tail_v0.md`, `rq5_synthesis.md`, `rq5_final_consolidation.md`, `rq5_publication_package.md` | claim/anti-claim ledgers; figure plan |
| `reports/figures/fig{1,2,3}.png`, `tables.md`, `scripts/render_paper_figures.py` | rendered figures/tables from committed CSVs |

---

## PART C — Stories Behind the Thesis Questions (why each RQ exists)

- **RQ1 — Auditability.** *Can the data even be trusted before modeling?* Born from finding a
  silently-corrupted cached TWOSIDES copy. The story: a benchmark you cannot audit is a benchmark
  you cannot defend; so the first gate rejects unfit data on the record.
- **RQ2 — Thresholding.** *What does the conventional ≥200 frequency cut actually delete?* The story:
  the field treats the cut as hygiene. We measured it — 58–63% of labels, the *entire* serious tail —
  and reframed it as a clinical-safety decision.
- **RQ3 — Outlier framing.** *Are rare labels "outliers"?* The story: calling a frequency-1 fatal
  arrhythmia an outlier is a category error. Disproportionality (RQ6) shows a third of the deleted
  labels are *reliable* signals, so frequency ≠ reliability.
- **RQ4 — Benchmark sufficiency.** *Is a graph-only, frequent-label benchmark a sufficient clinical
  benchmark?* The story: ≈25% of pairs involve non-graph drugs; excluding them narrows scope
  invisibly. A sufficient benchmark must keep them.
- **RQ5 — Long-tail modeling.** *Can the full label/pair space be modeled without deleting the tail,
  and is it defensible?* The core engineering RQ — losses, decoupled heads, transfer, semantics —
  all under multi-seed CIs.
- **RQ6 — Disproportionality.** *Is there a scientifically stronger inclusion rule than frequency?*
  PRR/ROR/IC025 as both inclusion criterion and external corroboration.
- **RQ7 — Severity-weighted evaluation.** *How do we evaluate so the tail can never hide behind a
  macro average?* Per-band + severity-weighted metrics, calibration, and operating-point triage.

---

## PART D — Stories Behind the Results (what actually happened)

1. **The deletion illusion.** Threshold-delete posts the highest macro (0.0714) and looks best in a
   naive table — until you read the denominator: 4,684 easy labels, **zero** serious-rare, 96.7% of
   serious events missed. The "best" number is the smallest, easiest problem. *This is the thesis in
   one row.*
2. **ASL earns the tail.** Among five losses, only ASL moves the tail meaningfully: serious-rare
   ×3.4 over BCE, and rare-labels-with-AP>0.05 from 1 to 44. Weighted-BCE looked principled and
   *collapsed* micro to 0.135 — a cautionary negative kept in the record.
3. **Decoupled heads starve, then transfer rescues.** From-scratch stratified heads (3A) *lose* to a
   single head — the rare/extreme heads never see enough positives. Warm-starting their trunks from
   the common head (3B) recovers the signal ≈4–5× (3A→3B). The lesson is about *initialization of
   starved heads*, not stratification per se.
4. **Lexical semantics backfires.** Plugging MedDRA-name lexical similarity (3C) *helped 275 and
   hurt 546* serious-rare labels — name overlap means clinical relatedness only sometimes. We report
   it as "lexical insufficient," **not** "semantics fails."
5. **The central honest result: unresolved.** Across 5 seeds the ASL-vs-3B serious-rare gap includes
   zero and the seed winners flip. We refuse to crown a tail winner. ASL is kept for *stability*.
6. **Recovery is integrity, not accuracy.** Stage 4 improves coverage and provenance but the 2×2
   experiment is a predictive null — and we *corrected our own 67→5 over-count* before committing.
7. **The model is a prefilter, not a detector.** ECE 0.14–0.28; global top-K is 100% common; SR
   retrieval is at the noise floor. The usable artifact is a *severity-restricted ranking* with a
   2.18×-enriched top decile — triage, not diagnosis.
8. **External evidence discriminates but confounds.** FAERS separates positives (0.525) from
   controls (0.095), yet 30/80 positives are malignancy/indication-confounded and 19/200 controls
   carry surprise signal. Evidence is *reviewer context*, never proof.

**The single coherent truth:** serious-rare DDI at a realistic cold-drug split is at the noise
floor — *and that is the finding*. Deletion predicts none of the tail; no-drop preserves and triages
it honestly. The contribution is the disciplined method, not a tail-accuracy headline.

---

## PART E — What Still Must Be Confirmed (open items, gated)

| # | Open item | Why unresolved | Gate before any claim |
|---|---|---|---|
| 1 | ASL-vs-3B serious-rare winner | paired CI includes 0; seed flip | a higher-signal model (rich semantics / fine-tuning) re-tested on ≥5 seeds |
| 2 | Whether *real* clinical semantics helps the tail | only lexical names tested (and failed) | MedDRA hierarchy / UMLS / biomedical-encoder semantics, multi-seed |
| 3 | Encoder contribution | GINE frozen throughout | unfreeze + multi-seed (expensive) |
| 4 | External validity | single cold-drug split (+ random sanity) | additional cold folds / scaffold split / independent DDI source |
| 5 | Probability meaning | ECE 0.14–0.28, uncalibrated | isotonic/Platt recalibration, re-measured with CIs |
| 6 | Are candidate signals *real DDIs*? | FAERS ≠ causation; confounding present | **expert pharmacist adjudication** (Part F) |
| 7 | Are "unsupported controls" true negatives? | 19/200 carry surprise signal; absence ≠ negative | reclassification + adjudication |
| 8 | Stage-4 mapping gaps | 58 improvable small-molecule failures | better RxNav/UniChem resolution (data-quality, not predictive) |

**Locked rule:** every superiority claim is re-tested with multi-seed CIs before it is made. No
final/gold labels, evidence-grade upgrades, or causal claims are produced by code.

---

## PART F — What a Pharmacist Must Validate (the literature-review → our-work gap)

**The gap is precisely:** *"a statistical co-report signal" → "a real, clinically-meaningful drug–drug
interaction."* The literature (TWOSIDES [1], Decagon [2], disproportionality [11]–[14]) produces and
ranks **signals**; it does not establish **causation**. Our system inherits exactly that boundary.
Closing it is a clinical-judgment task that code cannot and must not perform.

**What only a pharmacist / PV expert can validate:**

1. **Signal → real interaction.** For each serious-rare candidate (the 335-pool, then a curated
   subset): is the co-reported event a plausible *pharmacological* interaction (mechanism: PK —
   CYP/transporter; PD — additive/antagonistic), or a coincidence of co-prescription?
2. **Indication confounding.** The 30/80 malignancy positives: is the high PRR a real interaction or
   two cancer drugs co-reported with disease progression? Only clinical context resolves this.
3. **Control purity.** The 19/200 "unsupported controls" with surprise signal: are these true
   negatives mislabeled, or noise? Absence of evidence is **not** a true negative.
4. **Severity & seriousness assignment.** Our severity keyword map is auditable but coarse; a
   pharmacist must confirm serious/severe/fatal categorization against MedDRA/IME criteria.
5. **Clinical actionability & alert threshold.** Where should the serious-rare-restricted ranking cut
   for triage so it surfaces real risk without alert fatigue? This is a clinical operating-point, not
   a statistical one.
6. **Non-graph drug realism.** For biologics/electrolytes scored via id/name/category
   (representation-limited): are the surfaced risks clinically credible at all?

**Deliverable for the pharmacist (already prepared, code-frozen):** dual-reviewer adjudication
package + ingestion/QC harness + reviewer outreach/checklist. The pharmacist supplies the
**ground-truth clinical labels**; the pipeline only *assembles evidence and records decisions*. This
is the single most important external dependency for elevating the work from honest triage toward a
validated detector.

---

## PART G — What Differentiates This Research (methodological, not a tail-accuracy win)

> **Honesty guardrail (from `rq5_publication_package.md` "Claims we MUST NOT make"):** none of the
> points below claims the model *beats prior work on serious-rare prediction*. The differentiation is
> **method and discipline**, because the tail result is honestly unresolved/at-noise-floor.

1. **No-drop principle as a thesis, not a default.** Prior DDI work [2], [3] silently deletes rare
   labels and non-graph drugs. We keep **all 211,989 pairs × 12,725 labels and all 1,916 drugs**, and
   we make the deletion shortcut itself the *object of study* (RQ2/RQ3) — quantifying that it discards
   the entire serious tail.
2. **Multi-modal no-drop representation.** Biologics, vaccines, electrolytes, and combinations are
   kept via id/name/category + modality flags with the graph slot **honestly zeroed (no fake
   graphs)** — coverage of exactly the drugs prior graph-only pipelines drop.
3. **CI-gated every claim.** We refuse single-seed tail claims. The headline result is *"unresolved,"*
   reached *because* we ran 5 seeds and the paired CI includes zero — a rigor most long-tailed and
   DDI papers skip for the extreme tail.
4. **Severity-weighted, denominator-honest evaluation.** Per-band + serious-rare metrics with the
   evaluation denominator always attached, so the tail can never hide behind a macro average and a
   smaller-denominator "win" is exposed (the 0.0714 illusion).
5. **Disproportionality as inclusion criterion, not just baseline.** PRR/ROR/IC025 [11]–[14] used to
   argue *reliability > frequency* as the scientific inclusion rule (RQ6), and as independent external
   corroboration.
6. **Audit-controlled honesty — negatives and self-corrections in the record.** 3A starvation, 3C
   lexical harm, the Stage-4 predictive null, and the **publicly-logged 67→5 ChEMBL correction** are
   reported as evidence. Honest negatives are a deliverable.
7. **Representation-recovery audit with a 5-state taxonomy.** A reconciliation-before-recovery
   discipline that distinguishes *scientifically unavoidable* (142 biologics/polymers) from *improvable*
   (58 mapping gaps) — class-appropriate, never forcing fake structure.
8. **Explicit triage→detector validation pathway.** A documented, code-frozen route (candidate pool →
   evidence packets → external corroboration → human adjudication → gold standard → calibration →
   external validation), with the clinical-judgment boundary respected at every step.

**One-line differentiation:** *Not "we predict the rare serious tail better," but "to our knowledge,
among the first to keep the entire tail, evaluate it honestly with severity-weighting and multi-seed
CIs, prove where the noise floor is, and lay an audit-controlled, pharmacist-gated path to close the
signal→interaction gap."*

---

## PART H — Pointer to the Code Mind-Map

The full code structure (repository → packages → modules → scripts → artifacts, with the data/model/
eval/product flow) is in **`code_architecture_mindmap.md`** (nested outline + optional Mermaid).

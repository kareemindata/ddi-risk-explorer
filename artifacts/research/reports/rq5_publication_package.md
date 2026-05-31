# RQ5 Publication / Thesis Package — Don't Drop the Tail

**Scope.** Writing/synthesis artifact only. Every statement below is backed by
already-committed evidence (commits `ca42d43` Stage 1–3 synthesis, `395abb9`
multi-seed CIs, `dc73204` final integrated robustness conclusion). No new
experiments. Source artifacts are named inline so each claim is auditable.

---

## 1. Executive summary

**Problem.** TWOSIDES is a long-tailed polypharmacy side-effect dataset: 211,989
drug pairs × 12,725 named MedDRA side effects, with label frequency spanning four
orders of magnitude. The conventional pipeline keeps only frequent labels
(e.g. frequency ≥ 200), deleting the rare tail. In a safety domain that tail is
not noise — it contains serious/severe/fatal conditions (cancers, organ failure)
at frequency 1.

**No-drop principle.** Rare, difficult, or inconvenient medical data must not be
discarded to make a benchmark look clean. The thesis tests whether the full label
space and the full pair space can be modeled *without deleting the tail*, and
whether that is not merely possible but defensible.

**Full-data multi-modal design.** All 211,989 pairs and all 12,725 reachable
labels are retained. Each drug is represented by a fused multi-modal embedding:
a frozen GINE molecular-graph branch where a structure exists, plus a learned
RxNorm-id embedding, a name-token bag, a drug-category embedding, and modality
flags — so non-graph drugs (electrolytes, biologics, vaccines, combinations) are
kept via id/name/category rather than dropped. A pair is scored from
`[r1, r2, |r1−r2|, r1*r2]`. Imbalance is handled by the loss (ASL) and, in the
Stage 3 line, by frequency-stratified decoupled heads with transfer
initialization. Evaluation is per-band and severity-weighted so the tail can
never hide behind a macro average. The main split is cold-drug inductive
(15% of drugs held out) — generalization to *unseen* drugs.

**Main evidence (cold-drug).**
- Frequency deletion removes 58–63% of labels (the entire tail) while predicting
  none of it.
- Full-data no-drop modeling is feasible; the hybrid (graph + id/name/category)
  is the best keep-all BCE configuration.
- ASL improves tail preservation over BCE.
- Stratified heads from scratch are under-signaled (tail heads starved); transfer
  initialization recovers that signal 4–5×.
- Lexical (name-only) label semantics is net-harmful to the tail.
- Across 5 training seeds, ASL-vs-3B serious-rare superiority is **statistically
  unresolved** (paired CI includes 0; seed winners flip).

**Final conservative conclusion.** Full-data no-drop modeling is feasible. ASL is
the most stable conservative clinical-tail baseline. Transfer-initialized
stratified heads (Stage 3B) are the strongest aggregate architecture *only on the
metrics that survive multi-seed testing* (common, Precision@15; macro marginal).
Serious-rare superiority between ASL and 3B remains unresolved at the current
frozen-feature / head-level setting. The next scientific step is not to declare a
winner but to improve signal quality (rich clinical label semantics, encoder
fine-tuning, calibration) and re-test with multi-seed confidence intervals.

---

## 2. Final figure / table plan

| Asset | Content | Source artifact(s) | Layout note |
|---|---|---|---|
| **Figure 1** — Full-data no-drop architecture | Drug → multi-modal encoder (frozen GINE graph + id-emb + name-bag + category-emb + modality flags) → fusion → pair feature `[r1,r2,\|r1−r2\|,r1*r2]` → {single ASL head} OR {parallel frequency-stratified heads with transfer init}. Highlight: non-graph drugs routed via id/name/category, NO pair dropped. | `multimodal.py` (MultiModalDrugModel, StratifiedMultiModalModel) | Single schematic; call out the modality-flag path for non-graph drugs as the "no-drop" mechanism. |
| **Figure 2** — Evidence timeline Stage 1→3C | Per-band AUPRC (common / rare / serious-rare) across Stage 1 (BCE full hybrid), Stage 2 (ASL), Stage 3A (scratch heads), Stage 3B (transfer), Stage 3C (lexical semantics). Annotate the two honest negatives (3A under-signaled, 3C tail-harmful). | `rq5_synthesis.md` Part A; `rq5_stage3{a,b,c}_metrics.json` | Small-multiples line plot, one panel per band; single-seed values, flag as such. |
| **Figure 3** — Multi-seed ASL vs 3B CI comparison | Mean ± 95% CI per metric for both models; overlay paired Δ(3B−ASL) with CI; mark serious-rare/rare/extreme as unresolved and common/Precision@15 as 3B-significant. Inset: serious-rare seed-by-seed dots (winner flip at seed 789, outlier at seed 1000). | `rq5_multiseed_summary.csv`, `rq5_multiseed_pairwise.csv`, `rq5_multiseed_serious_rare.csv` | Forest-plot style; zero-line emphasized for the paired-Δ panel. |
| **Table 1** — Model decision table | All variants: finding / strength / weakness / status after multi-seed. | `rq5_synthesis.md` Part I (I1) | Verbatim from the committed Part I table. |
| **Table 2** — Multi-seed summary | Mean ± 95% CI per metric, both models, 5 seeds. | `rq5_multiseed_summary.csv` | As committed. |
| **Table 3** — Rejected variants and why | Threshold-delete, graph-only, weighted-BCE, Stage 3A scratch, Stage 3C lexical, (Focal = sensitivity, not selected). | `rq5_synthesis.md` Part B/I; `rq5_multiseed_stability.csv` | Status + one-line mechanism + caveat per row. |

*(All figures are plans over committed numbers; no figure is rendered in this
package — production happens at write-up time from the named artifacts.)*

---

## 3. Claims we CAN safely make

1. **Frequency deletion narrows the clinical label space.** A ≥200 cut deletes
   58–63% of labels including the entire serious/severe/fatal tail; its high
   common-band macro is computed only over the retained slice and predicts none
   of the deleted tail. *(Part A/B; threshold-delete arm A.)*
2. **Full-data no-drop modeling is feasible.** All 211,989 pairs and 12,725
   reachable labels are modeled; non-graph drugs are retained via
   id/name/category, not dropped. *(Stage 1 full hybrid C.)*
3. **ASL improves tail preservation over BCE.** On the full label space ASL lifts
   serious-rare and rare band AUPRC over BCE. *(Stage 2 arm E vs C.)*
4. **Scratch stratified heads are under-signaled.** Frequency-stratified heads
   trained from scratch are worse than single-head ASL on every metric; the
   rare/extreme heads are starved of positive signal. *(Stage 3A.)*
5. **Transfer initialization recovers the stratified-head signal.** Warm-starting
   the tail-head trunks from the trained common head recovers the lost signal
   ~4–5× and yields the strongest aggregate architecture. *(Stage 3B.)*
6. **Lexical-only label semantics is insufficient.** Name-only LSA semantics
   widened the tail gap (275 serious-rare labels helped, 546 hurt) by coupling
   labels through lexical false-friends. *(Stage 3C.)*
7. **ASL-vs-3B serious-rare superiority is unresolved under frozen-feature /
   head-level experiments.** Across 5 seeds the paired serious-rare Δ(3B−ASL) =
   +0.0007 ± 0.0013 (CI includes 0) and seed winners flip (3B 4 / ASL 1); ASL is
   the more *stable* tail baseline (std 0.0002 vs 0.0010) but not a statistically
   proven winner. *(Part H/I; multi-seed CIs.)*

---

## 4. Claims we MUST NOT make

1. **Do not claim 3B is superior on serious-rare.** Its higher mean is within CI
   of ASL and is inflated by one high-variance seed (1000: 0.0031 vs its own
   0.0007–0.0018).
2. **Do not claim ASL is statistically superior on serious-rare.** ASL wins only
   1 of 5 seeds; the paired CI includes 0. ASL is retained on *stability*, not
   superiority.
3. **Do not claim lexical semantics disproves semantic label modeling.** Stage 3C
   used NAMES ONLY; it shows lexical TF-IDF is insufficient, not that
   definition/ontology-based semantics would fail.
4. **Do not claim graph-only is the main model.** It drops 25.5% of pairs and is
   an ablation, never the system.
5. **Do not claim threshold-delete is clinically complete.** It cannot predict any
   deleted tail label; it is a reference only.
6. **Do not claim deployment readiness.** Absolute AUPRC is low, the setting is a
   single cold-drug split with frozen features and head-only training, and no
   calibration or external validation has been done.

---

## 5. Reviewer-risk section

| Risk | Statement | Mitigation already in place / planned |
|---|---|---|
| Low absolute AUPRC | Cold-drug AUPRC values are small in absolute terms. | This is the honest hard inductive regime; we report relative per-band gaps and CIs, never raw AUPRC as deployment quality. Planned: calibration (lever C). |
| Single cold-drug split | Main evidence is one held-out-drug split. | Stage 1 delete-vs-keep pattern was confirmed on a random split too; additional splits are lever D. |
| Frozen-feature / head-only stage | The GINE encoder is frozen; only heads/loss vary. | Stated as the explicit boundary of the current claim; encoder fine-tuning is lever B. |
| No clinical definitions / ontology semantics yet | Only lexical name semantics tested (and rejected). | Framed as "lexical insufficient," not "semantics fails"; rich semantics is lever A (highest priority). |
| Serious-rare sparsity | Extreme band has ~2 train positives/label; serious-rare AP is fragile. | Quantified directly by the high serious-rare seed variance in Part H; we report CIs and refuse single-seed tail claims. |
| Multi-seed uncertainty | Tail differences sit at the noise floor. | Exactly why the headline is "unresolved"; every future claim is gated on multi-seed re-test (lever E / cross-cutting rule). |

---

## 6. Next-experiment prioritization memo

Ranked by scientific value against compute cost. **No experiment is started here.**

| Rank | Lever | Scientific value | Compute cost | Rationale |
|---|---|---|---|---|
| **A** | Rich clinical label semantics (MedDRA hierarchy / UMLS relations / definitions / biomedical encoder) | **Highest** | Medium | Directly attacks the one mechanism shown to be the bottleneck: lexical semantics failed, so the open question is whether *real* clinical relatedness helps the serious-rare tail. Highest chance of moving the unresolved metric. |
| **B** | Encoder fine-tuning (unfreeze GINE) | High | **High** (full backprop through the encoder, multi-seed) | Removes the biggest stated limitation (frozen features). Likely to lift absolute AUPRC, but expensive and must be multi-seeded to make any claim. |
| **C** | Serious-rare calibration + alert-threshold analysis | Medium-high (deployment-facing) | **Low** | Cheap, turns ranking AUPRC into an actionable serious-rare alert operating point; needed before any clinical-decision framing. Does not change the model, so low risk. |
| **D** | Additional splits (more cold-drug folds / scaffold split) | Medium | Medium | Strengthens external validity of the delete-vs-keep and ASL-vs-3B results; complements, not replaces, lever A. |
| **E** | External validation (independent DDI source, if available) | High *if data exists* | Medium–High + **data-availability gated** | Strongest generalization evidence, but contingent on a suitable external dataset; pursue once a higher-signal model (A/B) exists, so the external test is worth spending. |

**Cross-cutting rule (already locked):** every major change above is re-tested with
multi-seed confidence intervals before any superiority claim is made.

---

*Prepared from committed evidence only. Do not begin levers A–E until reviewed.*

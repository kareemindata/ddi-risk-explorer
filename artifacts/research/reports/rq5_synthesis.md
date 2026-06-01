## RQ5 — Final Stage 1-3 Synthesis (full-data, multi-modal, no pair removed)

### A. Evidence timeline (cold-drug; serious-rare = clinical priority)

| Stage | Common AUPRC | Rare AUPRC | Serious-Rare AUPRC | Macro AUPRC | Micro AUPRC |
|---|---|---|---|---|---|
| Stage 1 — full no-graph (B, BCE) | 0.0511 | 0.0007 | 0.0007 | 0.0227 | 0.3327 |
| Stage 1 — full hybrid (C, BCE) | 0.0701 | 0.0009 | 0.0006 | 0.0312 | 0.3502 |
| Stage 2 — single-head ASL (E) | 0.0649 | 0.0039 | 0.0020 | 0.0304 | 0.3372 |
| Stage 3A — stratified scratch | 0.0606 | 0.0005 | 0.0004 | 0.0268 | 0.3333 |
| Stage 3B — stratified TRANSFER | 0.0739 | 0.0023 | 0.0017 | 0.0336 | 0.3411 |
| Stage 3C — transfer + lexical semantics | 0.0738 | 0.0004 | 0.0004 | 0.0326 | 0.3420 |

### B. Model decision table

| Model | Main finding | Strength | Weakness | Status |
|---|---|---|---|---|
| Threshold-delete (freq>=200) | deletes 58-63% of labels incl. the entire tail | high common-band macro on the kept slice | cannot predict any deleted tail label; label-space narrowing | REFERENCE only |
| Graph-only (two-graph pairs) | drops 25.5% of pairs; worse than full hybrid | pure structure signal | loses coverage + tail labels; never the main system | ABLATION only |
| Full no-graph (id/name/cat, BCE) | full-data feasible without graphs | proves no-drop is possible | weaker than hybrid; BCE ignores imbalance | superseded |
| Full hybrid (BCE) | graphs help where available, no pair dropped | best BCE common/micro | BCE ignores tail imbalance | superseded by ASL |
| Weighted-BCE | inverse-freq weighting over-aggressive | tries to upweight tail | micro/precision/recall COLLAPSE (unstable) | REJECTED (unstable) |
| Focal | stable, common-favouring | best common/macro among Stage-2 losses | tail below ASL | sensitivity arm |
| Distribution-Balanced | stable but modest tail lift | stable | behind ASL on serious-rare/rare | not selected |
| Single-head ASL | single-seed serious-rare lead is NOT seed-stable (multi-seed: unresolved) | most STABLE tail across 5 seeds (serious-rare std 0.0002); conservative safety choice | no statistically significant serious-rare/aggregate edge; absolute AUPRC low | **CONSERVATIVE clinical-tail baseline** (see Part H) |
| Stratified scratch heads | stratification ALONE insufficient | stable, decoupled | rare/extreme heads STARVED of positive signal -> worse than ASL | REJECTED (under-signaled) |
| Transfer-init stratified heads | transfer recovers the scratch signal (4-5x) | significantly best on common + Precision@15 across 5 seeds (macro marginal); bias-leak-proof | micro + Recall@15 NOT a stable win (multi-seed unresolved; micro point-estimate leans ASL); serious-rare unresolved | **BEST AGGREGATE architecture** on common/P@15 (see Part H) |
| + Lexical label semantics | lexical name semantics WIDENS the tail gap | helps a minority with lexical-clinical relatives | couples labels to lexical false-friends; tail HURT (275 helped / 546 hurt) | REJECTED (lexical insufficient) |

### C. Final recommended model statuses

- **Conservative clinical-tail baseline:** Stage 2 single-head ASL — kept on STABILITY grounds (multi-seed serious-rare std 0.0002 vs 3B 0.0010); the single-seed serious-rare lead is NOT seed-stable (Part H: paired CI includes 0, winners flip 3B 4 / ASL 1).
- **Best aggregate architecture:** Stage 3B transfer-initialized stratified heads — statistically significant 5-seed win on common + Precision@15 (macro marginal). Micro and Recall@15 are NOT stable wins (multi-seed unresolved; micro point-estimate actually leans ASL).
- **Serious-rare / rare / extreme superiority:** STATISTICALLY UNRESOLVED across 5 seeds (Part H). Do not claim either model is definitively better on the clinical tail.
- **Rejected variants:** Stage 3A scratch heads (under-signaled), Stage 3C lexical semantics (tail-harmful), weighted-BCE (unstable), graph-only (ablation), threshold-delete (label-space narrowing).
- **Future-work variants:** rich biomedical label semantics, encoder fine-tuning.

### D. Final RQ5 question

> *Can we preserve the full TWOSIDES pair space and improve long-tail side-effect modeling without deleting rare or difficult medical data?*

### E. Final answer (conservative)

- **Yes — full-data, no-drop modeling is feasible.** All 211,989 pairs and 12,725 reachable labels are modeled; non-graph drugs (electrolytes, biologics, vaccines, combinations) are kept via id/name/category representations, not deleted.
- **Imbalance-aware ASL substantially improves tail preservation over BCE** (serious-rare 0.0020 vs BCE 0.0006; rare 0.0039 vs 0.0009).
- **Transfer-initialized stratified heads recover the failed scratch-head signal** (4-5x over scratch) and are the best aggregate architecture on the metrics that hold up across seeds (common + Precision@15, macro marginal; micro/Recall@15 unresolved).
- **The ASL-vs-3B serious-rare tradeoff is NOT robust.** Multi-seed CIs (Part H) show the serious-rare / rare / extreme difference is statistically unresolved (paired CI includes 0; serious-rare winners flip across seeds, 3B 4 / ASL 1). The single-seed claim that ASL is best on serious-rare does not survive multi-seed testing — but neither does a 3B claim (its higher mean is driven by one high-variance seed). ASL is retained as the CONSERVATIVE clinical-tail baseline on stability grounds, not because it is proven superior.
- **Lexical label-name semantics is insufficient and can WIDEN the tail gap** (net-harmful: 275 helped / 546 hurt among serious-rare labels).
- **Richer biomedical label semantics and encoder fine-tuning are future work.**

### F. Limitations

- Multi-seed CIs cover ONLY the two serious contenders (Stage 2 ASL, Stage 3B); single-seed only for the rejected variants (3A/3C) and the loss-comparison arms.
- Frozen-feature / head-level experiments (encoder not fine-tuned).
- Lexical-only label semantics (MedDRA names, no definitions).
- No MedDRA definitions / ontology (UMLS) relations used.
- Low absolute AUPRC in the cold-drug setting (honest hard inductive split).
- Serious-rare metrics are fragile: positives are extremely sparse (extreme band ~2 train positives/label) — confirmed by the high serious-rare seed variance in Part H.

### G. Next-lever recommendations

1. Rich clinical label semantics using MedDRA definitions / hierarchy / UMLS relations (replace lexical TF-IDF).
2. Encoder fine-tuning (unfreeze the GINE encoder; current results are frozen-feature).
3. Calibration + thresholding for serious-rare alerts (clinical decision support).
4. Larger seed budget / variance-reduction for the serious-rare tail (Part H shows the per-seed margins sit at the noise floor).
5. Optional random-split confirmation for Stage 3B only if needed.

## RQ5 — Part H: Multi-Seed Robustness of ASL vs 3B (5 seeds, fixed cold-drug split)

Both serious contenders were retrained on **5 training seeds** ([42, 123, 456, 789, 1000]) with the **same fixed cold-drug split, same label bands, and one unified evaluation protocol** (per-label AP computed once; 'absent' labels kept as a separate untrainable band, NOT folded into extreme; serious-rare = severity in {serious,severe,fatal} AND band in {rare,extreme}). Only training/init randomness varies. CIs are Student-t two-sided 95%; pairwise deltas are paired (3B − ASL).

**Run-level sanity:** clean=True; flags=none; no split/label drift (True); no loss explosions; no NaN/inf; predictions non-degenerate; all per-label AP files present.

### H1. Multi-seed summary (mean ± 95% CI)

| Model | Seeds | common | mid | rare | extreme | serious_rare_ap | macro_ap | micro_ap | recall_at_k | precision_at_k |
|---|---|---|---|---|---|---|---|---|---|---|
| ASL_single_head | 5 | 0.0656±0.0053 | 0.0025±0.0005 | 0.0014±0.0004 | 0.0008±0.0002 | 0.0008±0.0002 | 0.0294±0.0023 | 0.3249±0.0181 | 0.1430±0.0009 | 0.6724±0.0015 |
| 3B_transfer | 5 | 0.0709±0.0053 | 0.0033±0.0010 | 0.0020±0.0014 | 0.0011±0.0004 | 0.0015±0.0012 | 0.0320±0.0021 | 0.3105±0.0265 | 0.1435±0.0002 | 0.6748±0.0006 |

### H2. Pairwise difference (3B − ASL), paired 95% CI

| Metric | ASL_mean | 3B_mean | Delta_mean | Delta_CI_halfwidth | Winner | Interpretation |
|---|---|---|---|---|---|---|
| common | 0.0656 | 0.0709 | 0.0053 | 0.0046 | 3B | 3B better (CI excludes 0) |
| mid | 0.0025 | 0.0033 | 0.0008 | 0.0011 | unresolved | CIs overlap 0 (not significant) |
| rare | 0.0014 | 0.002 | 0.0006 | 0.0015 | unresolved | CIs overlap 0 (not significant) |
| extreme | 0.0008 | 0.0011 | 0.0003 | 0.0004 | unresolved | CIs overlap 0 (not significant) |
| serious_rare_ap | 0.0008 | 0.0015 | 0.0007 | 0.0013 | unresolved | CIs overlap 0 (not significant) |
| macro_ap | 0.0294 | 0.032 | 0.0026 | 0.0022 | 3B | 3B better (CI excludes 0) |
| micro_ap | 0.3249 | 0.3105 | -0.0144 | 0.0232 | unresolved | CIs overlap 0 (not significant) |
| recall_at_k | 0.143 | 0.1435 | 0.0005 | 0.0009 | unresolved | CIs overlap 0 (not significant) |
| precision_at_k | 0.6724 | 0.6748 | 0.0023 | 0.0013 | 3B | 3B better (CI excludes 0) |

### H3. Seed stability (mean / std / min / max)

| Model | Metric | Mean | Std | Min | Max | Notes |
|---|---|---|---|---|---|---|
| ASL_single_head | common | 0.0656 | 0.0043 | 0.0587 | 0.0687 |  |
| ASL_single_head | mid | 0.0025 | 0.0004 | 0.002 | 0.0031 |  |
| ASL_single_head | rare | 0.0014 | 0.0003 | 0.001 | 0.0018 | tail (sparse, fragile) |
| ASL_single_head | extreme | 0.0008 | 0.0002 | 0.0005 | 0.001 | tail (sparse, fragile) |
| ASL_single_head | serious_rare_ap | 0.0008 | 0.0002 | 0.0006 | 0.001 | tail (sparse, fragile) |
| ASL_single_head | macro_ap | 0.0294 | 0.0019 | 0.0263 | 0.0308 |  |
| ASL_single_head | micro_ap | 0.3249 | 0.0146 | 0.3075 | 0.3372 |  |
| ASL_single_head | recall_at_k | 0.143 | 0.0007 | 0.1419 | 0.1437 |  |
| ASL_single_head | precision_at_k | 0.6724 | 0.0012 | 0.6713 | 0.6738 |  |
| 3B_transfer | common | 0.0709 | 0.0042 | 0.0652 | 0.076 |  |
| 3B_transfer | mid | 0.0033 | 0.0008 | 0.0024 | 0.0043 |  |
| 3B_transfer | rare | 0.002 | 0.0011 | 0.0011 | 0.0037 | tail (sparse, fragile) |
| 3B_transfer | extreme | 0.0011 | 0.0004 | 0.0008 | 0.0017 | tail (sparse, fragile) |
| 3B_transfer | serious_rare_ap | 0.0015 | 0.001 | 0.0007 | 0.0031 | tail (sparse, fragile) |
| 3B_transfer | macro_ap | 0.032 | 0.0017 | 0.03 | 0.034 |  |
| 3B_transfer | micro_ap | 0.3105 | 0.0213 | 0.2833 | 0.3411 |  |
| 3B_transfer | recall_at_k | 0.1435 | 0.0002 | 0.1433 | 0.1437 |  |
| 3B_transfer | precision_at_k | 0.6748 | 0.0005 | 0.6743 | 0.6756 |  |

### H4. Serious-rare seed-by-seed winners

| Seed | ASL_serious_rare | 3B_serious_rare | Winner | Delta_3B_minus_ASL |
|---|---|---|---|---|
| 42 | 0.001 | 0.0018 | 3B | 0.0007 |
| 123 | 0.0008 | 0.001 | 3B | 0.0002 |
| 456 | 0.0008 | 0.0011 | 3B | 0.0004 |
| 789 | 0.0009 | 0.0007 | ASL | -0.0002 |
| 1000 | 0.0006 | 0.0031 | 3B | 0.0025 |
| WINS | ASL=1 | 3B=4 | FLIPS |  |

### H5. Decision (decision rules applied verbatim)

- **Clinical-tail superiority (serious-rare / rare / extreme): STATISTICALLY UNRESOLVED.** All three tail paired CIs include 0 (confirmed); serious-rare winners FLIP across seeds (3B 4 / ASL 1). 3B's higher serious-rare mean is inflated by a single high-variance seed (1000: 0.0031 vs its own 0.0007–0.0018 elsewhere); per-seed margins sit at the noise floor. Under the locked rule (winners flip OR CIs overlap → unresolved), neither model is declared superior on the clinical tail.
- **Aggregate superiority (reported SEPARATELY): 3B is significantly better on common, macro_ap, precision_at_k** (paired CI excludes 0). **NOT a stable win on micro_ap, recall_at_k** — micro's point-estimate actually leans ASL (0.3249 vs 0.3105) with a wide CI from cross-seed micro bounce. Macro is a marginal win (CI lower bound barely above 0).
- **Retained statuses:** ASL = CONSERVATIVE clinical-tail baseline (kept on STABILITY grounds — serious-rare std 0.0002 vs 3B 0.0010; a safety-critical baseline is not swapped on one high-variance seed when the difference is within noise). 3B = best AGGREGATE architecture on the metrics that survive multi-seed testing (common, Precision@15). **No aggregate result is used to imply clinical-tail superiority, and no serious-rare result is used to imply aggregate superiority.**
- **Headline revision:** the single-seed synthesis statement that 'single-head ASL remains best on the serious-rare clinical priority' and that 3B is best on micro/Recall@15 are NOT supported by multi-seed evaluation; both are superseded by this section.

## RQ5 — Part I: Final Integrated Robustness Conclusion (post multi-seed)

**Full-data no-drop modeling is feasible.** ASL is the most stable conservative clinical-tail baseline. Transfer-initialized stratified heads (Stage 3B) are the strongest aggregate architecture on metrics that survive multi-seed testing, but serious-rare superiority between ASL and 3B remains statistically unresolved under the current frozen-feature/head-level setting. Therefore, the next scientific step is not to declare a winner, but to improve signal quality through rich clinical label semantics, encoder fine-tuning, and calibration, then re-test with multi-seed confidence intervals.

### I1. Final decision table (after multi-seed)

| Model / Variant | Final status after multi-seed | Evidence | Caveat |
|---|---|---|---|
| Threshold-delete (freq>=200) | REFERENCE only (rejected) | deletes 58-63% of labels incl. the entire tail; predicts no deleted tail label | high common-band macro is computed only over the retained slice -- not a model win |
| Graph-only (two-graph pairs) | ABLATION only | drops 25.5% of pairs; worse than full hybrid; loses tail coverage | single-seed; never the main system |
| Weighted-BCE | REJECTED (unstable) | micro collapse (0.135 vs BCE 0.350); inverse-frequency over-weighting of the tail | single-seed; not carried into multi-seed |
| Stage 2 single-head ASL | CONSERVATIVE clinical-tail baseline (retained) | most STABLE tail across 5 seeds (serious-rare std 0.0002); micro point-estimate leans ASL | serious-rare lead NOT statistically proven (paired CI includes 0, winners flip) -- retained on stability, not superiority |
| Stage 3A scratch stratified heads | REJECTED (under-signaled) | worse than ASL on every metric; rare/extreme heads starved of positive signal | single-seed; its failure motivates the 3B transfer fix |
| Stage 3B transfer-init heads | BEST AGGREGATE architecture (retained, qualified) | 5-seed significant win on common + Precision@15; recovers the scratch signal 4-5x | serious-rare UNRESOLVED vs ASL; micro + Recall@15 NOT stable wins (micro leans ASL); macro marginal; higher tail variance (std 0.0010) |
| Stage 3C lexical label semantics | REJECTED (lexical insufficient) | widened the tail gap (275 serious-rare helped / 546 hurt); lexical false-friends | single-seed; NAMES-only -- does NOT refute richer biomedical semantics |
| Focal (sensitivity arm) | NOT selected (sensitivity comparison) | stable, common-favouring (best common among Stage-2 losses); tail below ASL | single-seed; carried only as a tradeoff sensitivity reference |

### I2. Superseded single-seed claims

- **ASL serious-rare winner** -> SUPERSEDED by unresolved CI (paired CI includes 0, winners flip 3B 4 / ASL 1). ASL retained as the conservative STABLE baseline, not a winner.
- **3B micro / Recall@15 winner** -> SUPERSEDED by unresolved CI (micro point-estimate actually leans ASL, 0.3249 vs 0.3105; Recall@15 delta within CI).
- **3B 'best aggregate' architecture** -> RETAINED only for the metrics that survived seeds: common and Precision@15 (macro marginal). Not a blanket aggregate win.

### I3. Recommended next levers (in order)

1. **Rich clinical label semantics** using MedDRA hierarchy, UMLS relations, definitions, or biomedical encoders -- NOT lexical TF-IDF over names only.
2. **Encoder fine-tuning** instead of frozen-feature / head-only training.
3. **Serious-rare calibration and alert-threshold analysis.**
4. **Multi-seed confirmation after each major change** (every claim re-tested with CIs).

## RQ5 — Part J: Stage 4 Intermediate-Source Representation Recovery

Starting from the reconciled baseline states (not the raw 417 non-graph count), intermediate sources (RxNav, PubChem, ChEMBL, UniChem, DailyMed) were used to recover the best scientifically valid representation per drug class. No training; no silent drops; no fake graphs for biologics/vaccines; no fused graph for combinations; electrolytes kept as a comparison lane.

### J1. Correction note (fuzzy-ChEMBL over-count)

> An initial recovery run over-counted single-graph recoveries because fuzzy ChEMBL search mapped biologics/proteins/heparins/organisms to unrelated small molecules. The pipeline was corrected to require exact ChEMBL name matching and molecule_type == Small molecule, with additional polymer/enzyme/mineral guards. Corrected committed recovery is 5/178 genuine single-graph recoveries and 27/62 component-graph recoveries. The earlier 67/178 result is superseded.

### J2. Corrected committed results

- **5/178** true mapping failures recovered as genuine single graphs.
- **27/62** component/product concepts recovered as component graphs.
- both_graph pairs: 157,889 → 161,346 (+3,457).
- label reachability: 12,503 → 12,520 (+17).
- serious-rare reachability: 1,069 → 1,071 (+2).
- unresolved: 58 improvable mapping gaps + 142 scientifically unavoidable.
- 58 inorganic/electrolytes → 3-way representation options; 119 biologics/vaccines → non-graph biologic representations.
- No-drop invariant asserted in code (no pair/label/serious-rare reachability decreased).
- See `stage4_recovery_report.md` (full audit) and `stage4_modeling_design.md` (controlled experiment design).

### J3. Controlled modeling experiment (4 arms × 5 seeds) — predictive result

A controlled 4-arm × 5-seed experiment tested the recovered representation with the ONLY variable being the graph-embedding tensor (current vs recovered; +32 graph drugs), holding architecture / ASL / 3B-schedule / split / bands / eval fixed (`is_multicomponent` deliberately NOT wired into the model). **Result: predictive NULL.** Tail (serious-rare / rare / extreme) paired multi-seed CIs overlap zero for BOTH ASL (A2−A1) and 3B (A4−A3); common and micro are not significantly degraded. ASL showed small *favorable* tail point-estimates and more tail labels above AP thresholds (hypothesis-generating only); 3B did not. Per the pre-registered rule, the recovered representation is **NOT adopted as the default predictive representation**. Stage 4 improves representation integrity and auditability but does not establish a seed-stable predictive gain at the current frozen-feature/head-level setting; the null is consistent with the bounded exposure (only 32 drugs changed, serious-rare reachability +2). Distinctions kept separate: representation-quality WIN; predictive-performance NULL; ASL directional signal (not significant); NO clinical-tail win; NO default adoption. See `stage4_experiment_report.md`.

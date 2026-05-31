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
| Single-head ASL | best on the serious-rare CLINICAL PRIORITY | best serious-rare + rare/extreme band AUPRC; stable | common slightly below hybrid; absolute AUPRC low | **DEPLOYABLE clinical-tail baseline** |
| Stratified scratch heads | stratification ALONE insufficient | stable, decoupled | rare/extreme heads STARVED of positive signal -> worse than ASL | REJECTED (under-signaled) |
| Transfer-init stratified heads | transfer recovers the scratch signal (4-5x) | **best aggregate** (macro/micro/common/R@15/P@15); no collapse; bias-leak-proof | still slightly behind ASL on serious-rare/rare band AUPRC | **BEST AGGREGATE architecture** |
| + Lexical label semantics | lexical name semantics WIDENS the tail gap | helps a minority with lexical-clinical relatives | couples labels to lexical false-friends; tail HURT (275 helped / 546 hurt) | REJECTED (lexical insufficient) |

### C. Final recommended model statuses

- **Clinical-tail baseline (deployable):** Stage 2 single-head ASL — best serious-rare + rare band AUPRC.
- **Best aggregate architecture:** Stage 3B transfer-initialized stratified heads — best macro/micro/common/Recall@15/Precision@15, but slightly behind ASL on serious-rare/rare.
- **Rejected variants:** Stage 3A scratch heads (under-signaled), Stage 3C lexical semantics (tail-harmful), weighted-BCE (unstable), graph-only (ablation), threshold-delete (label-space narrowing).
- **Future-work variants:** rich biomedical label semantics, encoder fine-tuning, multi-seed CIs.

### D. Final RQ5 question

> *Can we preserve the full TWOSIDES pair space and improve long-tail side-effect modeling without deleting rare or difficult medical data?*

### E. Final answer (conservative)

- **Yes — full-data, no-drop modeling is feasible.** All 211,989 pairs and 12,725 reachable labels are modeled; non-graph drugs (electrolytes, biologics, vaccines, combinations) are kept via id/name/category representations, not deleted.
- **Imbalance-aware ASL substantially improves tail preservation over BCE** (serious-rare 0.0020 vs BCE 0.0006; rare 0.0039 vs 0.0009).
- **Transfer-initialized stratified heads improve aggregate performance and recover the failed scratch-head signal** (4-5x over scratch), becoming the best aggregate architecture.
- **But the best serious-rare clinical-tail metric remains single-head ASL** — head stratification, even with transfer, does not beat it on the clinical priority.
- **Lexical label-name semantics is insufficient and can WIDEN the tail gap** (net-harmful: 275 helped / 546 hurt among serious-rare labels).
- **Richer biomedical label semantics and encoder fine-tuning are future work.**

### F. Limitations

- Single seed (no confidence intervals yet).
- Frozen-feature / head-level experiments (encoder not fine-tuned).
- Lexical-only label semantics (MedDRA names, no definitions).
- No MedDRA definitions / ontology (UMLS) relations used.
- No multi-seed confidence intervals — small tail differences are not yet significance-tested.
- Low absolute AUPRC in the cold-drug setting (honest hard inductive split).
- Serious-rare metrics are fragile: positives are extremely sparse (extreme band ~2 train positives/label).

### G. Next-lever recommendations

1. Multi-seed confidence intervals for Stage 2 ASL and Stage 3B (confirm the small tail/aggregate gaps).
2. Rich clinical label semantics using MedDRA definitions / hierarchy / UMLS relations (replace lexical TF-IDF).
3. Encoder fine-tuning (unfreeze the GINE encoder; current results are frozen-feature).
4. Calibration + thresholding for serious-rare alerts (clinical decision support).
5. Optional random-split confirmation for Stage 3B only if needed.

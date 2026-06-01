# RQ5 / Stage 4 — Final Thesis-Facing Consolidation

**Scope.** Writing/synthesis only — no new modeling. Consolidates the full arc (Stages
1–4) from committed evidence. Where a single-seed development number and a multi-seed CI
disagree, **the multi-seed CI is authoritative** for any ASL-vs-3B claim. Every line
traces to a committed artifact. This document is the Stage-4-inclusive successor to
`rq5_publication_package.md`.

Thesis spine: *Don't drop the tail.* Keep all 211,989 TWOSIDES pairs and all 12,725
reachable labels; model the long tail honestly; never delete rare/serious medical data to
make a benchmark look clean.

---

## 1. Final evidence timeline (cold-drug split; serious-rare = clinical priority)

| Stage | What was tested | Result | Status |
|---|---|---|---|
| **Data foundation** | Full TWOSIDES ingest; reconcile graph-encodability | 1,916 drugs, 1,499 graph + 417 non-graph; all pairs/labels kept | no-drop baseline established |
| **Threshold-delete (ref)** | freq≥200 cut | deletes 58–63% of labels incl. the entire tail; predicts none of it | REFERENCE only |
| **Stage 1 — full hybrid (BCE)** | full-data multi-modal, no pair dropped | best keep-all BCE config; proves no-drop feasible | superseded by ASL |
| **Stage 2 — loss selection** | BCE/WeightedBCE/Focal/ASL/DB on full data | ASL best tail (single-seed serious-rare 0.0020); WeightedBCE micro-collapse REJECTED | ASL selected |
| **Stage 3A — scratch stratified heads** | parallel band heads from scratch | under-signaled (serious-rare 0.0004); tail heads starved | REJECTED (under-signaled) |
| **Stage 3B — transfer-init heads** | warm-start tail trunks from common head | recovers scratch signal 4–5×; best aggregate (single-seed) | retained (aggregate) |
| **Stage 3C — lexical label semantics** | MedDRA name LSA in the classifier | widened the tail gap (275 helped / 546 hurt) | REJECTED (lexical insufficient) |
| **Multi-seed CIs (5 seeds)** | ASL vs 3B robustness | serious-rare Δ(3B−ASL)=+0.0007 [CI incl 0]; winners flip → **tail UNRESOLVED**; 3B significant on common+P@15 only | tail superiority unresolved |
| **Stage 4 — representation recovery** | RxNav/PubChem/ChEMBL/UniChem/DailyMed recovery | 5/178 single + 27/62 component graphs; both_graph +3,457; labels +17; serious-rare reach +2; no-drop held; fuzzy-ChEMBL over-count corrected (67→5) | representation-quality WIN |
| **Stage 4 — controlled experiment (4×5)** | recovered vs current representation, ASL & 3B | tail paired CIs overlap 0 (both arms); common/micro unharmed; ASL directional only | predictive NULL |

Artifacts: `thesis_report.md`, `rq5_synthesis.md` (Parts A–J), `rq5_multiseed_*.csv`,
`stage4_recovery_report.md`, `stage4_experiment_report.md`.

---

## 2. Final claim table

| Model / Variant | Final status | Evidence | Caveat |
|---|---|---|---|
| Threshold-delete (freq≥200) | REFERENCE only | deletes 58–63% of labels incl. entire tail | high common-band macro is on the retained slice only — not a model win |
| Graph-only (two-graph pairs) | ABLATION only | drops 25.5% of pairs; worse than full hybrid | single-seed; never the main system |
| Weighted-BCE | REJECTED (unstable) | micro collapse 0.135 vs 0.350 | single-seed |
| **Stage 2 single-head ASL** | **CONSERVATIVE clinical-tail baseline** | most STABLE tail across 5 seeds (serious-rare std 0.0002) | serious-rare lead NOT statistically proven (paired CI incl 0, winners flip) — kept on stability, not superiority |
| Stage 3A scratch heads | REJECTED (under-signaled) | worse than ASL on every metric | motivates 3B transfer |
| **Stage 3B transfer heads** | **BEST AGGREGATE architecture** (qualified) | 5-seed significant on common + Precision@15 | micro + Recall@15 NOT stable wins (micro leans ASL); serious-rare unresolved; macro marginal |
| Stage 3C lexical semantics | REJECTED (lexical insufficient) | widened tail gap (275 helped / 546 hurt) | NAMES-only; does not refute richer biomedical semantics |
| **Stage 4 recovered representation** | **representation-quality WIN; predictive NULL** | +32 graph drugs, no-drop, provenance, correction history | tail paired CIs overlap 0 (ASL & 3B); not adopted as default |
| Focal (sensitivity) | NOT selected | common-favouring; tail below ASL | single-seed sensitivity reference |

---

## 3. Claims we CAN make vs claims we CANNOT make

**CAN make (evidence-backed):**
1. Frequency deletion narrows the clinical label space (deletes the entire serious tail).
2. Full-data no-drop modeling is feasible (all 211,989 pairs / 12,725 labels modeled).
3. ASL improves tail preservation over BCE (single-seed, development result).
4. Scratch stratified heads are under-signaled; transfer initialization recovers the signal 4–5×.
5. Lexical-only label semantics is insufficient (and net tail-harmful).
6. **ASL-vs-3B serious-rare superiority is statistically unresolved** under multi-seed CIs (winners flip; CI incl 0). ASL is the *conservative stable* clinical-tail baseline; 3B is the best aggregate architecture on the metrics that survive seeds (common, Precision@15).
7. **Stage 4 recovery is a representation-quality / integrity / auditability win** (genuine graphs only, no fake biologic graphs, no fused combination graphs, no-drop, provenance + documented fuzzy-ChEMBL correction).

**CANNOT make (guardrails):**
1. Do NOT claim 3B is superior on serious-rare (CI incl 0; inflated by one high-variance seed).
2. Do NOT claim ASL is *statistically* superior on serious-rare (wins only 1/5 seeds).
3. Do NOT claim 3B best micro / Recall@15 (multi-seed unresolved; micro leans ASL).
4. Do NOT claim lexical semantics disproves semantic label modeling (names-only).
5. Do NOT claim recovered representations give a predictive-performance gain (Stage-4 experiment is a NULL; tail CIs overlap 0).
6. Do NOT claim a Stage-4 clinical-tail win (ASL directional signal is hypothesis-generating only).
7. Do NOT adopt recovered representations as the default predictive representation at this stage.
8. Do NOT claim graph-only as the main model; do NOT claim threshold-delete is clinically complete; do NOT claim deployment readiness.

---

## 4. Reviewer-risk section

| Risk | Statement | Mitigation in place |
|---|---|---|
| Low absolute AUPRC | cold-drug AUPRC is small in absolute terms | honest hard inductive regime; relative per-band gaps + CIs reported, never raw AUPRC as quality |
| Single cold-drug split | main evidence is one held-out-drug split | Stage 1 delete-vs-keep confirmed on a random split too; more splits are future work |
| Frozen-feature / head-only | GINE encoder frozen; only heads/loss vary | stated as the explicit claim boundary; encoder fine-tuning is future work |
| Serious-rare sparsity | extreme band ~2 train positives/label; AP fragile | quantified by the high serious-rare seed variance; CIs reported; no single-seed tail claims |
| Multi-seed tail unresolved | tail differences sit at the noise floor | reported as *unresolved*, not as a winner; every future claim gated on multi-seed re-test |
| Stage-4 under-power | only 32 drugs changed, serious-rare reach +2 | pre-registered as a small-effect test; null is consistent with bounded exposure; not over-claimed |
| Recovery heuristics | name-based biologic/polymer guards are approximate | corroborated by ChEMBL `molecule_type`; fuzzy-ChEMBL over-count caught and corrected (67→5); conflicts recorded not overwritten |
| DrugCentral not integrated | one named source lacks a clean per-name REST | documented as a gap, not silently claimed |

---

## 5. Future-work roadmap (ranked; no experiment started)

1. **Rich clinical label semantics** — MedDRA hierarchy / UMLS relations / definitions / a biomedical text encoder (replace lexical TF-IDF). Highest value: directly attacks the bottleneck the multi-seed + Stage-3C results localized (lexical semantics failed; the tail gap is unresolved).
2. **Encoder fine-tuning** — unfreeze the GINE encoder (current results are frozen-feature). Removes the biggest stated limitation; must be multi-seeded.
3. **Serious-rare calibration + alert-threshold analysis** — cheap, deployment-facing; turns ranking AUPRC into an actionable serious-rare operating point.
4. **Higher-powered representation re-test** — the Stage-4 ASL tail direction is hypothesis-generating; re-test with more seeds and/or a recovery pass that changes *more* than 32 drugs (e.g. a curated biologic registry / DrugBank biotech + UniProt sequences for the 142 scientifically-unavoidable drugs) before any adoption.
5. **Additional / scaffold splits + external validation** — strengthen generalization once a higher-signal model exists; external DDI source if available.

**Cross-cutting rule (locked):** every major change above is re-tested with multi-seed
confidence intervals before any superiority or adoption claim is made.

---

*Final framing:* **Recovered representations improve representation quality and
auditability, but do not establish a seed-stable predictive-performance gain under the
current frozen-feature/head-level setting.** The defensible thesis contribution is the
full-data no-drop system + the honest, CI-gated, audited evidence chain — not a single
headline win.

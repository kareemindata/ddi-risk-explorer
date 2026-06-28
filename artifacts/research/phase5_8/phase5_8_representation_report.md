# Phase 5.8 — Latent Mechanism Discovery via Representation Probing (diagnostic only)

> NO retraining, NO optimization, NO new data/DBs, NO architecture change, NO claims. Extraction +
> diagnostic probes on an **already-trained checkpoint**. Provenance 2026-06-28.
> Source: `artifacts/checkpoints/rq5_asl_fulldata.pt` (trained ASL `MultiModalDrugModel`). Raw:
> `probe_results.json`.

## Critical scope bounds (loud, not footnotes)
- **The strict-cold failure models (M3/M8/M9/MB1/MB2) were trained in-memory and NEVER persisted.** No
  checkpoint exists for them. The anchor checkpoint is the **full-data / SEEN-drug / semi-cold** ASL
  model (same architecture as M3, different regime). Representation-level reinterpretation of the exact
  failure models is therefore **BLOCKED** — not retrained (constraint).
- **No in-project mechanism labels exist** (enzyme/CYP/transporter/target/QT/CNS). External sources are
  forbidden this phase. So **MECHANISM cannot be probed** — only chemistry proxies. We never invent labels.
- Serious-rare probes on this checkpoint are **TRANSDUCTIVE** (drugs seen in training) → optimistic and
  unable to adjudicate the strict-cold (unseen-drug) failure cause.

## 1. Representation atlas (Team A)
Extracted from the checkpoint: final **drug embeddings** `drug_reps` (1,916 × 128), `id_emb`
(1,916 × 64), modality branches (graph 129 / id 64 / name 64 / cat 16 → fuse → 128), **pair rep**
`[r1,r2,|r1−r2|,r1·r2]` (512), and head inputs. All intermediate tensors are accessible by forward
pass; no weights modified.

## 2. Layer-wise / information analysis (Teams C, E) — the key structural finding
**Inference-time modality masking** (CKA of masked vs full drug embedding; lower = modality matters more):
| modality masked | CKA vs full |
|---|---|
| **graph (structure)** | **0.319** ← dominates |
| id | 0.916 |
| name | 0.937 |
| cat | 0.972 |
→ **The drug embedding is graph/structure-dominated.** The frozen GINE structural embedding shapes the
representation; the learned identity/name/category add little geometry. The representation is, in
effect, a **structural** representation. (Cross-checkpoint CKA to the cold/warm/ablation arms is
**BLOCKED**: those are a different original architecture; no rq5-family ablation checkpoints were saved.)

## 3. Geometry analysis (Team B)
Drug embeddings organize by **chemistry**: Murcko **scaffold 1-NN purity = 0.637** (chance 0.181).
Strong structural geometry — consistent with §2.

## 4. Cluster analysis (Team B)
Clusters track **scaffold / functional groups / product-type** (chemistry + an input). They do **not**
demonstrably track mechanism (untestable — no labels). `product_type` 1-NN purity 0.956 is a **trivial
control** (product_type is a model input).

## 5. Representation similarity (Team G)
Modality CKA above (graph-dominated). Cross-architecture similarity to original checkpoints blocked.

## 6. Mechanistic probing (Team D) — BLOCKED
**Chemistry positive controls (NON-input, held-out CV) succeed** — proving the probing methodology
works: functional-group mean balanced-accuracy **0.72** (chance 0.5), AP/prevalence **8.3×**; scaffold
purity 0.64. **But these are chemistry, NOT mechanism.** True mechanism probing (enzyme family,
transporter, QT/CNS, ion-channel) is **impossible without external annotations** — none exist
in-project; we do not invent them. Chemistry-probe success must NOT be upgraded to mechanism evidence
(Phase 5.5M proved chemistry ≠ mechanism for serious-rare).

## 7. Pair-vs-drug representation (Team H)
Predicting observed labels from the **pair rep** (`[r1,r2,|r1−r2|,r1·r2]`) vs **drug-only**
`[r1,r2]`: macro-AP **0.154 vs 0.135** (+14%). The interaction terms add **modest** information →
pair representation is slightly richer than drug embeddings; mechanistic content (if any) would more
likely live post-interaction — but this is a structural/statistical gain, not shown to be mechanistic.

## 8. Information bottleneck diagnosis (Team E)
The bottleneck is **representational content, not capacity**: the drug embedding is
structure-saturated (graph CKA 0.319) with negligible learned-identity geometry, and structure is the
axis Phase 5.5M already showed insufficient for serious-rare. There is **no observed mechanism axis**
in the representation that we can detect — but "cannot detect" here means "cannot test," not "absent."

## 9. Rare-representation diagnosis (Team F)
Transductively, serious-rare **is** linearly/kNN-discriminable from the rep: fresh-probe macro-AP
**0.0179** vs floor **0.00024** (~75×), and the fresh probe **beats the model's own head** (0.0145,
+23%). **However**, the identical probe>head gap appears on **common** labels (0.149 vs 0.117, +27%)
→ this is **generic joint-head sub-optimality** (a per-label specialist beats a 12,725-way shared head),
**not** a tail-specific "unexploited routing" signal. And it is transductive — it says **nothing**
about unseen drugs (the strict-cold regime where the failures occurred). So it does **not** establish
"the limitation is routing."

## 10. Failure reinterpretation of M3/M8/M9/MB1/MB2 (Team I) — BLOCKED (proxy only)
The exact strict-cold failure-model representations are **gone** (in-memory training; not persisted) —
not retrained. The available proxy (semi-cold ASL, same architecture) shows the representation is
**structure-dominated**, which is **consistent** with why frequency (M9) and molecular/structure
(MB1/MB2) transfer added no tail signal: they reused a structure-saturated representation that has no
detectable mechanism axis and (in strict cold) no trained identity for unseen drugs. But the precise
representational comparison across the five models **cannot** be performed.

## 11. Scientific conclusion
- **What is demonstrably encoded:** chemistry/structure (scaffold, functional groups), strongly, and
  graph-dominated. This is a **positive control**, not mechanism.
- **What cannot be determined:** whether the representation encodes **pharmacological mechanism** —
  there are no mechanism labels to probe against, and the failure-regime checkpoints do not exist.
- The representation-side evidence is **consistent with** Phase 5.75 (mechanism needs external,
  drug-intrinsic biology) but does **not** independently prove presence or absence of latent mechanism.

## FINAL ANSWER (one letter, empirical only)
**E — Impossible to determine with the available information.**
*Reason:* options A/B/C require positive evidence that **mechanism** (enzyme/target/pathway) is
decodable; that requires mechanism labels to probe against, which **do not exist in-project** (external
sources forbidden this phase), and the strict-cold failure-regime checkpoints were **never persisted**.
The blocker is a **missing probe target**, not a null test result — so the literal question is
undecidable here. (Substantive sub-finding: the representation that DOES exist is **structure-dominated
chemistry**, i.e. exactly the axis already shown insufficient for serious-rare — but "structure ≠
mechanism" bounds, it does not answer, the mechanism question.)

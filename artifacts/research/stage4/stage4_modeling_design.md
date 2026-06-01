# Stage 4 Modeling Design — Recovered Representation vs Current Representation

**Status:** DESIGN ONLY. No training until approved. This document specifies a
controlled experiment to test whether the Stage-4 recovered representations produce a
seed-stable predictive improvement on the long tail without harming common/micro.

---

## 1. Research question

Does improved drug-representation recovery (Stage 4) increase **rare / extreme /
serious-rare** AUPRC beyond the current full-data system, **without degrading
common / micro**, in a **seed-stable** way?

This is deliberately a *small-effect* test (see pre-registration §6): recovery touches
only a bounded set of drugs/pairs, so the goal is detection-with-CIs, not a large win.

---

## 2. Experimental arms (2 × 2: representation × architecture)

| Arm | Representation | Architecture |
|---|---|---|
| A1 | Current | Stage 2 single-head ASL |
| A2 | **Recovered** | Stage 2 single-head ASL |
| A3 | Current | Stage 3B transfer-initialized stratified heads |
| A4 | **Recovered** | Stage 3B transfer-initialized stratified heads |

Architecture, loss (ASL), optimizer (AdamW lr=1e-3 / wd=1e-5), batch (4096), and the
two-phase 3B schedule (15/4 → warm-start → 30/5) are **identical** to the committed
RQ5 runs. The ONLY variable between {A1,A3} and {A2,A4} is the drug feature tensors.

---

## 3. What "recovered representation" changes (and what it does NOT)

The current graph branch holds **one** frozen GINE embedding per drug + a `has_graph`
flag (`rq5_drug_graph_emb.npz`). The recovered variant is built from the committed
Stage-4 artifacts and changes only these drugs:

- **+5 recovered single graphs** (`stage4_true_mapping_recovery.csv`,
  `recovered_type == recovered_single_graph`): compute the GINE embedding of the
  recovered canonical SMILES with the SAME frozen GINE encoder used to build
  `rq5_drug_graph_emb.npz`; set `has_graph = True` for these 5 drugs.
- **+27 component-graph products** (`stage4_component_graph_map.csv`): compute the GINE
  embedding of each ingredient component graph, **mean-pool** the ingredient embeddings
  into one per-drug vector, set `has_graph = True`, and set a new
  `is_multicomponent` modality flag = 1 (so the model can distinguish a pooled
  multi-ingredient representation from a single molecule). NO single fused graph is
  built; pooling preserves the "set of components" semantics.
- **58 inorganic/electrolytes:** default arm keeps the CURRENT id/name/category fallback
  (option A) — `has_graph` stays False. (Option C, the RDKit ion-graph, is reserved for
  a separate ablation, NOT part of the primary 4-arm test, to avoid forcing ions into
  the drug-like graph branch.)
- **119 biologics/vaccines:** UNCHANGED (non-graph id/name/category; no fake graphs).
- **All other drugs:** identical to current.

Net: the recovered graph branch gains **32 drugs** (5 single + 27 pooled-component);
everything else is byte-identical. No pair or label is added or removed (no-drop holds
by construction — recovery only changes per-drug features).

---

## 4. Protocol (identical to committed RQ5 multi-seed)

- **Split:** fixed cold-drug inductive split (15% drugs held out); the committed
  `split` column — unchanged across all arms.
- **Label bands:** the committed train-frequency band index (common / mid / rare /
  extreme; absent kept separate), unchanged.
- **Evaluation:** the committed unified protocol (per-label AP computed once; absent NOT
  folded into extreme; serious-rare = severity ∈ {serious,severe,fatal} ∧ band ∈
  {rare,extreme}); identical for all arms.
- **Seeds:** 5 training seeds `[42, 123, 456, 789, 1000]` if compute allows (≥3 minimum);
  only training/init randomness varies, representation and split fixed.

---

## 5. Metrics & reported tables (same as RQ5)

Per arm, per seed: common / mid / rare / extreme AUPRC, serious-rare AUPRC, macro AUPRC,
micro AUPRC, Recall@15, Precision@15, and AP-threshold counts (labels with AP>0.05 /
0.10 / 0.20, overall and serious-rare).

Reported:
1. **Multi-seed summary** (mean ± 95% CI per metric, all 4 arms).
2. **Representation paired deltas** — the key contrasts, paired by seed:
   A2−A1 (recovered − current, ASL) and A4−A3 (recovered − current, 3B), with 95% CI.
3. **Seed stability** (mean/std/min/max) and **seed-level paired deltas** per metric.
4. **AP-threshold count deltas** (does recovery move any rare/serious-rare label above a
   usable AP that was below before?).

The architecture contrast (ASL vs 3B) is already answered by the committed multi-seed
study and is NOT re-litigated here; this experiment isolates the **representation** effect.

---

## 6. Pre-registered expectation (honest, bounded)

Stage-4 recovery touches only **~3,970 pairs** and **123 serious-rare labels**, and raises
serious-rare *reachability* by only **+2** (`stage4_association_impact.csv`,
`stage4_label_reachability_before_after.csv`). Therefore **any predictive lift is expected
to be small.** The goal is NOT to prove a large improvement; it is to test whether
representation recovery yields a **seed-stable** improvement on rare/extreme/serious-rare
**without harming common/micro**. A null result is a perfectly acceptable, publishable
outcome (representation-quality audit stands on its own).

---

## 7. Decision rule

- **Adopt** the recovered representation **only if** it improves rare / extreme /
  serious-rare **within paired multi-seed CIs** (paired Δ CI excludes 0 in the
  improving direction) **without degrading common or micro** (their paired Δ CIs do not
  exclude 0 in the harmful direction).
- **Otherwise**, keep Stage 4 as a **representation-quality audit**, not a
  predictive-performance claim — report the null/within-noise result honestly and do
  not assert a modeling gain.

---

## 8. Implementation plan (when approved)

1. **Build `rq5_drug_graph_emb_recovered.npz` + recovered `has_graph` / `is_multicomponent`
   maps** from the Stage-4 artifacts using the existing frozen GINE encoder (a new
   `scripts/stage4_build_recovered_features.py`). Validate: the 32 changed drugs have
   finite embeddings; all others byte-identical to the current npz.
2. **Extend `scripts/run_rq5_multiseed.py`** with a `--graph-emb <path>` /
   `--repr {current,recovered}` flag (and the `is_multicomponent` flag wired into
   `build_drug_feature_tensors` / the modality flags) — no architecture change.
3. **Run 4 arms × 5 seeds** (A1–A4), reusing the committed split/bands/eval; persist the
   same artifact set as the multi-seed study (summary / pairwise / stability / per-label AP).
4. **Aggregate** the representation paired-delta tables and apply the §7 decision rule.

Estimated compute: ~2× the committed multi-seed run (4 arms vs 2 models) ≈ ~4 h for 5
seeds; reducible to 3 seeds if constrained.

---

## 9. Risks / open design points (flag before running)

- **Component pooling choice.** Mean-pool of ingredient GINE embeddings is the proposed
  default; sum-pool or an attention pool are alternatives. Mean-pool is the most
  conservative (scale-invariant) and is pre-registered; alternatives would be a separate
  ablation, not part of the primary test.
- **GINE embedding for recovered SMILES** must use the *identical* frozen encoder +
  featurization as the original `rq5_drug_graph_emb.npz`, or the 32 new embeddings will be
  off-distribution. This is a correctness gate in step 8.1.
- **Electrolyte option** is held at the current fallback for the primary test; the
  ion-graph (option C) is an explicit ablation only, to avoid forcing ions into the
  drug-like graph branch.
- **Tiny effect size:** with only 32 changed drugs, paired CIs may be too wide to resolve
  — in which case the honest conclusion is "representation recovery is a data-quality
  improvement with no detectable modeling effect at this scale," per §7.

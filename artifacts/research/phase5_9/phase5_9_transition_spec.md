# Phase 5.9 — Execution-Ready Transition Spec (single minimal solvable redesign)

> Strict transition from Phase 5.8 (verdict E accepted). No re-argument of 5.8. No assumed new data.
> ONE minimal coherent design. No training (the fix needs none). Provenance 2026-06-28.
> Notation: `R = f_θ(d) ∈ ℝ¹²⁸` = the frozen learned drug embedding from `rq5_asl_fulldata.pt`.

## 1. FAILURE STATE FORMALIZATION
- **Identifiable X:** a map `g: R → C`, `C` = chemistry (Murcko scaffold, functional groups).
  Empirically decodable (held-out probe, Phase 5.8). `X` is recoverable from `R`.
- **Not identifiable Y:** a map `h: R → M`, `M` = pharmacological mechanism membership
  (e.g. CYP3A4-substrate). Untestable today: there is **no `M` to decode against**.
- **Missing variable Z:** the drug-intrinsic mechanism label `M` itself. `M` is absent on **both**
  sides — not in the feature set (model inputs = structure ⊕ id ⊕ name ⊕ cat, none is `M`) and not in
  the label set (training targets = side-effect endpoints `O`, not `M`).
- **Why loss + data do not constrain Z:** training minimises `L(θ)=Σ ASL(model(d_i,d_j), O_obs)` over
  observed side-effect labels `O`. The gradient `∇_θ L` only carries directions in `R` that reduce
  side-effect error. For the frequent labels that dominate `L`, **structure is a sufficient predictor**,
  so `L` is minimised without representing `M`; and `M` affects `O` only through a latent, confounded
  (reporting bias, indication) chain that the loss cannot separate. To first order
  **`M ⊥ ∇_θ L | (structure, identity)`** → the `M`-direction in representation space is
  **unconstrained**. With `Z=M` unobserved as feature *and* label, `Y` is unidentified and **no probe
  can even be built → E.**

## 2. MINIMAL SUFFICIENT FIX (MSF)
The smallest change that flips E → decidable is to supply **one drug-intrinsic mechanism label** so a
decoding test exists; nothing else changes.
- **Minimum dataset addition:** a single table `drug_cyp_membership.csv` — `rxnorm_id` ×
  `{cyp3a4_substrate, cyp2d6_substrate, cyp2c9_substrate, cyp2c19_substrate, cyp1a2_substrate}` (binary)
  + `source`. One compact public curated source (Flockhart/FDA CYP table; a few hundred of the 1,499
  small molecules). **Not** targets, **not** pathways, **not** a database integration. (Absolute floor:
  `cyp3a4_substrate` alone; ≥2 isoforms recommended to avoid a single-label fluke.)
- **Minimum label schema:** binary **drug-level CYP-isoform substrate** membership. `M ∈ {0,1}^k`,
  k≤5. (Substrate, not inhibitor — cleanest; one-drug property → leakage-safe.)
- **Minimum split modification:** **scaffold-disjoint k-fold over DRUGS** for the probe (group by
  Murcko scaffold; no scaffold in both train and test fold). This is the strict-cold analogue at the
  drug-probe level — the necessary control against structure leakage. **No** pair-level strict-cold and
  **no** retraining are required for a drug-level mechanism probe.
- **Minimum architecture change:** **NONE.** Backbone frozen; the probe is an external classifier on
  extracted `R`. The DDI model never sees `M`.

## 3. MECHANISM-IDENTIFIABILITY DESIGN
- **Label space (exact):** `M` = drug-level CYP-isoform **substrate** membership, k = 5 binary classes
  (3A4/2D6/2C9/2C19/1A2). Pooled + per-isoform.
- **Ground truth:** a **fixed, versioned** public curated table (declare source+version; silver
  standard; curation bias acknowledged — see §5). Missing entries are **not** imputed as 0; only
  annotated drugs enter the probe (report annotated-core coverage).
- **Leakage prevention (critical):** (i) `M` is **diagnostic-only**, never an input/target to any DDI
  model; (ii) **scaffold-disjoint** drug folds (Murcko grouping) so the probe cannot memorise
  near-analogues; (iii) held-out over drugs (inductive at the drug level) — eliminating the Phase-5.8
  transductive shortcut.
- **Structure-confounding control:** the mechanism claim is **`R` beyond structure**, operationalised
  as `ΔAUROC = AUROC(probe: R→M) − AUROC(probe: FP→M)` on the SAME scaffold-disjoint folds, where
  `FP` = ECFP4(1024)+RDKit descriptors (a strong structure baseline). Plus a **name-only baseline**
  (`name-tokens→M`) to catch nomenclature leakage (§5), and **drug-degree** (`n_pair_rows`) as a
  reported covariate to catch the annotation-popularity shortcut.
- **Metric that replaces AUPRC dominance:** drug-level **`ΔAUROC(R vs FP)` for mechanism decoding**
  (effect size + 95% CI, per isoform and pooled). Serious-rare AUPRC is removed from the decision
  entirely — this phase tests *encoding*, not tail *prediction*.

## 4. DECISIVE EXPERIMENT (binary, runnable on the existing system)
Reuse the existing extraction + probe harness (`scripts/phase5_8_probe.py`: `load_model`, `cv_probe`);
add the CYP CSV, scaffold-grouped folds, and the FP/name baselines. **No retraining.**
- **Procedure:** extract `R` for annotated drugs → scaffold-disjoint 5-fold → fit logistic probes
  `R→M`, `FP→M`, `name→M` per fold → AUROC per isoform, degree-reported.
- **Hypotheses:**
  - **H0 (structure-only):** `AUROC(R→M) ≤ AUROC(FP→M)` — `R` is no better than fingerprints.
  - **H1 (true mechanism):** `ΔAUROC` 95% CI **excludes 0 (>0)** on scaffold-disjoint folds, **AND**
    survives the name-only and degree controls, **AND** holds for ≥2 isoforms.
- **Binary conclusion:**
  - `ΔAUROC` CI > 0 (controls pass) → **TRUE mechanism encoding beyond structure** → E resolved to
    **A/B/C** (magnitude → which: large+multi-isoform = A; small/partial = B; single-isoform/marginal
    = C).
  - `ΔAUROC` CI ⊆ 0 or < 0 → **structure-only encoding** → E resolved to **D**.
- E is eliminated either way: the missing measurement `Z` now exists, so the test is constructible.

## 5. FAILURE-MODE PREDICTION (before running)
- **What still fails even after the fix:** (a) serious-rare **AUPRC ceiling** is untouched — this tests
  *whether mechanism is encoded*, not whether the tail is *predictable* (sparsity is a separate wall);
  (b) **PD mechanisms** (target/pathway) remain untested (only PK/CYP added); (c) **pair-level cold
  generalisation** is not addressed (drug-level probe); (d) **idiosyncratic** ADRs (HLA/iDILI) have no
  CYP mechanism; (e) **encoding ≠ exploitation** — even H1 would not prove the DDI head *uses* `M`.
- **False positives that may appear:** (1) **CYP-substrate is partly structure-predictable**
  (lipophilicity/size) → `R` could beat `FP` merely by being a denoised structure encoder, not by
  learning mechanism → require a *meaningful* `ΔAUROC`, not just sign, vs a strong `FP`. (2)
  **Nomenclature leakage** — class suffixes (`-azole` inhibitors, `-statin`, `-pine`) let the **name**
  modality decode `M` from the string, a spurious "mechanism" → if **name-only ≈ R**, the signal is
  nomenclature, reject H1. (3) **Annotation-popularity shortcut** — curated CYP coverage ∝ drug
  study/degree (Phase-4 confound) → control for `n_pair_rows`; reject if the effect is degree-driven.
  (4) **Single-isoform fluke** → require ≥2 consistent isoforms.
- **Confounders that remain:** scaffold-disjoint folds reduce but do not eliminate **near-analogue
  leakage** across distinct scaffolds; the curated `M` is **missing-not-at-random** (silver standard,
  well-studied-drug bias) → absolute AUROC is optimistic, but the **`R−FP` contrast is robust** to a
  shared label bias (both probes see the same `M`); transductive shortcuts are removed by the
  drug-level held-out design.

## Bottom line
One small drug-intrinsic CYP table + one structure-residualized, scaffold-disjoint, name/degree-
controlled decoding probe on the frozen checkpoint converts the Phase-5.8 underdetermination (E) into a
**binary, runnable test** of structure-only (D) vs true-mechanism (A/B/C) encoding — with no retraining
and no architecture change.

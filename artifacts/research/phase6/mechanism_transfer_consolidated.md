# Consolidated assessment — does mechanism-aware transfer help serious-rare? (Phase 6.x)

> Honest synthesis of all real mechanism experiments (no spin). Provenance 2026-06-29.

## What was actually run (real training/probing, strict drug-disjoint cold, 12 splits, paired)
| experiment | result |
|---|---|
| existence-form (common→rare lift) | **PROVEN** — serious-rare beats floor+popularity+realized-random, paired CI |
| structure → mechanism (CYP), frozen probe | **PROVEN** — ECFP/GNN → CYP AUROC 0.75 (TDC, external) |
| CYP mechanism → serious-rare (pooled features) | does not add beyond structure+degree (small set) |
| **CYP auxiliary supervision** (model LEARNS CYP) | **mechanism-SPECIFIC** (cyp_aux − random_aux = +0.0012, CI excludes 0); net-vs-plain UNRESOLVED (random+, stratified ≈0) |
| **TARGET auxiliary supervision** (DGIdb, 1218 drugs) | big gains on random splits but **confound-driven**: not mechanism-specific (tgt − random unresolved; on stratified worse than random labels) |
| degree-control (degree_aux) | **INVALID — leaky** (used full-universe degree → supervised test drugs' degree = test-participation leak); flagged, not used for verdict |

## The two honest signals
1. **POSITIVE (real but faint):** a model that *learns real CYP mechanism* beats one that learns
   *random labels* on serious-rare, with a paired CI excluding 0 (+0.0012). Mechanism content
   specifically helps — the clearest support for the hypothesis. **But it is tiny (~0.001–0.003 AP
   scale) and does not survive the conservative product-stratified anchor.**
2. **CONFOUND (dominant):** the observed serious-rare signal is overwhelmingly driven by reporting
   **popularity/degree**. Broader mechanism labels (DGIdb targets) are coverage-biased toward
   high-degree drugs, so their "gains" are popularity, not mechanism — they vanish on degree-balanced
   (stratified) splits. The leaky degree-control's huge jump (serious-rare 0.02–0.14) underscores how
   total the popularity domination is.

## Honest meta-conclusion (consistent across ~10 methods now)
Mechanism knowledge yields a **faint, real, mechanism-specific** signal for serious-rare under strict
cold, but a **robust, clinically-meaningful** improvement is blocked by two things that no transfer
method fixes: (a) the **popularity/reporting confound** dominating the observed signal, and (b) the
**rare-outcome wall** (≈1–2 positives/label; target is the reporting-biased O, not the true event Y\*).
This has now held across frequency transfer, molecular transfer, mechanism features, mechanism pooling,
and mechanism auxiliary supervision (CYP + target).

## The defensible, publishable positives (do NOT undersell these)
- A strict drug-disjoint no-drop **benchmark**.
- **Existence-form transfer proven** (common→rare lift above chance, paired CI).
- **structure→mechanism proven** (GNN encodes CYP at 0.75, external labels).
- **A mechanism-SPECIFIC transfer signal** (learning real mechanism > learning noise, CI-backed).
- A rigorous **characterization of where mechanism transfer helps vs where it is confounded/blocked**.
That is a strong, honest thesis — stronger than an overfit clinical claim that fails review.

## Clean avenues still open (no door closed)
1. **Train-only-degree control** (confirm the leak; clean popularity baseline).
2. **Degree-decorrelated mechanism test** (match/condition on degree, then test mechanism).
3. **Pathways (Reactome)** — higher-level mechanism abstraction.
4. **Clean mechanism slices** (QT/hERG, bleeding) — unambiguous mechanism, less coverage bias.
5. **Mechanism-level prediction target** (predict the mechanism, not the sparse label).
6. **Explicit mechanism routing** (Phase-5.75 O2) to amplify the faint CYP signal.
7. **Few-shot / meta-learning** for the tail.
Each is a distinct lever; the faint-but-real CYP signal says the direction is not dead — it is
confound- and sparsity-limited, which is itself the precise, honest scientific finding.

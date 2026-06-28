# Phase 6.0 — Representation Probe Suite: Beyond-Structure Mechanistic Audit

> Frozen backbone (`rq5_asl_fulldata.pt`), diagnostic only — NO retraining, NO architecture change, NO
> fabricated labels. Structure-residualized (R vs ECFP4+descriptors), scaffold-disjoint folds, name +
> degree controls. Provenance 2026-06-29. Raw: `phase6_probe_results.json`.
> `R` = the model's 128-d learned drug embedding; `ECFP` = ECFP4(1024)+RDKit descriptors (structure).

## Headline quantitative result
The learned representation **encodes chemistry but is a lossy SUBSET of molecular structure, and
exceeds structure on NOTHING testable.** Mean chemistry AUROC: **R = 0.775** vs **ECFP = 0.982**;
**ΔAUROC(R−ECFP) = −0.207**; **R beats ECFP on 0 / 24** chemistry labels. All biological probe families
(metabolism/transport/targets/pathways/ATC/phenotype) are **NOT TESTABLE** in-project.

## Representation Report Card
| Probe family | Encoded | Beyond structure | Confidence | Testable | Evidence / note |
|---|---|---|---|---|---|
| **A. Chemistry** | **Yes (lossy)** | **No (ΔAUROC −0.207; 0/24)** | **High** | **Yes** | R_auc 0.775 < ECFP 0.982; FG retrieval enrichment 1.3–3.8×; CKA(R,ECFP) 0.225 |
| B. CYP metabolism | Unknown | — | None | **No** | no drug-level CYP annotations in-project |
| C. Transporters (P-gp/BCRP/OATP/OCT/MATE) | Unknown | — | None | **No** | no transporter annotations |
| D. Drug targets (kinase/GPCR/ion-channel) | Unknown | — | None | **No** | no drug→target annotations |
| E. Pathways (Reactome/KEGG) | Unknown | — | None | **No** | no pathway annotations |
| F. ATC / therapeutic class | Unknown | — | None | **No** | no ATC table (product_type/fine_category = encodability, not therapeutic) |
| G. Clinical phenotype (QT/CNS/hepatic) | Unknown | — | None | **No** | only endpoint-derived proxies (circular; not fabricated) |

## Probe-family detail
**A. Chemistry (TESTABLE).** 24 binary labels (20 functional groups + high-MW/logP/TPSA/aromatic/
rotatable). Per-label R_auc 0.70–0.85; ECFP_auc 0.93–0.99; **every** ΔAUROC ≤ 0. Retrieval: 10-NN
neighbourhoods in R are FG-enriched 1.3–3.8× vs prevalence (chemically coherent neighbourhoods). Name-
only and degree-only baselines are reported per label (`phase6_probe_results.json`) and do not change
the conclusion — R underperforms raw structure regardless. **Reading:** R is a coarse, side-effect-
trained, 128-d compression of the frozen GINE structural embedding; it preserves chemistry but loses
fine structural detail (hence < ECFP) and adds nothing structure does not already contain.

**B–G (NOT TESTABLE).** No drug-level mechanism/transport/target/pathway/ATC annotations exist in the
project; the only phenotype proxies are endpoint-derived (the model trained on those side-effect
labels → circular). Per the constraint, **labels are never fabricated**, and a beyond-structure test
requires a non-structural target that does not exist for B–G. These are recorded as *unmeasured*, not
*absent*.

## Geometry & information bottleneck
- PCA: top-1 component 18.1% var; top-10 cumulative 56.9% → information is distributed, not collapsed
  to 1–2 axes, but concentrated in a low-rank chemistry subspace.
- KMeans-20 scaffold purity 0.203 (well above the ~0 chance for hundreds of scaffolds) → moderate
  scaffold organisation. Silhouette by product_type ≈ 0 → product_type (a low-weight input) does not
  shape the geometry.
- **CKA(R, ECFP) = 0.225:** R is only moderately structure-aligned — consistent with a *lossy*
  structural compression, not an information gain over structure.

## Failure reinterpretation (M3/M8/M9/MB1/MB2) — BLOCKED
The strict-cold failure-model checkpoints were trained in-memory and never persisted; their latent
spaces cannot be compared (not retrained — constraint). The available proxy (this ASL model) shows a
structure-subset representation, *consistent with* why structure/frequency transfer added no tail
signal, but the precise cross-model latent comparison is unavailable.

## FINAL SCIENTIFIC CONCLUSION (7 independent answers)
1. **Unquestionably encoded:** molecular **chemistry/structure** — R decodes 24 chemistry properties at
   AUROC ~0.78 and its retrieval neighbourhoods are FG-enriched 1.3–3.8×. (But lossily; see #2.)
2. **Exceeds molecular fingerprints:** **nothing measurable.** For the only testable family, ΔAUROC(R−
   ECFP) = −0.207 and R beats ECFP on 0/24 labels → R is a strict subset of structure. Beyond-structure
   biology cannot be measured (no labels).
3. **Apparently absent:** **beyond-structure chemistry information** is absent (R ⊆ ECFP). No biological
   signal can be declared absent — absence is unprovable without the missing labels.
4. **Cannot be answered with current data:** ALL of B–G (CYP, transporters, targets, pathways, ATC,
   clinical phenotype) — every mechanism/biology question requires external drug-intrinsic annotations.
5. **Evidence FOR mechanism-aware routing (from representations):** **none.** No detectable
   beyond-structure information; the rep is a lossy structural compression.
6. **Evidence AGAINST it:** the representation carries no information exceeding molecular structure on
   anything testable, and is *lossier* than raw fingerprints — corroborating the Phase-5.5M structural-
   transfer failure. (Bounded: this cannot disprove latent biology, which is untestable here.)
7. **Is additional biological knowledge scientifically justified? YES** — it is the *only* way to make
   B–G testable and to resolve "beyond structure" for biology. **Highest expected information gain,
   ranked:** (1) **CYP-isoform metabolism** (drug-intrinsic, dominant clinical DDI mechanism,
   structure-non-trivial → most decisive; smallest table); (2) **drug→target / target family** (PD
   axis); (3) **transporters** and (4) **pathways** (lower marginal gain / sparser). **No architecture
   is recommended** — only the missing information is identified.

## Status transition achieved
From "the model may know biology" → **a quantitative map:** chemistry is encoded but **does not exceed
molecular structure**; all biological knowledge is **unmeasured (not absent)** for want of annotations;
the single highest-value missing input is **drug-intrinsic CYP-isoform membership**.

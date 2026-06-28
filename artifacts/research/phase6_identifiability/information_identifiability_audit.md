# Information-Identifiability Audit — Is Biological Mechanism Recoverable from the Available Data?

> NOT an ML task. No architectures, losses, hyperparameters, benchmarks, or future-work optimism.
> Only **information availability / identifiability**. Provenance 2026-06-29. Grounded in the committed
> empirical record (Phases 2–6.0) + pharmacology + causal inference.

## The question (restated precisely)
Hypothesis H: *"Drug representations may contain latent biological mechanism information that could
improve rare DDI prediction."* The audit question is **not** "can we model better" but **"is the
information H requires present in the dataset?"** H is a **conjunction** and the two conjuncts have
**different identifiability status** — the audit's central finding:
- **H1 (feature side):** the representation encodes **mechanism** `M`.
- **H2 (outcome side):** mechanism **improves rare DDI prediction** (improves recovery of the rare
  **outcome**).

---

## 1. Observed variables
| symbol | meaning | in dataset |
|---|---|---|
| `D_i` | drug RxNorm identity | yes |
| `S_i` | molecular structure (SMILES → GINE 128-d, ECFP4, MACCS, descriptors, scaffold, functional groups) | yes |
| `N_i` | drug name tokens | yes |
| `C_i` | product/encodability category | yes |
| `O_{ij,ℓ}` | **observed** side-effect co-report (binary, reporting-biased) for pair (i,j), MedDRA label ℓ | yes (the targets) |
| `PRR/IC_{ij,ℓ}` | disproportionality stats (deterministic functions of `O`) | derived |

## 2. Hidden (latent) variables
| symbol | meaning | observable? |
|---|---|---|
| `M_i` | drug mechanism profile (enzyme substrate/inhibitor/inducer; transporters; targets; pathways) | **latent in this dataset** |
| `I_{ij}` | true pairwise interaction mechanism (PK/PD) | latent |
| `Y*_{ij,ℓ}` | **true clinical adverse outcome** of the interaction | **latent — never observed** |
| `Rp_{ij,ℓ}` | reporting/ascertainment process (bias) | latent |
| `X` | patient indication / comorbidity / co-prescription (confounders) | latent |

## 3. Missing variables (and whether external data can supply them)
| missing | recoverable externally? | as what |
|---|---|---|
| `M_i` (enzymes/transporters/targets/pathways) | **YES — drug-intrinsic** (DrugBank, ChEMBL, Reactome, Flockhart) | a per-drug label |
| `Y*` (true clinical outcome) | **NO** — not measured by spontaneous reports; only the biased proxy `O` exists | — |
| `Rp` (reporting bias), `X` (indication) | NO — unmeasured confounders of `O` | — |
| `I_{ij}` (true pair interaction) | only via **pair-level DDI tables = ANSWER-KEY LEAKAGE** on a drug-disjoint benchmark | forbidden as input |

## 4. Minimal sufficient biology (to make H1 testable)
The smallest variable whose absence blocks H1 is a **drug-intrinsic mechanism label** `M_i`. Minimal
sufficient: **CYP-isoform substrate/inhibitor membership** (the dominant clinical DDI mechanism;
structure-non-trivial; one compact table — Flockhart/FDA). Sufficient-and-complete: + transporters +
targets + pathways. **None of this fixes H2** (see §6).

## 5. Proof of identifiability (H1, GIVEN external `M`)
H1 ≡ "`R` carries mechanism beyond structure" ≡ **`I(R ; M | S) > 0`**.
- With `M` unobserved (current dataset), `I(R;M|S)` is **empirically undefined** — there is no sample of
  `M` to estimate any functional of the joint `(R,M,S)`. ⇒ **H1 is not testable from the dataset**
  (this is the formal "not A").
- Supply `M` as an external **drug-intrinsic** label. Then `(R, S, M)` is fully sampled at the drug
  level, so `I(R;M|S)` (equivalently the structure-residualized decode `ΔAUROC = AUROC(R→M) −
  AUROC(S→M)` on scaffold-disjoint folds) is a **consistently estimable** statistic. ⇒ **H1 becomes
  identifiable.** Because `M` is a one-drug property, using it introduces **no pair-level leakage** on
  the strict drug-disjoint benchmark. ∎

## 6. Proof of impossibility (H2, even with external `M`)
H2 ≡ "mechanism improves prediction of the **rare DDI outcome**." Decompose the outcome:
- **Clinical-truth form (`Y*`):** the estimand is `E[Y* | features]`. The dataset contains only
  `O = g(Y*, Rp, X)` with `Rp, X` **unobserved confounders** and `g` a non-invertible biased
  projection. No observed set satisfies the **back-door** criterion (confounders `Rp, X` unobserved),
  and there is **no observed mediator/instrument** for a **front-door** identification. Adding
  drug-intrinsic `M` supplies neither `Y*` nor an instrument for `O→Y*`. ⇒ `E[Y*|features]` is **not
  identifiable** from TWOSIDES + any drug-intrinsic annotation. **This is the "target itself is not
  observable" condition (option C) — proven, not asserted.** ∎
- **Observed-signal form (`O`):** `E[O | features]` **is** identifiable (`O` observed). But the rare
  labels carry ~1–2 positives each (Phases 3.5/5): for a per-label improvement `Δ`, the estimator
  variance is `O(1/k)` with `k≈1–2` ⇒ **no finite-sample test has power** at the per-label level
  (Team-6 statistical bound). Only **mechanism-pooled** estimands (aggregating labels that share `M`)
  recover power — and that is exactly a *re-definition of the task*, not validation of H2 as stated. ∎

**Net:** H1 → identifiable with external drug-intrinsic `M` (option B). H2 → the clinical-truth form is
**unidentifiable in principle** (option C); the observed-signal form is identifiable but
**power-bounded** to pooled estimands.

## 7. Required external databases (drug-intrinsic ONLY; pair-level DDI tables excluded = leakage)
| rank | database | supplies | coverage | quality | license | difficulty | expected info gain |
|---|---|---|---|---|---|---|---|
| 1 | **DrugBank** | enzymes, transporters, targets (drug-intrinsic) | high (small molecules) | high (curated) | academic OK / commercial restricted | medium | **highest (PK+PD backbone)** |
| 1b | **Flockhart / FDA CYP table** | CYP substrate/inhibitor/inducer | medium | high | free | **low** | **highest per-effort (minimal sufficient)** |
| 2 | **ChEMBL** | drug→target bioactivity | very high | high (quantitative) | open (CC-BY-SA) | medium (needs binarization) | high (PD targets) |
| 3 | **PharmGKB** | PK/PD + pharmacogenomics + some immune (HLA) | medium | high (clinically curated) | CC | medium | high (clinical PK/PD, idiosyncratic) |
| 4 | **DGIdb** | drug–gene interactions (aggregator) | high | medium (aggregated) | open | low | medium (convenience target source) |
| 5 | **Reactome / KEGG** | target→pathway | high | high | open / KEGG bulk restricted | medium (UniProt mapping) | medium (pathway abstraction) |
| 6 | **UniProt / BindingDB** | protein metadata / binding affinities | high | high | open | low–medium | supporting glue |

## 8. Expected scientific gain per database
- **DrugBank / Flockhart:** unlocks the **PK axis** (CYP/transporter) — the dominant DDI mechanism →
  makes the *core* of H1 testable. Largest single gain.
- **ChEMBL:** unlocks the **PD/target axis** → completes H1's feature coverage.
- **PharmGKB:** adds **clinically validated** PK/PD + immune/HLA → quality + the idiosyncratic subset.
- **Reactome/KEGG:** adds **pathway abstraction** → tests whether mechanism lives at a higher level
  than individual targets. Marginal once targets exist.
- **None** changes H2's clinical-truth verdict (`Y*` stays unobserved).

## 9. Decision tree (what each acquisition buys)
- **DrugBank only →** PK (enzyme/transporter) + coarse PD (targets) become measurable → **H1 testable
  for ~the dominant mechanism axis**; pathways absent; H2 clinical-form still C, observed-form power-bounded.
- **DrugBank + PharmGKB →** above + clinically curated PK/PD + HLA/idiosyncratic labels → **H1 testable
  robustly**, including the immune subset; quality up; H2 unchanged (C / power-bounded).
- **DrugBank + ChEMBL + Reactome →** full PK + quantitative PD targets + pathway abstraction → **the
  most complete mechanism-encoding audit possible**; can localize mechanism at target *and* pathway
  level; **still cannot validate H2's clinical form** (`Y*` unobservable) and the observed-signal
  improvement remains pooled-estimand-only.

## 10. Final recommendation (single verdict)
- **Literal mission question — "can H be validated using ONLY the current dataset?": NO.** The required
  variable `M` is absent; H1 is not testable; H2's target `Y*` is unobserved. (Eliminates option A.)
- **Decomposed verdict:**
  - **H1 (does the representation encode mechanism): B** — scientifically insufficient now, **salvageable
    by adding external drug-intrinsic annotations** (minimum: CYP table; complete: DrugBank+ChEMBL+
    Reactome). *Caveat from Phase 6.0:* the current frozen `R` is a **lossy subset of structure**
    (ΔAUROC(R−ECFP)=−0.207; beats structure on 0/24 chemistry labels), so the *most likely outcome of
    the now-testable H1 is a NEGATIVE* (no beyond-structure mechanism in the current representation) —
    but it becomes **decidable**, which is the point.
  - **H2 (improves rare DDI prediction):** **C for the clinical-truth form** (`Y*` unobservable — proven
    §6), and **B-but-power-bounded** for the observed-signal form (testable only as a mechanism-pooled
    estimand, never per-label).
- **One-letter answer to Team 10 (for the hypothesis as literally stated, "improve rare DDI
  prediction"): the binding constraint is the outcome side ⇒ B if "DDI" means the observed
  pharmacovigilance signal `O`; C if "DDI" means true clinical interaction `Y*`.** The project has
  always operated on `O` and forbidden clinical-causality claims ⇒ **operative verdict = B**, with the
  explicit, non-negotiable rider that the clinical form is **C** and that even B is bounded to
  mechanism-pooled estimands, not per-label rare prediction.

## 11. Probability the original biological vision is still scientifically recoverable
Decomposed (recoverable = "becomes a decidable scientific question and could yield a defensible result"):
- P(H1 becomes **testable** with external drug-intrinsic annotations) ≈ **90%** (the data exists and is
  drug-intrinsic/leakage-safe).
- P(the **current** representation actually contains beyond-structure mechanism | tested) ≈ **15%**
  (Phase 6.0: `R` ⊆ structure, lossy; strong prior toward a negative).
- P(a mechanism-informed analysis demonstrates a **real, CI-backed improvement on the observed
  rare-signal**, given external biology + the sparsity ceiling, as a **pooled** estimand) ≈ **25%**.
- P(validating the **clinical-truth** form from TWOSIDES, ever) = **0%** (`Y*` unobservable).

**Headline probability that the original biological vision is scientifically recoverable: ≈ 20–25%.**
It is *recoverable as a decidable question* (~90%) but *recoverable as a positive validated result* is
low (~15–25%) and *recoverable as a clinical-causality result on this data* is **zero**. The honest
posture: the missing information (`M`) is obtainable and would make the question decidable; the
evidence already in hand predicts the answer is likely "no beyond-structure mechanism in the current
representation," and the rare-OUTCOME side is, and will remain, the hard wall.

## Most important rule (answered)
**Biology is partially recoverable as information, not as validation.** The *mechanism feature* `M` is
recoverable (external, drug-intrinsic) → H1 becomes decidable. The *outcome* `Y*` is **not** recoverable
from spontaneous-report data by any annotation → H2's clinical form is **provably impossible** here.
Minimum additional information to make the recoverable part decidable: **a drug-intrinsic CYP-isoform
membership table**, then DrugBank/ChEMBL/Reactome for full PK/PD/pathway coverage.

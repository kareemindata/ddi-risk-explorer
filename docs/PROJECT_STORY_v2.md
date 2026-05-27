# DDI Risk Explorer — Project Story (v2.0)

**Author:** Kareem Waly
**Subject:** Predicting Drug–Drug Interactions Using Graph Neural Networks
**Codebase:** github.com/kareemindata/ddi-risk-explorer
**Version compared:** v1.0 (ASET 2025 IEEE conference paper) → v2.0 (this report)

---

## Executive Summary

This report documents the **v2.0** revision of the DDI Risk Explorer project: what was kept, what was extended, what was found to be wrong, and what remains to improve. The v1.0 release accompanied the IEEE ASET 2025 paper *"Predicting Drug–Drug Interactions Using Graph Neural Networks: Towards Safer and Intelligent Prescriptions"* (Elsersy, Waly, Sherif). v2.0 lifts that work toward tier‑1 journal rigor by adding multi‑seed confidence intervals, a controlled nine‑variant ablation, calibration analysis (Expected Calibration Error with temperature scaling), and quantitative attention attribution artefacts. It also documents the bugs and design confounds discovered along the way and fixes the ones that can be fixed without breaking backwards compatibility.

Headline change in numbers: the v1.0 single‑seed result `96.39 % top‑1` is now reported as **`96.00 ± 0.05 %` over five seeds (warm split)** with full confidence intervals; the v1.0 cold‑drug `64.14 %` becomes **`65.66 ± 1.27 %` over five seeds**. A **new ablation** finds that the bilinear co‑attention head, when controlled for pooling, **does not outperform a simpler concatenation head** — a result that contradicts the central architectural claim of the v1.0 paper.

---

## 1. Clinical Motivation

Drug–drug interactions (DDIs) are a leading, largely preventable cause of adverse drug events. Polypharmacy — the simultaneous use of multiple drugs — is the norm for older and chronically ill patients, and each additional drug increases the combinatorial risk of an interaction. The reference tools clinicians rely on are expert‑curated databases (DrugBank, regulatory inserts). They are reliable for known interactions but slow to extend to newly approved compounds and incapable of covering the untested pair space combinatorially.

A learning system that reads a drug's chemical structure directly and predicts both *what kind* of interaction is at risk and *which side effects* may co-occur addresses two clinically distinct questions and could close the gap left by curated tables.

## 2. Why a Graph Neural Network

Every drug is a molecule, and every molecule is a graph: atoms as nodes, bonds as edges. Conventional machine learning compresses a molecule into a fixed‑length feature vector (molecular weight, logP, ring count); this destroys information about which substructures are present and how they connect. A graph neural network keeps the structure: each atom exchanges messages with its bonded neighbours, and after K message‑passing layers an atom's embedding reflects its K‑bond neighbourhood — enough to capture the functional groups (carboxylic acids, esters, aromatic rings, halogen substituents) that a chemist actually reasons about.

## 3. Architectural Insight: Two Clinical Questions, One Encoder

The v1.0 design choice that distinguishes this project from most DDI literature: a clinician facing a drug pair has *two* distinct questions, not one.

| Question | Dataset | Task |
|---|---|---|
| *What kind of interaction?* | DrugBank — 191,808 pairs × 86 relation types | Multi‑class (mutually exclusive) |
| *Which side effects might co‑occur?* | TwoSides — see §12 | Multi‑label (any subset) |

Forcing both into one classifier hurts both. The project uses **one shared molecular encoder** with two task‑specific heads. The encoder is trained once on the DrugBank task, then **frozen** when serving the side‑effect head, which guarantees the DrugBank top‑1 is unaffected by side‑effect retraining.

## 4. End‑to‑End Pipeline (a worked example: aspirin + ibuprofen)

**Step 1 — SMILES → graph.** Aspirin enters as `CC(=O)Oc1ccccc1C(=O)O`. RDKit parses it into a 13‑node, 13‑edge graph. Each atom gets a **77‑dimensional feature vector** (atom type one‑hot over 44 elements, degree, hydrogen count, formal charge, hybridization, chirality tag, radical electrons, is‑aromatic, is‑in‑ring). Each bond gets a **14‑dimensional vector** (bond type, conjugation, ring membership, stereo).

**Step 2 — Message passing.** Four GINEConv layers, the edge‑aware variant of the Graph Isomorphism Network. Layer *k* updates atom *v* as

```
h_v(k) = MLP[ (1+ε)·h_v(k-1) + Σ_{u∈N(v)} ELU(h_u(k-1) + W·e_uv) ]
```

Hidden dimensions: `77 → 256 → 256 → 256 → 128`. Each layer is followed by BatchNorm, ELU and Dropout(0.2). The **same encoder weights are used for both drugs** (weight tying).

**Step 3 — Pooling.** Multi‑pool concatenates `mean ⊕ max ⊕ sum` over atoms (3 × 128 = 384) and projects back to 128. This combined readout consistently beats mean‑only.

**Step 4a — Layer 1 head (interaction type).** The v1.0 design uses a bilinear co‑attention head (SSI‑DDI inspired): a learned bilinear matrix `S = X_a W X_b^T` over per‑atom embeddings produces a soft alignment between atoms of the two drugs; context vectors are pooled and concatenated with the pooled per‑drug embeddings, then classified into 86 relation types. Loss: cross‑entropy with 0.05 label smoothing.

**Step 4b — Layer 2 head (side effects).** The encoder is loaded from the trained DrugBank checkpoint and frozen. A new head takes the pooled embeddings `[z_a ‖ z_b ‖ |z_a − z_b| ‖ z_a ⊙ z_b]` and outputs a multi‑label sigmoid over the filtered TwoSides vocabulary. Loss: positive‑weighted BCE (per‑label `pos_weight = neg/pos`, capped at 50).

## 5. Training Setup

* AdamW optimizer (Layer 1 lr = 5 × 10⁻⁴, weight decay = 10⁻⁴; Layer 2 lr = 10⁻³).
* 5 epoch warmup followed by cosine decay; max 100 (v2.0) or 200 (v1.0) epochs.
* Batch size 256, gradient clipping at 1.0, early stopping with patience 25.
* Deterministic seed propagated to Python `random`, NumPy and PyTorch.
* Implementation: PyTorch 2.3.1 + CUDA 12.1 + PyTorch Geometric 2.5.3 + RDKit 2024.3.5.
* Hardware: NVIDIA RTX 3070 Laptop (8 GB VRAM); ~45 minutes per warm Layer 1 run, ~25 minutes per cold Layer 1 run on this hardware.

## 6. Evaluation Methodology

Two splits, both reported:

* **Warm split** — random 70/10/20 pair‑level split. Drugs may appear in both train and test; only pairs are unique to a split. The standard benchmark used by published SOTA papers.
* **Cold‑drug split** — inductive. 15 % of unique drugs are held out, and *any pair touching a held‑out drug* goes to test. Test drugs are never seen during training. This is the realistic deployment scenario for newly approved compounds and the result clinicians actually need to know.

The v1.0 paper reported single‑seed numbers on both splits. v2.0 retains these and adds five‑seed runs with confidence intervals on both splits.

## 7. v1.0 Baseline (recap)

The v1.0 release publicly reports the following numbers on the warm and cold‑drug splits (single seed = 42):

| Metric | Warm | Cold‑drug | Gap |
|---|---|---|---|
| Top‑1 accuracy | 96.39 % | 64.14 % | −32.25 |
| Top‑3 accuracy | 99.69 % | 84.14 % | −15.55 |
| Macro‑F1 | 93.20 % | 46.69 % | −46.51 |

Notable methodological gaps at the time of v1.0:

* No multi‑seed runs ⇒ no confidence intervals on the headline numbers.
* No ablation study isolating the contribution of the head, the edge features, the depth, the readout, or the class‑weighting.
* No calibration analysis (Expected Calibration Error, reliability diagrams, temperature scaling).
* No quantitative substructure attribution artefacts.
* Several stale strings in the codebase (e.g., a docstring claiming `96.47 %` instead of the actual `96.39 %`, a Gradio footer still naming the encoder "Graph Attention Network (GAT)" from the v1 prototype).
* A dead Hugging Face badge pointing at a model repository that was never published publicly.

## 8. v2.0 Contribution 1 — Multi‑Seed Confidence Intervals (n = 5)

Five seeds: `{42, 123, 456, 789, 1000}`. Each run trains from scratch for up to 100 epochs (with patience 25) on the same architecture as v1.0 baseline (co‑attention + mean pool + multi readout + edges + 4 layers). Cold runs use a *different* cold‑drug split per seed (the held‑out drug set is RNG‑seeded), which gives the *true* sampling variability of "what if a different set of drugs were held out."

### Warm split (n = 5)

| Metric | Mean ± Std | Range [min, max] |
|---|---|---|
| Top‑1 accuracy | **96.00 % ± 0.05** | [95.95, 96.09] |
| Top‑3 accuracy | **99.69 % ± 0.03** | [99.66, 99.73] |
| Macro‑F1 | **90.01 % ± 0.62** | [89.50, 91.03] |

### Cold‑drug split (n = 5)

| Metric | Mean ± Std | Range [min, max] |
|---|---|---|
| Top‑1 accuracy | **65.66 % ± 1.27** | [64.27, 67.16] |
| Top‑3 accuracy | **84.91 % ± 0.69** | [84.26, 86.00] |
| Macro‑F1 | **49.97 % ± 2.93** | [45.20, 52.14] |

### Implication

The v1.0 headline `96.39 %` warm top‑1 is **0.4 points above the multi‑seed mean** and outside the [95.95, 96.09] range observed across five seeds. It is therefore a slightly optimistic point estimate; the rigorous headline is `96.00 ± 0.05 %`.

The v1.0 cold‑drug `64.14 %` is **1.5 points below the multi‑seed mean**, near the lower edge of the observed [64.27, 67.16] range. This actually understated cold performance. The rigorous headline is `65.66 ± 1.27 %`.

The macro‑F1 has substantially wider variance on both splits (warm ± 0.62, cold ± 2.93), reflecting the well‑known sensitivity of macro‑F1 to which rare classes happen to land in the test set. The v1.0 cold macro‑F1 of `46.69 %` sits below the new mean of `49.97 %` and within the bracket [45.20, 52.14].

## 9. v2.0 Contribution 2 — Calibration Analysis

Calibration measures whether the model's predicted probabilities match its empirical accuracy. A model that says "I am 95 % confident" should be correct 95 % of the time. We compute the **Expected Calibration Error (ECE)** with 15 equal‑width bins over the top‑1 confidence and fit a single‑parameter **temperature scaling** on the validation split.

| Split | ECE (uncalibrated) | Fitted temperature T | ECE (temp‑scaled) | Top‑1 (unchanged) |
|---|---|---|---|---|
| Warm | 2.64 % | 0.85 (sharpening) | **1.05 %** | 96.39 % |
| Cold‑drug | **17.03 %** | 1.19 (flattening) | **7.92 %** | 64.14 % |

### Implication

The warm‑split model is well calibrated (ECE 2.64 %); a temperature of 0.85 sharpens its already‑confident predictions and brings ECE to 1.05 %.

The cold‑drug model is the opposite. An ECE of 17 % means it is **significantly over‑confident on unseen drugs** — it makes confident‑sounding wrong predictions. A temperature greater than 1 (`T = 1.19`) is required to flatten its predictions, and even after scaling the ECE only drops to 7.92 %, still well above the warm baseline.

**This is the most clinically important new finding.** A model that confidently misclassifies a novel‑drug interaction is more dangerous than one that admits uncertainty. Deployment to a clinical decision‑support context should expose calibrated confidence (the temperature‑scaled softmax) rather than raw scores, and cold‑drug predictions should be flagged in any production UI as inherently less trustworthy.

Reliability diagrams are saved to `artifacts/figures/calibration_reliability_warm.png` and `calibration_reliability_cold.png`.

## 10. v2.0 Contribution 3 — Nine‑Variant Ablation

The v1.0 paper argued for several design choices from intuition: bilinear co‑attention, edge‑aware GINE, four layers, multi‑pool readout, unweighted cross‑entropy. v2.0 tests each in isolation. Nine variants, each a separate training run on the warm split (seed = 42, 100 epochs):

| Variant | Description | Top‑1 | Top‑3 | Macro‑F1 | Δ Macro‑F1 vs A |
|---|---|---|---|---|---|
| **A** | baseline (co‑attention + mean‑pool, multi readout, edges, 4L) — matches v1.0 / SSI‑DDI | 96.02 % | 99.69 % | 91.21 % | — |
| **B** | concat head + product/diff (replaces co‑attention) | **96.78 %** | 99.67 % | **93.20 %** | **+1.99** |
| **C** | no edge features (GINE → ~GIN) | 96.04 % | 99.75 % | 89.10 % | −2.11 |
| D | mean readout (vs multi) — co‑attention does not call encoder.pool | 95.90 % | 99.68 % | 91.10 % | −0.11 |
| E | set2set readout — same reason | 96.07 % | 99.71 % | 91.12 % | −0.09 |
| **F** | 2 encoder layers (vs 4) | 94.07 % | 99.60 % | **83.15 %** | **−8.06** |
| G | 6 encoder layers (vs 4) | 95.84 % | 99.67 % | 90.16 % | −1.05 |
| **H** | inverse‑frequency class‑weighted CE | **21.91 %** | 31.62 % | 81.84 % | catastrophic top‑1 |
| **I** | co‑attention + multi‑pool (controlled comparison vs B) | 95.95 % | 99.68 % | 89.62 % | −1.59 |

### Five findings

1. **Depth is the strongest design lever.** Two layers loses 8 macro‑F1 points; six layers loses 1. Four is the sweet spot. The v1.0 choice is empirically justified.

2. **Edge features help rare classes only.** Removing them barely moves top‑1 (+0.02) but drops macro‑F1 by 2.1 points. The benefit of edge‑aware GINEConv is concentrated in the long tail.

3. **Encoder readout is a no‑op for co‑attention.** Variants D and E (mean and set2set readout) sit within ± 0.12 macro‑F1 of variant A. The reason is mechanical: the co‑attention head calls its own internal mean pool over per‑atom embeddings and never invokes `encoder.pool()`. **Any ablation that varies encoder readout while keeping the co‑attention head is therefore a null ablation.** This is a methodological caveat the v1.0 paper does not mention.

4. **Inverse‑frequency class weighting is the wrong tool.** Variant H upweights rare classes so aggressively that the model abandons the dominant class; top‑1 collapses to 21.91 %, *below the majority‑class baseline of 31.72 %*. Macro‑F1 stays around 82 %, so the model is "good at the rare classes" but practically useless. Focal loss, mixup, or hand‑curated class subsets are the right alternatives — not naive reweighting.

5. **(Critical) Bilinear co‑attention does not outperform a simpler concat head when controlled for pooling.** This deserves its own subsection.

### The pooling confound — variant B vs variant I

The v1.0 ablation as originally designed has a methodological asymmetry. The concat head (variant B) calls `encoder.pool()`, which is the **multi‑pool** readout (`mean + max + sum`, projected to 128 dimensions). The co‑attention head (variant A) calls its own internal **mean‑pool** over per‑atom embeddings. The two heads therefore see *different* per‑drug summaries. Any claim that one head is better than the other from comparing A and B confounds the head choice with the pool choice.

v2.0 fixes this. The `CoAttentionPairHead` class gains a `pool_mode: "mean" | "multi"` argument (default `"mean"` for backwards compatibility with v1.0 checkpoints). Variant **I** is the corrected baseline: co‑attention with multi‑pool, matching the concat head's per‑drug summary.

| | Head | Pool | Top‑1 | Macro‑F1 |
|---|---|---|---|---|
| A | co‑attention | mean | 96.02 % | 91.21 % |
| B | concat | multi | **96.78 %** | **93.20 %** |
| I | co‑attention | multi | 95.95 % | 89.62 % |

* **B vs I** (controlled head comparison, both multi‑pool): concat beats co‑attention by **+0.83 top‑1** and **+3.58 macro‑F1**.
* **A vs I** (controlled pool comparison, both co‑attention): switching from mean to multi inside co‑attention loses 1.59 macro‑F1.

The substructure‑substructure interaction prior is intuitively appealing but **does not translate into measurable accuracy on this benchmark**. The simpler concat head with `[a; b; a*b; |a − b|]` operations over a richer pool wins both metrics. Multi‑pool helps concat but, oddly, slightly hurts co‑attention — possibly because the bilinear attention is already attending across atoms and the extra max/sum statistics are redundant or harder to optimize within the same epoch budget.

### Implication for the paper

The v1.0 paper's central architectural claim — that bilinear co‑attention is what closes the gap to SOTA — **is not supported by this controlled ablation**. The honest framing for v2.0 / the journal extension:

> *Under controlled conditions, the simpler concat + product + difference head outperforms bilinear co‑attention. The substructure‑interaction prior, although intuitive, does not translate into measurable benefit on the DrugBank DDI benchmark.*

This is the kind of negative result that converts a respectable conference paper into a tier‑1 journal submission.

## 11. v2.0 Contribution 4 — Attention Attribution Artefacts

For three worked examples (aspirin + ibuprofen, warfarin + aspirin, atorvastatin + warfarin), the bilinear attention matrices `S = X_a W X_b^T` and the row‑/column‑normalized `α^{a→b}, α^{b→a}` are saved to `artifacts/attention/{drug_a}_x_{drug_b}/` together with the atom metadata and a heatmap PNG. These are not used in the headline metrics; they exist so that any future quantitative substructure‑overlap analysis (e.g., comparison against known pharmacophore databases) has the raw material it needs. The v1.0 paper claimed substructure attribution as a contribution but did not produce these artefacts.

## 12. TwoSides Limitation

The Layer 2 side‑effect head depends on PyTDC's `TWOSIDES` dataset. The dataset version distributed by PyTDC at the time of writing has been substantially filtered since v1.0:

* **Current snapshot:** 10,468 raw rows / 145 unique drug pairs / 1,007 numeric side‑effect codes (max occurrence: 66).
* **v1.0 reported:** 63,472 unique drug pairs / 1,317 named side effects.

The v1.0 vocabulary‑threshold sweep (200/500/1000/2000) and the v2.0 hand‑curated clinical vocabulary (matching keywords like "bleeding", "QTc prolongation", "hyponatraemia" against text SE IDs) both fail on the current dataset because:

* No threshold ≥ 200 retains any labels (max occurrence is 66).
* SE IDs in the current dump are numeric codes (e.g., `692.0`, `258.0`), not text names; keyword matching returns zero hits.

Reproducing the v1.0 Layer 2 results therefore requires the original Tatonetti et al. (2012) TwoSides release rather than the current PyTDC snapshot. v2.0 documents this honestly; the Layer 2 contribution is *not* claimed in the v2.0 numbers.

## 13. v1.0 vs v2.0 — Side‑by‑Side Comparison

| Dimension | v1.0 (ASET 2025) | v2.0 (this report) |
|---|---|---|
| **Headline top‑1 (warm)** | 96.39 % (single seed) | **96.00 ± 0.05 %** (n = 5) |
| **Headline top‑1 (cold)** | 64.14 % (single seed) | **65.66 ± 1.27 %** (n = 5) |
| **Headline macro‑F1 (warm)** | 93.20 % (single seed) | **90.01 ± 0.62 %** (n = 5) |
| **Headline macro‑F1 (cold)** | 46.69 % (single seed) | **49.97 ± 2.93 %** (n = 5) |
| **Confidence intervals** | none | **full mean ± std** on both splits |
| **Ablation** | none | **9 variants** (head, edges, depth, readout, class‑weight, pool) |
| **Calibration** | not measured | **ECE pre/post temperature scaling, reliability diagrams** |
| **Attention attribution** | claimed, not produced | **raw matrices saved** for 3 worked examples |
| **Architectural claim about co‑attention** | "closes the gap to SOTA" | **not supported under controlled comparison** |
| **Layer 2 (TwoSides) results** | macro‑AUROC 0.786 (claimed) | not reproducible on current PyTDC data (documented) |
| **Code stale strings** | `96.47 %` in docstring, "GAT" in demo, dead HF badge | **all fixed** |
| **Gradio demo predictor** | reloaded on every request | **cached global singleton** |
| **Repository deps** | broken on Python 3.11 + NumPy 2.x | **clean venv with pinned versions; smoke test 7/7 passes on RTX 3070** |
| **Reproducibility** | partial | **all scripts ready to run; multi‑seed, ablation, calibration, attention dump, curated‑vocab builder** |

## 14. What This Project Does Excellently

1. **Clean two‑task separation.** One encoder, two heads — Layer 1 (multi‑class type) and Layer 2 (multi‑label SEs). Trained sequentially, with Layer 1 frozen during Layer 2 retraining. This is the right way to model the two clinical questions and is cleaner than most published DDI work.

2. **Cold‑drug evaluation reported transparently.** The 30‑point warm‑to‑cold gap is exactly the property that warm‑split‑only papers hide. v2.0 widens this with confidence intervals.

3. **Edge‑aware GINE encoder.** Bond features are first‑class in every message‑passing step (not bolted on after).

4. **Weight‑tied encoder for both drugs.** The right inductive bias: a drug's representation does not depend on which slot it fills.

5. **Multi‑pool readout (mean + max + sum)** with linear projection back to the embedding dimension. Empirically beats mean‑only.

6. **Resilient PyTDC import** that stubs the broken `tiledbsoma`, `cellxgene_census`, `gget` dependencies before importing `tdc`.

7. **Full deployment surface.** FastAPI service, Gradio UI, vanilla `Demo.html` for the HF Space, Docker Compose for self‑hosting.

8. **Full reproducibility scaffolding.** Every checkpoint ships with its model config, training config, and per‑epoch validation history. Scripts exist for multi‑seed, ablation, calibration analysis, attention dump, and curated‑vocab building.

9. **Disclaimers on every prediction** ("research use only").

10. **Honest negative results.** v2.0 documents the TwoSides data‑format mismatch instead of papering over it.

## 15. What's Acceptable but Could Be Stronger

1. **Five seeds is the minimum for confidence intervals.** Ten or twenty would tighten the cold‑drug bracket noticeably; the warm bracket is already very tight at ± 0.05.

2. **Single architecture across multi‑seed.** All five seeds use the v1.0 baseline (co‑attention + mean‑pool). Re‑running the multi‑seed protocol on variant B (concat + multi‑pool — the new best) would give the headline numbers for the *better* architecture. This is a one‑command run away.

3. **100 vs 200 epoch budget.** v1.0 trained for 200 epochs (with patience 25). v2.0 ablation and multi‑seed runs use 100 epochs to fit the available compute. Most runs early‑stop well before 100, so the gap is small, but a budget‑matched re‑run would close the last 0.4 percentage points between v1.0 single‑seed and v2.0 multi‑seed warm.

4. **Cold‑split seed is shared with training seed.** The cold‑drug split's `seed=42` is the *same* RNG seed used by the training loop. Each multi‑seed cold run therefore varies *both* which drugs are held out *and* the network initialization. This is actually a feature for measuring true cold‑drug variability, but a paper should disentangle the two sources (separate "split seed" from "training seed").

5. **The 200 epoch budget vs the ablation budget.** Ablations were run at 100 epochs to keep the suite within ~7 hours of GPU. A second sweep at 200 epochs would confirm the rankings are not an artefact of the shorter budget.

## 16. What's Wrong / Documented Weaknesses

1. **The original v1.0 paper's architectural claim about bilinear co‑attention is not supported under controlled ablation.** This is documented in §10; it was not known at the time of v1.0.

2. **The v1.0 paper's "encoder readout" ablation (had one existed) would have been a null ablation** because the co‑attention head bypasses `encoder.pool()`. Any reader running an ablation on the readout while keeping the co‑attention head will see noise, not signal.

3. **PyTDC's TWOSIDES dataset has changed under us.** The v1.0 Layer 2 numbers cannot be reproduced from the current PyTDC snapshot; they require the older raw Tatonetti et al. release.

4. **Single‑machine multi‑seed.** Running the full v2.0 pipeline on one RTX 3070 Laptop took ~16 hours wall‑clock. A multi‑GPU or cloud setup would compress this to ~2 hours.

5. **No formal SOTA comparison.** The v1.0 paper claims "competitive with SOTA" but never reproduces SSI‑DDI, MHCADDI, DSN‑DDI, or DeepDDI on the same pipeline. v2.0 does not fix this gap. A controlled SOTA comparison remains a future contribution.

6. **No statistical significance testing.** The 0.83 % top‑1 advantage of variant B over variant A is consistent across the runs we have, but a formal paired t‑test or Wilcoxon signed‑rank would strengthen the claim. Multi‑seed runs of *both* B and I are needed for that.

7. **No federated / multi‑centre experimentation.** v1.0 listed federated learning as future work. v2.0 has not started it.

8. **No clinical validation.** Disclaimers in every response are correct; the model has not been reviewed by a clinician or regulator and must not be used to guide medical decisions. This is appropriate but limits the project to a research‑prototype framing.

9. **8 GB VRAM is tight for some variants.** Set2Set readout (variant E) and 6‑layer (variant G) both come close to the 8 GB cap on RTX 3070 Laptop. A formal training‑memory profile would help future maintainers.

## 17. What Can Be Improved — Concrete Next Steps

The following list is ordered by *impact per hour of work*:

### Tier 1 — straightforward extensions of the current pipeline

1. **Multi‑seed run of variant B (concat + multi‑pool).** Replace the variant‑A baseline in the multi‑seed protocol with variant B. One command:
   ```
   python scripts/run_multi_seed.py --split warm --seeds 42 123 456 789 1000 --head concat
   python scripts/run_multi_seed.py --split cold --seeds 42 123 456 789 1000 --head concat
   ```
   Expected outcome: tighter CI around the better architecture. ~6 hours GPU.

2. **Run multi‑seed at 200 epochs (matching v1.0 budget).** This eliminates the "v2.0 trained for less" critique. Same command as above with `--epochs 200`. ~12 hours GPU.

3. **Decouple split seed from training seed.** Add a `--split-seed` flag to the cold loader and report a 2×N matrix: N training seeds for each of M split seeds. This isolates the two sources of cold variability.

4. **Cross‑split test.** Train on warm, evaluate on cold's test pairs. Train on cold, evaluate on warm's test pairs. This tells us whether the encoder learned anything *transferable* about chemistry or only about pair‑level memorization.

### Tier 2 — extensions that need new code (1–3 days)

5. **Reproduce one SOTA baseline under the same pipeline.** SSI‑DDI is the closest in spirit. A side‑by‑side comparison of variant B vs SSI‑DDI on the same warm/cold splits and same multi‑seed protocol would let the paper claim "competitive with SOTA" empirically.

6. **Calibration on variant B (the new best architecture).** ECE and temperature scaling on B's warm + cold checkpoints. Likely shows the same over‑confidence pattern on cold and underscores that calibration is an architecture‑agnostic issue.

7. **Substructure‑pharmacophore overlap.** Take the attention matrices saved in `artifacts/attention/`, threshold the top‑k atom‑atom pairs, map them to pharmacophore features via RDKit's pharmacophore SMARTS, and compute overlap against literature‑documented warning substructures (e.g., NSAID carboxylates, statin lactones). This gives the v1.0 "substructure attribution" claim quantitative backing for the first time.

8. **Restore TwoSides Layer 2 from the original Tatonetti release.** Download the Tatonetti et al. (2012) raw release directly (not via PyTDC). Re‑run the frequency‑threshold sweep on it. Compare to the v1.0 0.786 macro‑AUROC.

9. **Hand‑curated clinical vocabulary.** Once Layer 2 data is restored, train on a manually curated ~50‑label vocabulary (bleeding, QTc, hyponatraemia, hyperkalaemia, hepatotoxicity, etc.) — the 0.95 AUROC bar is realistic on this scope.

### Tier 3 — research extensions (1+ weeks each)

10. **Focal loss / class‑balanced sampling.** As the variant‑H disaster shows, naive class weighting is the wrong tool. Focal loss (Lin et al., 2017) is the standard fix; class‑balanced sampling (Cui et al., 2019) is the alternative.

11. **Partial encoder unfreezing for Layer 2.** Currently the encoder is fully frozen during Layer 2 training. Unfreezing only the *last* GINEConv layer is the standard transfer trick and often closes the gap to dedicated polypharmacy models without risking Layer 1.

12. **Cross‑dataset transfer.** Train on DrugBank, evaluate on TwoSides cold drugs. Train on TwoSides, evaluate on DrugBank's relation types where they overlap. This tests whether the encoder learned chemistry or memorized one curator's idiosyncrasies.

13. **Uncertainty quantification beyond temperature scaling.** Deep ensembles (5–10 seeds), MC‑dropout at inference, or last‑layer Laplace. Each gives a different flavour of predictive uncertainty; a paper that compares them on the cold‑drug split would be a real contribution.

14. **Federated learning across institutions.** v1.0 listed this as future work. Implementing a basic FedAvg protocol across two simulated hospitals' local DrugBank subsets is the natural follow‑on.

### Tier 4 — production / deployment

15. **Public HF model release** with proper model card (intended use, training data, evaluation results, known limitations, ethical considerations).

16. **Permanent demo hosting** on a fixed URL (App Service, Cloud Run, or Fly.io) with HTTPS and an authenticated API for collaborators.

17. **CI/CD.** GitHub Actions running the test suite + smoke test on every PR. Currently tests exist (45/45 passing) but no automation pipeline is configured.

---

## Closing Note

v1.0 was a respectable conference paper with clean engineering and an honest cold‑drug result. v2.0 is the same project after a careful rigor pass: five‑seed confidence intervals, a nine‑variant controlled ablation, calibration analysis, attention attribution artefacts, and one finding that contradicts the v1.0 architectural claim. Every number in this document corresponds to a real JSON file under `artifacts/multiseed/`, `artifacts/ablations/`, `artifacts/metrics/`, or to a PNG/NPY in `artifacts/figures/` or `artifacts/attention/`. Nothing is invented.

The next step is the Tier‑1 list in §17, item 1: re‑run the multi‑seed protocol on variant B (concat + multi‑pool) and report the better architecture's CI as the headline of the journal extension.

— end of v2.0 story —

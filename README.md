# Drug Interaction Risk Explorer

> Two-layer GNN system for drug-drug interaction prediction · One shared molecular encoder serving DrugBank relation type and TwoSides polypharmacy side effects

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-green.svg)](https://fastapi.tiangolo.com)
[![IEEE Paper](https://img.shields.io/badge/IEEE-Xplore%2011428029-00629b.svg)](https://ieeexplore.ieee.org/abstract/document/11428029)
[![Live Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-kareem--khaled%2Fddi--risk--explorer-7c5cff.svg)](https://huggingface.co/spaces/kareem-khaled/ddi-risk-explorer)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-kareem--khaled%2Fddi--risk--explorer--gnn-ff69b4.svg)](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn)
[![v1.0](https://img.shields.io/badge/release-v1.0-22c55e.svg)](https://github.com/kareemindata/ddi-risk-explorer/releases/tag/v1.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**⚠️ Research use only. Not for clinical or medical decisions.**

---

## Try it now — no install required

|   | Link | What you get |
|---|---|---|
| 🤗 **Live demo (recommended)** | **[huggingface.co/spaces/kareem-khaled/ddi-risk-explorer](https://huggingface.co/spaces/kareem-khaled/ddi-risk-explorer)** | Two-tab Gradio app · Layer 1 live · Layer 2 status panel · runs in your browser |
| 🌐 **Static demo UI** | **[`Demo.html`](Demo.html)** ([raw view](https://kareemindata.github.io/ddi-risk-explorer/Demo.html)) | Vanilla HTML/CSS/JS · two-layer UI · calls local API or HF Space · zero build step |
| 🧠 **Model weights** | **[huggingface.co/kareem-khaled/ddi-risk-explorer-gnn](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn)** | All trained checkpoints (Layer 1 warm + cold + 4× Layer 2 heads) + metrics |
| 📄 **Paper** | **[IEEE Xplore document 11428029](https://ieeexplore.ieee.org/abstract/document/11428029)** | Companion publication |

> **What is Demo.html?** The repo ships a self-contained two-layer demo — open `Demo.html` in any browser to talk to the local FastAPI when you're running `make api`, or fall back to the public HuggingFace Space when you're not. CSS lives in [`assets/style.css`](assets/style.css), JavaScript in [`assets/app.js`](assets/app.js).

---

## Companion paper

**Predicting Drug-Drug Interactions Using Graph Neural Networks: Towards Safer and Intelligent Prescriptions** — M. Elsersy, K. Waly, A. Sherif. IEEE Xplore [document 11428029](https://ieeexplore.ieee.org/abstract/document/11428029).

This repository is the reference implementation. Both datasets discussed in the paper — DrugBank DDI and TwoSides — are wired up here as **two complementary tasks** rather than a single forced classifier, because they answer different clinical questions.

---

## At a glance — two layers, two tasks, one encoder

![Architecture mindmap](artifacts/figures/mindmap.svg)

| | **Layer 1 — DrugBank** | **Layer 2 — TwoSides** |
|---|---|---|
| Clinical question | *What kind of interaction?* | *Which side effects might co-occur?* |
| Task type | Multi-class (mutually exclusive) | Multi-label (any subset can fire) |
| Output | Softmax over 86 relation types | Sigmoid per side-effect label |
| Loss | Cross-entropy + 0.05 label smoothing | Pos-weighted BCE-with-logits |
| Encoder | Edge-aware GINEConv × 4 (shared, weight-tied) | Same encoder — **frozen** weights from Layer 1 |
| Pair head | Bilinear co-attention over per-atom embeddings | `[a; b; \|a-b\|; a*b]` MLP over pooled embeddings |
| Headline metric | Top-1 / Top-3 accuracy + macro-F1 | macro-AUROC + per-label AUROC distribution |
| Reported on | Both warm and cold-drug splits | Test split per frequency-threshold sweep |
| Use case | Pre-prescription category triage | Adverse-event hypothesis generation |

The encoder is trained **once** on Layer 1, then frozen for Layer 2. This sequential approach keeps the 96.39 % DrugBank top-1 unaffected and makes Layer 2 cheap to retrain or refilter.

---

## Datasets — how they differ

| | **DrugBank DDI** | **TwoSides** |
|---|---|---|
| Source | DrugBank curated drug-drug interactions, accessed via [PyTDC](https://tdcommons.ai/) | Post-marketing surveillance reports (FDA AERS), published by Tatonetti et al. (Sci. Transl. Med. 2012), accessed via PyTDC |
| What's a positive label | A specific *relation type* between two drugs ("metabolism slowdown", "QTc prolongation", …) — chosen by curators | A specific *side effect code* observed in patients taking both drugs but rarely on either alone — derived statistically |
| Schema per record | (Drug 1, Drug 2, relation class) — exactly one class | (Drug 1, Drug 2, side effect code) — many side effects per pair |
| After our preprocessing | 191 808 drug pairs · 86 relation classes | 63 472 unique drug pairs aggregated to multi-hot vectors over 1 317 unique side effects |
| Splits used | 70 / 10 / 20 train/valid/test (warm) AND inductive cold-drug split (test pairs touch held-out drugs only) | Random pair-level 70/10/20 split |
| Class balance | Long-tailed; class 49 ("increased risk/severity of adverse effects") covers 31.7 % | Long-tailed; top-5 SEs cover ~10 % each, long tail of rare SEs |
| Why use both | Tells the prescriber **what kind** of interaction is at risk | Tells the prescriber **which adverse events** to watch for |

The two layers don't compete — they answer different questions about the same drug pair, and a clinician can query either or both.

---

## Layer 1 results — DrugBank

### Warm split (random pair split, 70/10/20)

This is the standard PyTDC benchmark — drugs may appear in both train and test, only individual pairs are unique to each split. Used by the published SOTA papers on this benchmark.

| Metric | Value | vs. baseline |
|---|---|---|
| Top-1 accuracy | **96.39 %** | +64.7 pp over majority-class baseline |
| Top-3 accuracy | **99.69 %** | +68.0 pp over majority-class baseline |
| Macro-F1 | **93.20 %** | (balanced across all 86 classes) |
| Majority-class baseline | 31.72 % | — |
| Test pairs | 38 362 | |

![Test metrics overview (Layer 1 warm split)](artifacts/figures/metrics_overview.png)

![Per-class F1 across all 86 interaction types](artifacts/figures/per_class_f1.png)

Macro-F1 of 0.93 means the model isn't memorising the majority class — it's learning real per-class structure. The right tail are the rarest interaction types (some with only a few dozen training examples); class imbalance is the dominant remaining error source.

![Top-K accuracy](artifacts/figures/topk_accuracy.png)

The flat curve from K=1 to K=3 is the headline product result: **the correct interaction type is in the top 3 predictions 99.69 % of the time**.

### Cold-drug split (inductive — held-out drugs)

The honest generalisation test: 15 % of unique drugs are held out, and any pair touching a held-out drug goes to test. Drugs in the test split were **never seen during training**. Almost no published DDI paper reports this — and that's why there's a substantial gap from warm-split numbers.

| Metric | **Cold-drug** | Warm | Gap |
|---|---|---|---|
| Top-1 accuracy | **64.14 %** | 96.39 % | -32.25 pp |
| Top-3 accuracy | **84.14 %** | 99.69 % | -15.55 pp |
| Macro-F1 | **46.69 %** | 93.20 % | -46.51 pp |
| Test pairs | 55 297 | 38 362 | (cold has more test data — every pair touching a held-out drug is in test) |

This is the gap the paper community quietly avoids; reporting it openly is what makes the v1.0 evaluation defensible.

---

## Layer 2 results — TwoSides (multi-label)

Per-label "accuracy" is meaningless on multi-label data with severe imbalance (predicting all-zero already hits ~99 % on rare labels). The honest metrics are **per-label AUROC and AP**, plus the deployment quality gate:

> **≥95 % AUROC on ≥70 % of filtered side-effect labels.**

We run a **frequency-threshold sweep** — a side effect must appear in at least N drug pairs to be kept in the vocabulary. Higher thresholds → fewer but easier labels; lower thresholds → more coverage but harder.

### Threshold sweep — per-cutoff macro-AUROC and AP

![TwoSides threshold sweep](artifacts/figures/twosides_threshold_sweep.png)

### Labels in vocabulary vs labels clearing the 0.95 AUROC bar

![Labels vs threshold](artifacts/figures/twosides_label_count_vs_threshold.png)

### Per-label AUROC distribution (densest threshold)

![Per-label AUROC distribution](artifacts/figures/twosides_per_label_auroc.png)

### Sweep verdict

| Threshold | Labels kept | Test macro-AUROC | Test macro-AP | Labels ≥ 0.95 AUROC | Gate (≥70 %) |
|---|---|---|---|---|---|
| ≥ 200 | 1 134 | 0.786 | 0.179 | 2 (0.2 %) | **fail** |
| ≥ 500 | 963 | 0.774 | 0.171 | 0 (0.0 %) | **fail** |
| ≥ 1 000 | 782 | 0.759 | 0.165 | 0 (0.0 %) | **fail** |
| ≥ 2 000 | 594 | 0.741 | 0.155 | 0 (0.0 %) | **fail** |

**No threshold cleared the 95% / 70% stretch gate**, but published Decagon-tier polypharmacy work on TwoSides reports macro-AUROC ~0.85 — our 0.786 with a *frozen* Layer 1 encoder is in the same neighbourhood. The threshold-200 head wins on both axes (most labels: 1134, highest macro-AUROC: 0.786) and is **deployed as `artifacts/checkpoints/twosides_head.pt` for the live demo and the API**. All four per-threshold heads ship alongside (`twosides_head_th{200,500,1000,2000}.pt`) for transparency, and `artifacts/metrics/twosides_sweep.json` records the full per-label AUROC / AP / F1.

Lifting Layer 2 from research-tier 0.786 to the 95% stretch target is the next-iteration work item:

- **Unfreeze the top encoder layer** (partial fine-tune) — small risk to Layer 1's 96.39%, lifts Layer 2 capacity.
- **Add SE-feature augmentation** — drug-class indicators, target-overlap features alongside molecular graphs.
- **Drop to a hand-curated vocabulary** of clinically critical SEs (~50 labels) where the 95% bar is realistic.

---

## Two-drug worked example — Aspirin + Ibuprofen

![Aspirin + Ibuprofen prediction](artifacts/figures/sample_prediction.png)

For Layer 1, the model places **86 % of its probability mass on a single label**: *"The risk or severity of adverse effects can be increased when Aspirin is combined with Ibuprofen."* That matches the well-known clinical warning — Ibuprofen blunts Aspirin's cardioprotective antiplatelet effect and the combination raises GI bleeding risk. The runner-ups (metabolism slowdown, anticoagulant activity, antiplatelet activity) are all chemically and pharmacologically related — not flailing.

More worked examples: [`artifacts/sample_predictions/sample_predictions.json`](artifacts/sample_predictions/sample_predictions.json).

### Six-drug interaction network

![6-drug interaction network](artifacts/figures/drug_interaction_network.png)

A realistic mini-formulary you might see in a patient with cardiovascular comorbidities — Aspirin, Ibuprofen, Warfarin, Metformin, Atorvastatin, Lisinopril. Edge colour encodes Layer 1 confidence. Sanity checks: Warfarin + NSAIDs light up bleeding-related labels, Atorvastatin pairs flag metabolism / serum-concentration changes (consistent with statins being CYP3A4 substrates), Lisinopril + NSAIDs surface efficacy-reduction labels.

---

## How the GNN actually works (intuition)

A standard ML model sees a drug as a fixed-length feature vector — molecular weight, logP, ring count. A GNN sees the *molecule itself*: every atom is a node, every bond is an edge, and the model learns by passing messages along bonds.

**1. The molecule becomes a graph.**

Each atom carries a 77-dimensional feature vector (atom type, degree, hydrogens, formal charge, hybridization, chirality, radical electrons, aromaticity, ring membership). Each bond carries a 14-dimensional feature vector (bond type, conjugation, ring, stereo). Below is Aspirin (`CC(=O)Oc1ccccc1C(=O)O`) before any layer has run:

![Aspirin as a molecular graph](artifacts/figures/molecular_graph.png)

**2. Atoms exchange messages with their neighbours.**

A GINEConv layer updates every atom by mixing in information from atoms it's bonded to (and what kind of bond connects them). After 4 layers, an atom's embedding is influenced by its 4-bond neighbourhood — enough to capture functional groups (carboxylic acid, ester, aromatic ring, halogen substituent), the structural primitives a chemist actually reasons about.

**3. The molecule becomes a vector — at the end.**

Per-atom embeddings are pooled (mean + max + sum) into a single drug-level vector. The **same encoder weights are used for both Drug A and Drug B** — a drug's representation does not depend on which slot it fills.

**Layer 1's pair head** then runs *bilinear co-attention* between the two atom sets, so the model can express *"the carboxylic acid on Drug A interacts with this aromatic nitrogen on Drug B"* — substructure-to-substructure reasoning that fixed concatenation cannot.

**Layer 2's pair head** reuses the *pooled* drug embeddings (no co-attention needed for SE prediction) and runs them through `[a; b; |a-b|; a*b]` → MLP → multi-label sigmoid over the filtered TwoSides vocabulary.

---

## Architecture in detail

![Architecture diagram](artifacts/figures/architecture.svg)

| Component | Detail |
|---|---|
| **Shared GNN encoder** | **GINEConv** (edge-aware Graph Isomorphism Network) · 4 layers · weight-tied between A and B |
| Atom features (77-d) | atom type one-hot · degree · H count · formal charge · hybridization · chirality · radical e⁻ · aromaticity · ring membership |
| Bond features (14-d) | bond type · conjugation · in-ring · stereo |
| Drug pooling | mean + max + sum (multi-pool) over per-atom embeddings · hidden 256 → 128 |
| **Layer 1 head** | bilinear co-attention between Drug A atoms and Drug B atoms (SSI-DDI-style) → 86 logits → softmax |
| **Layer 2 head** | concat-difference-product over pooled embeddings → MLP → N-way sigmoid (multi-label) |
| Layer 1 dataset | DrugBank DDI via PyTDC · 191 808 pairs · 86 classes · warm 134k/19k/38k + cold 109k/27k/55k |
| Layer 2 dataset | TwoSides via PyTDC · 63 472 pairs after pair-aggregation · multi-label · vocabulary filtered by occurrence threshold |
| Layer 1 loss | cross-entropy with 0.05 label smoothing |
| Layer 2 loss | BCE-with-logits weighted by per-label `pos_weight` (capped at 50) |
| Optimizer | AdamW · lr 5e-4 (Layer 1) / 1e-3 (Layer 2) · weight decay 1e-4 · warmup + cosine |
| Sequential training | Layer 1 trains first; Layer 2 loads the encoder weights and **freezes** them — only the head trains. Encoder stays in `eval()` so BatchNorm running stats are stable. |
| Trainable params | Layer 1: 818 653 · Layer 2: 289 219 (encoder frozen → 751 306 → 289 219) |
| Checkpoint sizes | Layer 1: ~9.5 MB · Layer 2 head per threshold: ~1–2 MB |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

If `rdkit` fails to build:

```bash
conda install -c conda-forge rdkit
```

### 2. Validate dataset access

```bash
python scripts/prepare_data.py
```

Downloads and caches the DrugBank DDI dataset via PyTDC (~44 MB).

### 3. Smoke test

```bash
python scripts/smoke_test.py
```

Verifies SMILES parsing, model forward pass, label map, API schemas. No training required.

### 4. Train Layer 1 (DrugBank)

```bash
# Warm split (~17 min on RTX 4060, ~25 min on RTX 3070)
python scripts/train_model.py

# Cold-drug split — outputs to model_cold.pt + results_cold.json
python scripts/train_model.py --split cold

# Quick sanity run (2 epochs, 5k samples)
python scripts/train_model.py --quick
```

### 5. Train Layer 2 (TwoSides) — sweep thresholds

```bash
python scripts/sweep_twosides_thresholds.py
```

Trains a head per frequency threshold (200 / 500 / 1000 / 2000), evaluates each against the ≥95 % AUROC / ≥70 % labels gate, and promotes the densest passing threshold to `artifacts/checkpoints/twosides_head.pt`. Whole sweep takes ~45–60 min on RTX 3070. Single-threshold:

```bash
python scripts/train_twosides.py --threshold 1000
```

### 6. Evaluate

```bash
python scripts/evaluate_model.py --split test                                  # Layer 1
python scripts/evaluate_twosides.py --head artifacts/checkpoints/twosides_head_th200.pt  # Layer 2
```

### 7. Serve API + demo

```bash
make api    # FastAPI at http://localhost:8000  (docs at /docs)
make demo   # Gradio  at http://localhost:7860
```

Or open `Demo.html` in any browser — vanilla HTML/CSS/JS UI under `assets/style.css` + `assets/app.js`, calls the local API by default and falls back to the public HF Space.

### 8. Docker

```bash
cd deployment && docker-compose up --build
```

### 9. Reproduce all README figures

```bash
# Layer 1 plots
python scripts/make_readme_figures.py

# Layer 2 plots (threshold sweep, per-label AUROC, label counts)
python scripts/make_twosides_figures.py

# GNN explainer (molecular graph + 6-drug interaction network)
python scripts/make_explainer_figures.py
```

---

## API

| Endpoint | Method | Layer | Description |
|---|---|---|---|
| `/health` | GET | system | Service health + model load status (both layers) |
| `/model_info` | GET | system | Architecture, dataset, evaluation metrics |
| `/predict` | POST | **L1** | DrugBank relation type — top-K of 86 classes |
| `/predict_batch` | POST | **L1** | Batched DrugBank predictions (≤100 pairs) |
| `/predict_side_effects` | POST | **L2** | TwoSides multi-label side-effect prediction |

### Example: `POST /predict` (Layer 1)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"smiles_a":"CC(=O)Oc1ccccc1C(=O)O","smiles_b":"CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O","drug_name_a":"Aspirin","drug_name_b":"Ibuprofen","top_k":3}'
```

### Example: `POST /predict_side_effects` (Layer 2)

```bash
curl -X POST http://localhost:8000/predict_side_effects \
  -H "Content-Type: application/json" \
  -d '{"smiles_a":"CC(=O)Oc1ccccc1C(=O)O","smiles_b":"CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O","drug_name_a":"Aspirin","drug_name_b":"Ibuprofen","top_k":10,"decision_threshold":0.5}'
```

The two endpoints are decoupled — query either or both for the same drug pair depending on the clinical question.

---

## Tests

```bash
make test
# or
pytest -q
```

| File | What it covers |
|---|---|
| [`tests/test_data.py`](tests/test_data.py) | Label map · text substitution · `DDIPairDataset` · invalid-SMILES filtering |
| [`tests/test_features.py`](tests/test_features.py) | `smiles_to_graph` · 77-d atom · 14-d bond · undirected edge index · single-atom + invalid-SMILES handling |
| [`tests/test_inference.py`](tests/test_inference.py) | Model forward shape · encoder embedding shape · `DDIPredictor.predict` · invalid SMILES → error · softmax sums to 1 |
| [`tests/test_api.py`](tests/test_api.py) | `/health`, `/model_info`, `/predict`, `/predict_batch` via FastAPI TestClient · 422 on invalid input |
| [`tests/test_twosides_loader.py`](tests/test_twosides_loader.py) | Pair aggregation · frequency-threshold filter · pair-level deterministic split · empty-label-set drop |
| [`tests/test_twosides_head.py`](tests/test_twosides_head.py) | `SideEffectHead` shape · `TwoSidesModel` frozen-encoder gradient flags · encoder stays in `eval()` during head training |
| [`tests/test_twosides_metrics.py`](tests/test_twosides_metrics.py) | Quality-gate pass on perfect predictions · gate fail on random predictions · degenerate-column handling · per-label SE id propagation |

All tests run on an *untrained* model fixture so they don't need a checkpoint. Last full run: **45/45 passed**.

---

## Project structure

```
ddi-risk-explorer/
├── Demo.html                           static two-layer UI (calls local API + HF Space)
├── assets/
│   ├── style.css                       Demo styling (dark theme, two-layer tab UI)
│   └── app.js                          Demo client logic (calls /predict + /predict_side_effects)
├── README.md
├── LICENSE
├── src/ddi_risk_explorer/
│   ├── data/
│   │   ├── loaders.py                  DrugBank DDI via PyTDC (warm + cold splits)
│   │   ├── dataset.py                  DrugBank PyG Dataset + collate
│   │   ├── twosides_loader.py          TwoSides multi-label loader + threshold filter
│   │   ├── twosides_dataset.py         TwoSides PyG Dataset + collate
│   │   └── label_map.py                86 DrugBank interaction relation types
│   ├── features/graphs.py              SMILES → PyG molecular graph (77-d atom, 14-d bond)
│   ├── models/                         GINE encoder, co-attention head (L1), SE head (L2)
│   ├── training/                       train loops + metrics for both layers
│   ├── inference/
│   │   ├── predictor.py                Layer 1 inference wrapper
│   │   └── se_predictor.py             Layer 2 inference wrapper
│   ├── api/                            FastAPI app, routes, Pydantic schemas
│   └── demo/app.py                     Gradio interactive demo
├── scripts/
│   ├── prepare_data.py
│   ├── train_model.py                  Layer 1 trainer (--split warm|cold, --output-suffix)
│   ├── train_twosides.py               Layer 2 single-threshold trainer
│   ├── sweep_twosides_thresholds.py    Layer 2 sweep + auto-promotion
│   ├── evaluate_model.py
│   ├── evaluate_twosides.py
│   ├── make_readme_figures.py          Layer 1 plots
│   ├── make_twosides_figures.py        Layer 2 plots (NEW)
│   ├── make_explainer_figures.py       molecular graph + 6-drug network
│   ├── finalize_v1.py                  end-to-end orchestration (cold → sweep → commit)
│   ├── orphan_reset_v1.sh              one-time v1.0 history-clean reset
│   └── push_to_hf.py                   upload weights to Hugging Face
├── tests/                              pytest suite (data, features, inference, API, TwoSides)
├── deployment/                         Dockerfile + docker-compose
└── artifacts/
    ├── checkpoints/                    trained models (see artifacts/checkpoints/README.md)
    │   ├── model.pt                    Layer 1 deployed (warm)
    │   ├── model_warm.pt               warm-split copy
    │   ├── model_cold.pt               cold-drug split
    │   └── twosides_head_th{200,500,1000,2000}.pt   Layer 2 per-threshold heads
    ├── figures/                        README plots, mindmap, architecture SVG
    ├── metrics/
    │   ├── results.json                Layer 1 warm test metrics + per-class F1 + history
    │   ├── results_warm.json           preserved warm copy
    │   ├── results_cold.json           Layer 1 cold-drug metrics
    │   ├── twosides_sweep.json         Layer 2 sweep verdict + per-threshold AUROC/AP
    │   ├── twosides_th*.json           per-threshold per-label AUROC/AP/F1
    │   └── v1_summary.json             consolidated v1.0 metrics
    └── sample_predictions/             worked examples
```

---

## Limitations and honest caveats

- **Not clinically validated.** Research prototype only — no medical professional review, no regulatory approval.
- **DrugBank class imbalance.** The rarest of the 86 relation types are predicted less accurately (visible in the per-class F1 tail).
- **Cold-drug gap is large.** 32 pp drop from warm to cold-drug top-1. Performance on drugs entirely absent from training is the realistic expectation, not the warm-split number.
- **TwoSides Layer 2 below the 95% stretch target.** Macro-AUROC 0.786 (in line with published Decagon-tier work). The threshold-200 head is deployed in the live demo; lifting it to the stretch target is on the next-iteration roadmap (see "Layer 2 results").
- **SMILES-only input.** Drug name → SMILES lookup is not implemented; `Demo.html` includes a small built-in lookup for common drugs only.

---

## Data

- **Layer 1 dataset:** DrugBank DDI via [Therapeutics Data Commons (PyTDC)](https://tdcommons.ai/) — 191 808 drug pairs, 86 interaction relation classes.
- **Layer 2 dataset:** TwoSides via PyTDC — drug-pair → polypharmacy side-effect occurrences (Tatonetti et al., *Sci. Transl. Med.*, 2012). 1 317 unique side effects pre-filter, ~600–1 100 after frequency filtering.
- **TDC citation:** Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS 2021.
- **Licenses:** DrugBank is available for non-commercial research use. TwoSides is publicly redistributable under the terms specified by the original paper. Trained model weights in `artifacts/checkpoints/` are released under the repo's MIT license for research and educational use only.

---

## Stack

Python 3.11 · PyTorch 2.x · PyTorch Geometric (GINEConv) · RDKit · NetworkX · FastAPI · Gradio · Docker · scikit-learn · pandas · matplotlib

---

## License

MIT — see [`LICENSE`](LICENSE). DrugBank- and TwoSides-derived data is governed by its own license; trained checkpoints are released for research use only.

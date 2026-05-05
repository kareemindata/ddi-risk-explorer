# Drug Interaction Risk Explorer

> Graph neural network–based drug-drug interaction prediction · Two-layer system: DrugBank relation types + TwoSides side effects

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-green.svg)](https://fastapi.tiangolo.com)
[![IEEE Paper](https://img.shields.io/badge/IEEE-Xplore%2011428029-00629b.svg)](https://ieeexplore.ieee.org/abstract/document/11428029)
[![Live Demo](https://img.shields.io/badge/%F0%9F%94%AC%20Live%20Demo-kareemindata.github.io-7c5cff.svg)](https://kareemindata.github.io/#systems)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-kareem--khaled%2Fddi--risk--explorer--gnn-ff69b4.svg)](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**⚠️ Research use only. Not for clinical or medical decisions.**

---

## Paper

**Predicting Drug-Drug Interactions Using Graph Neural Networks: Towards Safer and Intelligent Prescriptions** — M. Elsersy, K. Waly, A. Sherif. Published in IEEE Xplore (document [11428029](https://ieeexplore.ieee.org/abstract/document/11428029)).

This repository is the reference implementation of the paper. Both datasets discussed in the paper — DrugBank DDI and TwoSides — are wired up here as two complementary, cumulative tasks rather than a single forced classifier.

---

## Two layers, two questions

| Layer | Dataset | Question it answers | Task | Headline metric |
|---|---|---|---|---|
| **1** | DrugBank DDI (PyTDC) | *"What kind of interaction?"* | 86-class multiclass | **96.47% top-1 / 99.74% top-3 / 92.88% macro-F1** |
| **2** | TwoSides (PyTDC) | *"Which side effects might co-occur?"* | Multi-label over filtered SE vocabulary | ≥95% AUROC on ≥70% of filtered labels (deployment quality gate) |

The two layers share the same molecular encoder. Layer 1 is trained first; Layer 2 freezes that encoder and trains only a multi-label head on top. That keeps the 96.47% DrugBank top-1 untouched and makes Layer 2 fast to retrain or expand.

---

## Try it without installing anything

| | |
|---|---|
| 🔬 **Live demo** | [kareemindata.github.io/#systems](https://kareemindata.github.io/#systems) — portfolio entry with the embedded Gradio app |
| 🧠 **Model weights** | [huggingface.co/kareem-khaled/ddi-risk-explorer-gnn](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn) |
| 🎨 **Custom UI** | open [`Demo.html`](Demo.html) in any browser — calls the live Space, no setup required |

---

## Why this matters

A clinical pharmacist reviewing a hospital admission, a community pharmacy filling a five-drug prescription, or a clinical-trial team screening combinations against a sponsor's pipeline all face the same two questions:

1. *Given two molecules, what kind of interaction should I worry about?* (Layer 1)
2. *Which adverse events have actually been observed when these are taken together?* (Layer 2)

The cost of missing a serious interaction is measured in re-admissions, adverse-event reports, and avoidable deaths. The cost of over-flagging everything is alert fatigue, which silently makes clinicians ignore the real warnings. Both layers are therefore positioned as **decision-support / hypothesis-generation tools**, not autonomous prescribers.

---

## How a graph neural network actually works (intuition)

A standard ML model sees a drug as a fixed-length vector of properties — molecular weight, logP, number of rings, etc. A GNN sees the *molecule itself*: every atom is a node, every bond is an edge, and the model learns by passing messages along bonds.

That is exactly what the GNN encoder in this project does, in three steps:

**1. The molecule becomes a graph.**

Each atom carries a 77-dimensional feature vector (atom type, degree, hydrogens, formal charge, hybridization, chirality, radical electrons, aromaticity, ring membership). Each bond carries a 14-dimensional feature vector (bond type, conjugation, ring, stereo). Below is Aspirin (`CC(=O)Oc1ccccc1C(=O)O`) as the model sees it before a single layer has run:

![Aspirin as a molecular graph](artifacts/figures/molecular_graph.png)

**2. Atoms exchange messages with their neighbors.**

A GINE layer updates every atom by mixing in information from the atoms it is bonded to (and what kind of bond connects them). After 4 layers, an atom's embedding is influenced by its 4-bond neighborhood — enough to capture functional groups (carboxylic acid, ester, aromatic ring, halogen substituent), the structural primitives a chemist actually reasons about.

**3. The molecule becomes a vector — but only at the very end.**

After message passing, the per-atom embeddings are pooled (mean + max + sum) into a single drug-level vector. The **same encoder weights are used for both Drug A and Drug B**: a drug's representation does not depend on which slot it fills.

Layer 1's pair head then runs **bilinear co-attention** between the two atom sets, so the model can express *"the carboxylic acid on Drug A interacts with this aromatic nitrogen on Drug B"* — substructure-to-substructure reasoning a fixed concatenation cannot.

Layer 2 reuses the pooled drug embeddings (no co-attention needed for multi-label SE prediction) and runs them through a sigmoid head over the filtered TwoSides vocabulary.

### Worked example — six common drugs, all 15 pairwise interactions

Below, the model was asked to predict the top-1 interaction type for every pair among **Aspirin, Ibuprofen, Warfarin, Metformin, Atorvastatin, and Lisinopril** — a realistic mini-formulary you might see in a patient with cardiovascular comorbidities. Edge color encodes confidence; the side panel lists every predicted interaction:

![6-drug interaction network](artifacts/figures/drug_interaction_network.png)

A few sanity checks worth noting:

- **Warfarin + Aspirin / Ibuprofen** light up with bleeding-related labels — clinically the most well-known and most dangerous interaction in this set.
- **Atorvastatin** pairs flag metabolism / serum-concentration changes — consistent with statins being CYP3A4 substrates.
- **Lisinopril + NSAID** combinations surface efficacy-reduction labels, matching the documented blunting of antihypertensive effect.

These are predictions from a research model, not pharmacology advice — but the *patterns* match published interaction profiles, which is what you want from a model meant for triage.

---

## Architecture

![Architecture diagram](artifacts/figures/architecture.svg)

| Component | Detail |
|---|---|
| **Shared GNN encoder** | **GINEConv** (edge-aware Graph Isomorphism Network) · 4 layers · shared between A and B |
| Atom features | 77-dim: atom type (one-hot), degree, H count, formal charge, hybridization, chirality, radical e⁻, aromaticity, ring membership |
| Bond features | 14-dim: bond type, conjugation, ring, stereo |
| Drug pooling | Mean + max + sum (multi-pool) over per-atom embeddings, hidden 256 → 128 |
| **Layer 1 head (DrugBank)** | **Bilinear co-attention** between Drug A atoms and Drug B atoms (SSI-DDI-style) → 86 logits |
| **Layer 2 head (TwoSides)** | Concat-difference-product over pooled embeddings → MLP → multi-label sigmoid over filtered SE vocabulary |
| Layer 1 dataset | DrugBank DDI via PyTDC · 191,808 pairs · 86 classes · warm split (134k / 19k / 38k) |
| Layer 2 dataset | TwoSides via PyTDC · multi-label · vocabulary filtered by occurrence threshold (sweep over 200 / 500 / 1000 / 2000) |
| Layer 1 loss | Cross-entropy with 0.05 label smoothing |
| Layer 2 loss | BCE-with-logits weighted by per-label `pos_weight` (capped at 50 to prevent rare-label dominance) |
| Optimizer | AdamW · lr 5e-4 (Layer 1) / 1e-3 (Layer 2) · weight decay 1e-4 · warmup + cosine |
| Layer 2 sequential training | DrugBank encoder weights loaded and frozen; only the SE head trains. Encoder stays in `eval()` mode so BatchNorm running stats are stable. |

---

## Layer 1 results — DrugBank (test set: 38,362 held-out pairs)

![Test metrics overview](artifacts/figures/metrics_overview.png)

| Metric | Value | vs. baseline |
|---|---|---|
| Top-1 accuracy | **96.47 %** | +64.7 pp over majority class |
| Top-3 accuracy | **99.74 %** | +68.0 pp over majority class |
| Macro-F1 | **92.88 %** | balanced across all 86 classes |
| Majority-class baseline | 31.72 % | — |

### Per-class F1 across all 86 interaction types

![Per-class F1](artifacts/figures/per_class_f1.png)

Macro-F1 of 0.93 means the model is not just memorizing the majority class — it is learning real per-class structure. The right tail of the distribution corresponds to the rarest interaction types (some with only a few dozen training examples); class imbalance is the dominant remaining error source.

### Accuracy at K

![Top-K accuracy](artifacts/figures/topk_accuracy.png)

The flat curve from K=1 to K=3 is the headline product result: **the correct interaction type is in the top 3 predictions 99.74% of the time**. For a triage / decision-support tool, that is the regime that controls user trust.

---

## Layer 2 results — TwoSides (deployment quality gate)

The TwoSides task is **multi-label** — a single drug pair can flag many side effects at once. Per-label "accuracy" is meaningless under that imbalance (predicting always-zero on a rare label already hits 99% accuracy). The deployment metric we care about is:

> **≥95% AUROC on ≥70% of filtered side-effect labels**

The sweep `python scripts/sweep_twosides_thresholds.py` trains four heads (frequency thresholds 200 / 500 / 1000 / 2000), measures the gate on each, and promotes the **densest threshold that passes** to `artifacts/checkpoints/twosides_head.pt`. Densest = most labels = most clinically useful. If none pass, no winner is promoted and the report flags the closest miss for human review.

The full per-threshold report lands in `artifacts/metrics/twosides_sweep.json` with macro-AUROC, macro-AP, macro-precision-at-best-F1, per-label AUROC, and the gate verdict for each threshold.

---

## Inference example — Aspirin + Ibuprofen

![Aspirin + Ibuprofen prediction](artifacts/figures/sample_prediction.png)

For Layer 1, the model places **86% of its probability mass on a single label**: *"The risk or severity of adverse effects can be increased when Aspirin is combined with Ibuprofen."* That matches the well-known clinical warning — Ibuprofen blunts Aspirin's cardioprotective antiplatelet effect and the combination raises GI bleeding risk. The runner-ups (metabolism slowdown, anticoagulant activity, antiplatelet activity) are all chemically and pharmacologically related.

More worked examples: [`artifacts/sample_predictions/sample_predictions.json`](artifacts/sample_predictions/sample_predictions.json).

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

### 3. Smoke test (no training required)

```bash
python scripts/smoke_test.py
```

Verifies SMILES parsing, model forward pass, label map, and API schemas.

### 4. Train Layer 1 (DrugBank)

```bash
# Full training (~17 min on RTX 4060 / a bit longer on RTX 3070)
python scripts/train_model.py

# Quick sanity run (2 epochs, 5k samples)
python scripts/train_model.py --quick
```

Outputs `artifacts/checkpoints/model.pt` and `artifacts/metrics/results.json`.

### 5. Train Layer 2 (TwoSides) — sweep thresholds

```bash
python scripts/sweep_twosides_thresholds.py
```

Trains a head per frequency threshold (200 / 500 / 1000 / 2000), evaluates each against the ≥95% AUROC / ≥70% labels gate, and promotes the densest passing threshold to `artifacts/checkpoints/twosides_head.pt`. The whole sweep takes ~45–60 min on RTX 3070.

To train a single threshold instead of the full sweep:

```bash
python scripts/train_twosides.py --threshold 1000
```

### 6. Evaluate

```bash
python scripts/evaluate_model.py --split test                                    # Layer 1
python scripts/evaluate_twosides.py --head artifacts/checkpoints/twosides_head.pt  # Layer 2
```

### 7. Serve the API + demo

```bash
make api    # FastAPI at http://localhost:8000  (docs at /docs)
make demo   # Gradio  at http://localhost:7860
```

### 8. Docker

```bash
cd deployment && docker-compose up --build
```

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service health + model load status |
| `/model_info` | GET | Architecture, dataset, evaluation metrics |
| `/predict` | POST | Layer 1 — DrugBank relation type (86-class) |
| `/predict_batch` | POST | Layer 1 — batched DrugBank predictions (up to 100 pairs) |
| `/predict_side_effects` | POST | Layer 2 — TwoSides multi-label side effects |

### Example: `POST /predict` (Layer 1)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "smiles_a": "CC(=O)Oc1ccccc1C(=O)O",
    "smiles_b": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "drug_name_a": "Aspirin",
    "drug_name_b": "Ibuprofen",
    "top_k": 3
  }'
```

### Example: `POST /predict_side_effects` (Layer 2)

```bash
curl -X POST http://localhost:8000/predict_side_effects \
  -H "Content-Type: application/json" \
  -d '{
    "smiles_a": "CC(=O)Oc1ccccc1C(=O)O",
    "smiles_b": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "drug_name_a": "Aspirin",
    "drug_name_b": "Ibuprofen",
    "top_k": 10,
    "decision_threshold": 0.5
  }'
```

Both endpoints accept the same `(smiles_a, smiles_b)` input. They are decoupled — you can query either or both for the same drug pair depending on the clinical question.

---

## Tests

The repo ships with a `pytest` suite that exercises every layer of the pipeline. All tests use an *untrained* model fixture so they run on any machine without a checkpoint.

```bash
make test
# or
pytest -q
```

| File | What it covers |
|---|---|
| [`tests/test_data.py`](tests/test_data.py) | Label map completeness · text substitution · `DDIPairDataset` indexing · invalid-SMILES filtering |
| [`tests/test_features.py`](tests/test_features.py) | `smiles_to_graph` returns valid PyG `Data` · 77-dim atom feature vector · 14-dim bond feature vector · undirected edge index · single-atom and invalid-SMILES handling |
| [`tests/test_inference.py`](tests/test_inference.py) | Model forward shape (single + batched) · encoder embedding shape · `DDIPredictor.predict` schema · invalid SMILES → error · softmax sums to 1 |
| [`tests/test_api.py`](tests/test_api.py) | `/health`, `/model_info`, `/predict`, `/predict_batch` via FastAPI `TestClient` · 422 on invalid input · top-K bounds checking |
| [`tests/test_twosides_loader.py`](tests/test_twosides_loader.py) | Aggregation of per-(pair, SE) rows into per-pair sets · frequency-threshold filtering · pair-level deterministic split · empty-label-set drop |
| [`tests/test_twosides_head.py`](tests/test_twosides_head.py) | `SideEffectHead` output shape · `TwoSidesModel` frozen-encoder gradient flags · encoder stays in `eval()` during head training |
| [`tests/test_twosides_metrics.py`](tests/test_twosides_metrics.py) | Quality-gate pass on perfect predictions · gate fail on random predictions · degenerate-column handling · per-label SE id propagation |

---

## Project structure

```
ddi-risk-explorer/
├── Demo.html                       ← static UI calling the live HF Space
├── README.md
├── LICENSE
├── src/ddi_risk_explorer/
│   ├── data/                       ← DrugBank + TwoSides loaders, datasets, label map
│   │   ├── loaders.py              ← DrugBank DDI via PyTDC
│   │   ├── dataset.py              ← DrugBank PyG Dataset + collate
│   │   ├── twosides_loader.py      ← TwoSides multi-label loader + threshold filter
│   │   ├── twosides_dataset.py     ← TwoSides PyG Dataset + collate
│   │   └── label_map.py            ← 86 DrugBank interaction relation types
│   ├── features/graphs.py          ← SMILES → PyG molecular graph (77-d atom, 14-d bond)
│   ├── models/                     ← GINE encoder, co-attention head (Layer 1), SE head (Layer 2)
│   ├── training/                   ← train loops + metrics for both layers
│   ├── inference/
│   │   ├── predictor.py            ← Layer 1 (DrugBank) inference wrapper
│   │   └── se_predictor.py         ← Layer 2 (TwoSides) inference wrapper
│   ├── api/                        ← FastAPI app, routes, Pydantic schemas
│   └── demo/app.py                 ← Gradio interactive demo
├── scripts/                        ← prepare_data, train_model, train_twosides,
│                                       sweep_twosides_thresholds, evaluate_*, smoke_test
├── tests/                          ← pytest suite (data, features, inference, API, TwoSides)
├── deployment/                     ← Dockerfile + docker-compose
└── artifacts/
    ├── checkpoints/                ← Trained models — see artifacts/checkpoints/README.md
    │   ├── model.pt                ← Layer 1 (DrugBank)
    │   ├── twosides_head_th{T}.pt  ← Layer 2 per-threshold heads
    │   └── twosides_head.pt        ← Sweep-promoted winner (the API loads this)
    ├── figures/                    ← README plots, GNN explainer, architecture SVG
    ├── metrics/
    │   ├── results.json            ← Layer 1 test metrics + per-class F1 + training history
    │   └── twosides_sweep.json     ← Layer 2 sweep report (per-threshold + chosen winner)
    └── sample_predictions/         ← worked examples used in this README
```

---

## Limitations and honest caveats

- **Not clinically validated.** Research prototype only — no medical professional review, no regulatory approval.
- **DrugBank class imbalance.** The rarest of the 86 relation types are predicted less accurately (visible in the per-class F1 tail).
- **TwoSides label filtering.** The deployed head only predicts side effects that occurred in ≥N drug pairs in TwoSides (N = the threshold the sweep chose). Side effects rarer than that are out of scope by construction.
- **Warm split, not cold-drug.** The reported numbers measure *interaction-type* generalization, not novel-drug generalization. Performance on drugs entirely absent from training is not characterized.
- **SMILES-only input.** Drug name → SMILES lookup is not implemented; the live demo includes a small built-in lookup for common drugs only.

---

## Data

- **Layer 1:** DrugBank DDI via [Therapeutics Data Commons (PyTDC)](https://tdcommons.ai/) — 191,808 drug pairs, 86 interaction relation classes.
- **Layer 2:** TwoSides via PyTDC — drug-pair → polypharmacy side-effect occurrences (Tatonetti et al., *Sci. Transl. Med.*, 2012).
- **Citation:** Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS 2021.
- **Licenses:** DrugBank is available for non-commercial research use. TwoSides is publicly redistributable under the terms specified by the original paper. Trained model weights in `artifacts/checkpoints/` are released under the repo's MIT license for research and educational use only.

---

## Stack

Python 3.11 · PyTorch 2.x · PyTorch Geometric (GINEConv) · RDKit · NetworkX · FastAPI · Gradio · Docker · scikit-learn · pandas · matplotlib

---

## Reproducing the figures

```bash
# Test metrics, per-class F1, top-K, sample prediction
python scripts/make_readme_figures.py

# GNN explainer — molecular graph + 6-drug interaction network
python scripts/make_explainer_figures.py
```

Both scripts read from `artifacts/metrics/results.json`, `artifacts/sample_predictions/sample_predictions.json`, and (for the 6-drug network) the trained checkpoint at `artifacts/checkpoints/model.pt`.

---

## License

MIT — see [`LICENSE`](LICENSE). DrugBank- and TwoSides-derived data is governed by its own license; trained checkpoints are released for research use only.

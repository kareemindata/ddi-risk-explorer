# Drug Interaction Risk Explorer

> Graph neural network–based drug-drug interaction prediction · Research-to-production ML system

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-green.svg)](https://fastapi.tiangolo.com)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face-yellow.svg)](https://huggingface.co/spaces/kareem-khaled/ddi-risk-explorer)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-kareem--khaled%2Fddi--risk--explorer--gnn-ff69b4.svg)](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn)

**⚠️ Research use only. Not for clinical or medical decisions.**

---

## What this is, in one paragraph

Polypharmacy — patients taking several drugs at once — is one of the most common causes of preventable harm in healthcare. Drug Interaction Risk Explorer takes any two drugs as molecular structures (SMILES strings) and predicts the *type* of interaction between them: bleeding risk, metabolism slowdown, increased toxicity, reduced efficacy, and 82 others. It is built on a **shared edge-aware Graph Isomorphism Network (GINE) encoder with a bilinear co-attention pair head**, trained on 191,808 DrugBank pairs across 86 interaction classes. It exposes a FastAPI service, a Gradio demo, and a Docker image — the whole research-to-production loop.

---

## Try it without installing anything

| | |
|---|---|
| 🔬 **Live Gradio demo** | [huggingface.co/spaces/kareem-khaled/ddi-risk-explorer](https://huggingface.co/spaces/kareem-khaled/ddi-risk-explorer) |
| 🧠 **Model weights** | [huggingface.co/kareem-khaled/ddi-risk-explorer-gnn](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn) |
| 🎨 **Custom UI** | open [`Demo.html`](Demo.html) in any browser — calls the live Space, no setup required |

---

## Why this matters (business POV)

A clinical pharmacist reviewing a hospital admission list, a community pharmacy filling a five-drug prescription, or a clinical-trial team screening combinations against a sponsor's pipeline all face the same question: *given two molecules, what kind of interaction should I worry about?* The cost of missing a serious interaction is measured in re-admissions, adverse-event reports, and avoidable deaths; the cost of over-flagging everything is alert fatigue, which silently makes clinicians ignore the real warnings.

That framing leads to two product metrics that matter more than raw accuracy:

- **Top-3 hit rate (99.74 %)** — when the user looks at a short list of likely interaction types, how often is the correct one on it? This is the metric that controls trust. A short, correct list is the difference between "this tool helps me triage" and "I need to ignore it".
- **Top-1 accuracy (96.47 %)** — how often is the very first guess right? This is the metric that controls cost. The higher it is, the less time a downstream reviewer spends second-guessing.

The system is positioned as a **decision-support / hypothesis-generation tool**, not as an autonomous prescriber. It is fast (a few hundred milliseconds per pair on CPU, single-digit milliseconds on GPU), so it slots naturally into a pre-prescription check, a formulary screening pipeline, or an exploratory data-mining workflow over an internal compound library.

---

## How a graph neural network actually works (intuition)

A standard ML model sees a drug as a fixed-length vector of properties — molecular weight, logP, number of rings, etc. A GNN sees the *molecule itself*: every atom is a node, every bond is an edge, and the model learns by passing messages along bonds.

That is exactly what the GNN encoder in this project does, in three steps:

**1. The molecule becomes a graph.**

Each atom carries a 77-dimensional feature vector (atom type one-hot, degree, hydrogens, formal charge, hybridization, chirality, radical electrons, aromaticity, ring membership). Each bond carries a 14-dimensional feature vector (bond type, conjugation, ring, stereo). Below is Aspirin (CC(=O)Oc1ccccc1C(=O)O) as the model sees it before a single layer has run:

![Aspirin as a molecular graph](artifacts/figures/molecular_graph.png)

**2. Atoms exchange messages with their neighbors.**

A GINE layer updates every atom by mixing in information from the atoms it is bonded to (and what kind of bond connects them). After 4 layers, an atom's embedding is influenced by its 4-bond neighborhood — which is enough to capture functional groups (carboxylic acid, ester, aromatic ring, halogen substituent), the structural primitives a chemist actually reasons about.

**3. The molecule becomes a vector — but only at the very end.**

After message passing, the per-atom embeddings are pooled (mean + max + sum) into a single drug-level vector. Crucially, the **same encoder weights are used for both Drug A and Drug B**: a drug's representation does not depend on which slot it fills.

The pair head then runs **bilinear co-attention** between the two atom sets, so the model can learn things like *"the carboxylic acid on Drug A interacts with this aromatic nitrogen on Drug B"* — the kind of substructure-to-substructure reasoning a fixed concatenation of molecule-level embeddings cannot express. That is the architectural reason v2 (96.47 % top-1) crushes v1 (39.27 % top-1, GAT + concat).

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
| GNN encoder | **GINEConv** (edge-aware Graph Isomorphism Network) · 4 layers · shared between A and B |
| Atom features | 77-dim: atom type (one-hot), degree, H count, formal charge, hybridization, chirality, radical e⁻, aromaticity, ring membership |
| Bond features | 14-dim: bond type, conjugation, ring, stereo |
| Drug pooling | Mean + max + sum (multi-pool) over per-atom embeddings, hidden 256 → 128 |
| Pair head | **Bilinear co-attention** between Drug A atoms and Drug B atoms (SSI-DDI-style) |
| Dataset | DrugBank DDI via PyTDC · 191,808 pairs · 86 classes · warm split (134k / 19k / 38k) |
| Loss | Cross-entropy with 0.05 label smoothing |
| Optimizer | AdamW · lr 5e-4 · weight decay 1e-4 · warmup 5 ep + cosine to 200 ep · grad clip 1.0 |
| Checkpoint | 9.5 MB · GPU inference ≈ single-digit ms / pair |

---

## Results (test set: 38,362 held-out pairs)

![Test metrics overview](artifacts/figures/metrics_overview.png)

| Metric | Value | vs. baseline |
|---|---|---|
| Top-1 accuracy | **96.47 %** | +64.7 pp over majority class |
| Top-3 accuracy | **99.74 %** | +68.0 pp over majority class |
| Macro-F1 | **92.88 %** | balanced across all 86 classes |
| Majority-class baseline | 31.72 % | — |

> The original GNN paper this work is based on does not report quantitative results. All metrics above are independently computed on the standard PyTDC DrugBank DDI **warm** split.

### Per-class F1 across all 86 interaction types

![Per-class F1](artifacts/figures/per_class_f1.png)

Macro-F1 of 0.93 means the model is not just memorizing the majority class — it is learning real per-class structure. The right tail of the distribution corresponds to the rarest interaction types (some with only a few dozen training examples); class imbalance is the dominant remaining error source.

### Accuracy at K

![Top-K accuracy](artifacts/figures/topk_accuracy.png)

The flat curve from K=1 to K=3 is the headline product result: **the correct interaction type is in the top 3 predictions 99.74 % of the time**. For a triage / decision-support tool, that is the regime that controls user trust.

---

## Inference example — Aspirin + Ibuprofen

![Aspirin + Ibuprofen prediction](artifacts/figures/sample_prediction.png)

The model places **86 % of its probability mass on a single label**: *"The risk or severity of adverse effects can be increased when Aspirin is combined with Ibuprofen."* That matches the well-known clinical warning — Ibuprofen blunts Aspirin's cardioprotective antiplatelet effect and the combination raises GI bleeding risk. The runner-ups (metabolism slowdown, anticoagulant activity, antiplatelet activity) are all chemically and pharmacologically related — a sanity check that the model is reasoning over interaction *families*, not flailing across unrelated labels.

More worked examples: [`artifacts/sample_predictions/sample_predictions.json`](artifacts/sample_predictions/sample_predictions.json).

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

If `rdkit-pypi` fails to build:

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

### 4. Train

```bash
# Full training (200 epochs · RTX 4060: ~17 min · CPU not recommended)
python scripts/train_model.py

# Quick sanity run (2 epochs, 5k samples)
python scripts/train_model.py --quick
```

### 5. Evaluate

```bash
python scripts/evaluate_model.py --split test
```

### 6. Serve the API + demo

```bash
make api    # FastAPI at http://localhost:8000  (docs at /docs)
make demo   # Gradio  at http://localhost:7860
```

### 7. Docker

```bash
cd deployment && docker-compose up --build
```

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service health + model load status |
| `/model_info` | GET | Architecture, dataset, evaluation metrics |
| `/predict` | POST | Single drug-pair prediction |
| `/predict_batch` | POST | Batch predictions (up to 100 pairs) |

### Example: `POST /predict`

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

```json
{
  "drug_a": "Aspirin",
  "drug_b": "Ibuprofen",
  "top_predictions": [
    {
      "rank": 1,
      "label_id": 49,
      "probability": 0.8611,
      "interaction_text": "The risk or severity of adverse effects can be increased when Aspirin is combined with Ibuprofen."
    }
  ],
  "disclaimer": "This prediction is for research and educational purposes only. ..."
}
```

### Calling the live Hugging Face Space from Python

```python
from gradio_client import Client

client = Client("kareem-khaled/ddi-risk-explorer")
result = client.predict(
    smiles_a="CC(=O)Oc1ccccc1C(=O)O",
    smiles_b="CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    name_a="Aspirin",
    name_b="Ibuprofen",
    top_k=5,
    api_name="/predict",
)
```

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
| [`tests/test_data.py`](tests/test_data.py) | Label map completeness · text substitution · `DDIPairDataset` indexing · invalid-SMILES filtering in `collate_ddi` |
| [`tests/test_features.py`](tests/test_features.py) | `smiles_to_graph` returns valid PyG `Data` · 77-dim atom feature vector · 14-dim bond feature vector · undirected edge index · single-atom and invalid-SMILES handling |
| [`tests/test_inference.py`](tests/test_inference.py) | Model forward shape (single + batched) · encoder embedding shape · `DDIPredictor.predict` schema · invalid SMILES → error · softmax sums to 1 |
| [`tests/test_api.py`](tests/test_api.py) | `/health`, `/model_info`, `/predict`, `/predict_batch` via FastAPI `TestClient` · 422 on invalid input · top-K bounds checking |

Representative assertions:

```python
# tests/test_features.py
def test_node_feature_dimension():
    from src.ddi_risk_explorer.features.graphs import NODE_FEATURE_DIM, EDGE_FEATURE_DIM
    assert NODE_FEATURE_DIM == 77
    assert EDGE_FEATURE_DIM == 14

# tests/test_inference.py
def test_probabilities_sum_to_one(untrained_model, pair_batch):
    result = predictor.predict("CC(=O)Oc1ccccc1C(=O)O", "CCO", top_k=86)
    total_prob = sum(p["probability"] for p in result["top_predictions"])
    assert abs(total_prob - 1.0) < 0.01

# tests/test_api.py
def test_predict_invalid_smiles(client):
    resp = client.post("/predict", json={"smiles_a": "NOT_A_SMILES", "smiles_b": "CCO"})
    assert resp.status_code == 422
```

---

## Project structure

```
ddi-risk-explorer/
├── Demo.html                       ← static UI calling the live HF Space
├── src/ddi_risk_explorer/
│   ├── data/                       ← DrugBank loader, label map, Dataset
│   ├── features/graphs.py          ← SMILES → PyG molecular graph (77-d atom, 14-d bond)
│   ├── models/                     ← GINE encoder, co-attention pair head, full model
│   ├── training/                   ← train loop, metrics, scheduler
│   ├── inference/predictor.py      ← inference wrapper
│   ├── api/                        ← FastAPI app, routes, Pydantic schemas
│   └── demo/app.py                 ← Gradio interactive demo
├── scripts/                        ← prepare_data, train, evaluate, smoke_test, figures
├── tests/                          ← pytest suite (data, features, inference, API)
├── deployment/                     ← Dockerfile + docker-compose
├── docs/                           ← AUDIT, GAP_ANALYSIS, MVP_PLAN, MODEL_CARD, DECISIONS
├── notebooks/                      ← exploratory data analysis
└── artifacts/
    ├── figures/                    ← README plots, GNN explainer, architecture SVG
    ├── metrics/results.json        ← test metrics + per-class F1 + training history
    └── sample_predictions/         ← worked examples used in this README
```

---

## Limitations and honest caveats

- **Not clinically validated.** Research prototype only — no medical professional review, no regulatory approval.
- **Class imbalance.** DrugBank DDI is heavily skewed; the rarest interaction types are predicted less accurately (visible in the per-class F1 tail).
- **SMILES-only input.** Drug name → SMILES lookup is not implemented in v1; the live demo includes a small built-in lookup for common drugs only.
- **No generalization guarantee.** Performance on novel drugs *outside* the DrugBank training distribution is unknown — the warm split shares drugs across train/val/test, so this number primarily measures *interaction-type* generalization, not novel-drug generalization.
- **Black-box GNN.** Co-attention weights are computed but not yet surfaced in the UI for interpretability.

---

## Data

- **Dataset:** DrugBank DDI via [Therapeutics Data Commons (PyTDC)](https://tdcommons.ai/)
- **Citation:** Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS 2021.
- **License:** DrugBank is available for non-commercial research use.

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

MIT — see [`LICENSE`](LICENSE) if present, otherwise default MIT terms apply to the code. DrugBank-derived data is governed by its own license.

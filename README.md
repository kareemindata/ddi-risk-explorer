# Drug Interaction Risk Explorer

> Graph neural network–based drug-drug interaction prediction · Research-to-production ML system

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-green.svg)](https://fastapi.tiangolo.com)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face-yellow.svg)](https://huggingface.co/spaces/kareem-khaled/ddi-risk-explorer)
[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-kareem--khaled%2Fddi--risk--explorer--gnn-ff69b4.svg)](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn)

**⚠️ Research use only. Not for clinical or medical decisions.**

---

## Try it without installing anything

| | |
|---|---|
| 🔬 **Live Gradio demo** | [huggingface.co/spaces/kareem-khaled/ddi-risk-explorer](https://huggingface.co/spaces/kareem-khaled/ddi-risk-explorer) |
| 🧠 **Model weights** | [huggingface.co/kareem-khaled/ddi-risk-explorer-gnn](https://huggingface.co/kareem-khaled/ddi-risk-explorer-gnn) |
| 🎨 **Custom UI** | open [`Demo.html`](Demo.html) in any browser — calls the live Space, no setup required |

---

## Overview

Drug Interaction Risk Explorer predicts the *type* of interaction between two drugs from their molecular structure (SMILES). It is built on a **Graph Attention Network (GAT)** that encodes each drug as a molecular graph, then classifies the drug pair into one of **86 interaction types** from the DrugBank DDI dataset.

This project demonstrates a complete research-to-production ML pipeline (data → model → API → demo → deployment) applied to a real healthcare AI problem.

---

## Architecture

![Architecture diagram](artifacts/figures/architecture.svg)

| Component | Detail |
|---|---|
| GNN encoder | Graph Attention Network · 3 layers · 4 attention heads |
| Atom features | 62-dim: atom type, degree, H count, formal charge, aromaticity |
| Drug embedding | 128-dim via global mean pooling (shared encoder weights) |
| Pair classifier | MLP with LayerNorm: 256 → 128 → 86 |
| Dataset | DrugBank DDI via PyTDC · 191,808 pairs · 86 classes |
| Loss | Class-weighted cross-entropy (inverse frequency) |
| Checkpoint | 2.7 MB · CPU inference latency ≈ 200 ms / pair |

---

## Results

### Test set performance (38,362 held-out pairs)

![Test metrics overview](artifacts/figures/metrics_overview.png)

| Metric | Value | vs. baseline |
|---|---|---|
| Top-1 accuracy | **39.27 %** | +7.5 pp over majority class |
| Top-3 accuracy | **76.24 %** | +44.5 pp over majority class |
| Macro-F1 | **42.03 %** | balanced across 86 classes |
| Majority-class baseline | 31.72 % | — |

> The original GNN paper this work is based on does not report quantitative results. All metrics above are independently computed on the standard PyTDC DrugBank DDI split.

### Per-class F1 across all 86 interaction types

![Per-class F1](artifacts/figures/per_class_f1.png)

The model handles common interactions (anticoagulant, nephrotoxic, metabolism modulation) well, while rare classes — many with fewer than ~50 training examples — fall toward the right tail. Class imbalance is the dominant remaining error source.

### Accuracy at K

![Top-K accuracy](artifacts/figures/topk_accuracy.png)

The large jump from top-1 to top-3 is the key story: while the single most likely class is correct ~39 % of the time, **the true interaction type is in the top 3 predictions ~76 % of the time** — which is the regime that matters for a clinician-assist or hypothesis-generation tool.

---

## Inference example

Calling the model with **Aspirin + Ibuprofen** returns the following top-5 interaction types and probabilities:

![Aspirin + Ibuprofen prediction](artifacts/figures/sample_prediction.png)

The top prediction (anticoagulant activity increase) and runner-up (nephrotoxicity) are both well-documented for this NSAID + antiplatelet combination — a sanity check that the model is learning chemically meaningful interactions, not just majority-class shortcuts.

More worked examples live in [`artifacts/sample_predictions/sample_predictions.json`](artifacts/sample_predictions/sample_predictions.json).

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
# Full training (50 epochs · CPU: 2–4 h · GPU: ~30 min)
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
      "label_id": 6,
      "probability": 0.3242,
      "interaction_text": "Aspirin may increase the anticoagulant activities of Ibuprofen."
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
| [`tests/test_features.py`](tests/test_features.py) | `smiles_to_graph` returns valid PyG `Data` · 62-dim feature vector · undirected edge index · single-atom and invalid-SMILES handling |
| [`tests/test_inference.py`](tests/test_inference.py) | Model forward shape (single + batched) · encoder embedding shape · `DDIPredictor.predict` schema · invalid SMILES → error · softmax sums to 1 |
| [`tests/test_api.py`](tests/test_api.py) | `/health`, `/model_info`, `/predict`, `/predict_batch` via FastAPI `TestClient` · 422 on invalid input · top-K bounds checking |

Representative assertions:

```python
# tests/test_features.py
def test_node_feature_dimension():
    from src.ddi_risk_explorer.features.graphs import NODE_FEATURE_DIM
    assert NODE_FEATURE_DIM == 62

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
│   ├── features/graphs.py          ← SMILES → PyG molecular graph
│   ├── models/                     ← GAT encoder, MLP classifier, full model
│   ├── training/                   ← train loop, metrics
│   ├── inference/predictor.py      ← inference wrapper
│   ├── api/                        ← FastAPI app, routes, Pydantic schemas
│   └── demo/app.py                 ← Gradio interactive demo
├── scripts/                        ← prepare_data, train, evaluate, smoke_test
├── tests/                          ← pytest suite (data, features, inference, API)
├── deployment/                     ← Dockerfile + docker-compose
├── docs/                           ← AUDIT, GAP_ANALYSIS, MVP_PLAN, MODEL_CARD, DECISIONS
├── notebooks/                      ← exploratory data analysis
└── artifacts/
    ├── figures/                    ← README plots + architecture SVG
    ├── metrics/results.json        ← test metrics + per-class F1
    └── sample_predictions/         ← worked examples used in this README
```

---

## Limitations and honest caveats

- **Not clinically validated.** Research prototype only — no medical professional review.
- **Class imbalance.** DrugBank DDI is heavily skewed; rare interaction types are predicted less accurately (visible in the per-class F1 plot).
- **SMILES-only input.** Drug name → SMILES lookup is not implemented in v1.
- **No generalization guarantee.** Performance on novel drugs outside the DrugBank training distribution is unknown.
- **Black-box GNN.** GAT attention weights are not yet exposed for interpretability.

---

## Data

- **Dataset:** DrugBank DDI via [Therapeutics Data Commons (PyTDC)](https://tdcommons.ai/)
- **Citation:** Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS 2021.
- **License:** DrugBank is available for non-commercial research use.

---

## Stack

Python 3.11 · PyTorch 2.x · PyTorch Geometric · RDKit · FastAPI · Gradio · Docker · scikit-learn · pandas · matplotlib

---

## Reproducing the README figures

```bash
python scripts/make_readme_figures.py
```

Reads `artifacts/metrics/results.json` and `artifacts/sample_predictions/sample_predictions.json`, writes four PNGs into `artifacts/figures/`.

---

## License

MIT — see [`LICENSE`](LICENSE) if present, otherwise default MIT terms apply to the code. DrugBank-derived data is governed by its own license.

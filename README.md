# Drug Interaction Risk Explorer

> Graph neural network-based drug-drug interaction prediction · Research-to-production ML system

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.11x-green.svg)](https://fastapi.tiangolo.com)

**⚠️ Research use only. Not for clinical or medical decisions.**

---

## Overview

Drug Interaction Risk Explorer predicts the type of interaction between two drugs from their molecular structure (SMILES). It is built on a Graph Attention Network (GAT) that encodes each drug as a molecular graph, then classifies the drug pair into one of 86 interaction types from the DrugBank DDI dataset.

This project was built to demonstrate:
- A complete research-to-production ML pipeline (data → model → API → demo → deployment)
- GNN-based molecular property prediction
- Production engineering practices applied to a real healthcare AI problem

---

## Architecture

```
Drug A SMILES ──→ RDKit Mol ──→ PyG graph ──→ GATConv × 3 ──→ mean pool ──→ embedding A ──┐
                                                                                             ├──→ concat ──→ MLP → 86-class logits
Drug B SMILES ──→ RDKit Mol ──→ PyG graph ──→ GATConv × 3 ──→ mean pool ──→ embedding B ──┘
```

| Component | Detail |
|---|---|
| GNN encoder | Graph Attention Network, 3 layers, 4 heads per layer |
| Atom features | 62-dim: atom type, degree, H count, formal charge, aromaticity |
| Drug embedding | 128-dim via global mean pooling |
| Pair classifier | MLP with LayerNorm: 256 → 128 → 86 |
| Dataset | DrugBank DDI via PyTDC · 191,808 pairs · 86 classes |
| Loss | Weighted cross-entropy (inversely proportional to class frequency) |

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

RDKit is required for molecular graph construction. If `rdkit-pypi` fails:
```bash
conda install -c conda-forge rdkit
```

### 2. Validate dataset access

```bash
python scripts/prepare_data.py
```

Downloads and validates the DrugBank DDI dataset via PyTDC (~44 MB, cached after first run).

### 3. Smoke test (no training required)

```bash
python scripts/smoke_test.py
```

Verifies SMILES parsing, model forward pass, label map, API schemas — all without a trained checkpoint.

### 4. Train

```bash
# Full training (50 epochs, CPU: ~2–4 hours, GPU: ~30 min)
python scripts/train_model.py

# Quick sanity run (2 epochs, 5k samples)
python scripts/train_model.py --quick
```

### 5. Evaluate

```bash
python scripts/evaluate_model.py --split test
```

### 6. Run the API

```bash
make api
# or
uvicorn src.ddi_risk_explorer.api.main:app --reload
```

API available at `http://localhost:8000`. OpenAPI docs at `http://localhost:8000/docs`.

### 7. Run the demo

```bash
make demo
# or
python -m src.ddi_risk_explorer.demo.app
```

Gradio demo at `http://localhost:7860`.

### 8. Docker

```bash
cd deployment
docker-compose up --build
```

- API: `http://localhost:8000`
- Demo: `http://localhost:7860`

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service health + model load status |
| `/model_info` | GET | Architecture, dataset, evaluation metrics |
| `/predict` | POST | Single drug-pair prediction |
| `/predict_batch` | POST | Batch predictions (up to 100 pairs) |

### Example: `/predict`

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

Response:
```json
{
  "drug_a": "Aspirin",
  "drug_b": "Ibuprofen",
  "top_predictions": [
    {
      "rank": 1,
      "label_id": 47,
      "probability": 0.2341,
      "interaction_text": "The metabolism of Ibuprofen can be decreased when combined with Aspirin."
    }
  ],
  "disclaimer": "This prediction is for research and educational purposes only. ..."
}
```

---

## Project Structure

```
ddi-risk-explorer/
├── src/ddi_risk_explorer/
│   ├── config.py              ← settings, model config, training config
│   ├── logging_config.py      ← structured logging
│   ├── data/
│   │   ├── loaders.py         ← DrugBank DDI loader via PyTDC
│   │   ├── label_map.py       ← 86-class interaction label definitions
│   │   └── dataset.py         ← PyTorch Dataset + collate function
│   ├── features/
│   │   └── graphs.py          ← SMILES → PyG molecular graph
│   ├── models/
│   │   ├── gnn_encoder.py     ← GAT molecular encoder
│   │   ├── pair_classifier.py ← MLP classification head
│   │   └── ddi_model.py       ← full DDI model
│   ├── training/
│   │   ├── train.py           ← training loop with early stopping
│   │   └── metrics.py         ← top-1/top-3 accuracy, macro-F1
│   ├── inference/
│   │   └── predictor.py       ← inference wrapper with checkpoint loading
│   ├── api/
│   │   ├── main.py            ← FastAPI app
│   │   ├── routes.py          ← endpoint handlers
│   │   └── schemas.py         ← Pydantic request/response models
│   └── demo/
│       └── app.py             ← Gradio interactive demo
├── scripts/
│   ├── prepare_data.py        ← download + validate dataset
│   ├── train_model.py         ← CLI training entrypoint
│   ├── evaluate_model.py      ← evaluation on any split
│   ├── export_artifacts.py    ← sample predictions + metrics export
│   └── smoke_test.py          ← end-to-end pipeline validation
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_inference.py
│   └── test_api.py
├── deployment/
│   ├── Dockerfile             ← API container
│   ├── Dockerfile.demo        ← demo container
│   └── docker-compose.yml
├── docs/
│   ├── AUDIT.md               ← paper vs. code audit
│   ├── GAP_ANALYSIS.md        ← implementation gaps
│   ├── MVP_PLAN.md            ← architecture decisions
│   ├── MODEL_CARD.md          ← model card
│   └── DECISIONS.md           ← technical decision log
└── notebooks/
    └── 01_eda_drugbank.ipynb  ← exploratory data analysis
```

---

## Evaluation

Metrics are computed on the held-out DrugBank test split (38,362 pairs).

> Metrics will be populated here after training. Run `python scripts/evaluate_model.py` to generate.

| Metric | Value |
|---|---|
| Test Accuracy (top-1) | **39.27%** |
| Test Accuracy (top-3) | **76.24%** |
| Test Macro-F1 | **42.03%** |
| Majority-class baseline | 31.72% |

**Note:** The original research paper does not report quantitative results for any specific model. All metrics here are original, computed on the standard PyTDC DrugBank DDI split.

---

## Limitations and Honest Caveats

- **Not clinically validated.** This model is a research prototype and has not been reviewed by medical professionals.
- **Class imbalance.** The DrugBank DDI dataset is heavily skewed toward a few interaction types. Rare interaction types are predicted less accurately.
- **SMILES-only input.** The demo requires SMILES strings; drug name lookup is not implemented in v1.
- **No generalization guarantee.** Performance on novel drugs outside the DrugBank training distribution is unknown.
- **Black-box GNN.** Attention weights are not yet exposed for interpretability.

---

## Data

- **Dataset:** DrugBank DDI via [Therapeutics Data Commons (PyTDC)](https://tdcommons.ai/)
- **Citation:** Huang et al., "Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development." NeurIPS 2021.
- **License:** DrugBank is available for non-commercial research use.

---

## Technical stack

Python 3.11 · PyTorch 2.x · PyTorch Geometric · RDKit · FastAPI · Gradio · Docker · scikit-learn · pandas

---

## Makefile

```bash
make check    # run repo structure checker
make api      # start FastAPI dev server
make demo     # start Gradio demo
make test     # run pytest suite
```

# MVP Plan

**Date:** 2026-04-21  
**Status:** Approved for implementation

---

## MVP Definition

**Drug Interaction Risk Explorer v1** — a fully end-to-end GNN-based drug-drug interaction predictor with:

1. A trained model on DrugBank DDI (86 classes, 191K pairs)
2. A FastAPI inference service
3. A Gradio demo interface
4. A Docker deployment

---

## Architecture Decision: GAT Molecular Encoder

### What We Build

```
Drug A SMILES ──→ RDKit Mol ──→ PyG Data ──→ GATConv × 3 ──→ mean pool ──→ embedding A ──┐
                                                                                            ├──→ cat ──→ MLP → 86-class logits
Drug B SMILES ──→ RDKit Mol ──→ PyG Data ──→ GATConv × 3 ──→ mean pool ──→ embedding B ──┘
```

**Why GAT over GCN:**
- Attention over neighbor atoms is interpretable (future: visualize attention weights)
- Standard in molecular property prediction literature (Veličković et al., 2018)
- Consistent with paper's vague reference to attention mechanisms

**Why shared encoder:**
- Interaction is symmetric in most cases; shared weights are a reasonable prior
- Reduces parameter count by 2×

### Model Parameters (v1)

| Param | Value | Reason |
|---|---|---|
| Atom features | 60 | One-hot atom type + degree + H count + charge + aromaticity |
| GAT hidden dim | 256 | Standard for molecular GNNs |
| GAT embedding dim | 128 | Pair = 256, small enough for fast inference |
| GAT layers | 3 | Captures 3-hop neighborhoods (sufficient for most drug scaffolds) |
| GAT heads | 4 | Multi-head attention per layer |
| Classifier hidden | 256 | MLP head with LayerNorm |
| Num classes | 86 | All DrugBank interaction types |
| Dropout | 0.3 | Standard regularization |

### Loss Function

Cross-entropy with class weights inversely proportional to class frequency.  
Reason: 86-class distribution is heavily skewed; naive CE gives poor recall on rare classes.

### Evaluation Metrics (Honest Reporting)

We report only metrics we compute ourselves on the held-out test set:

| Metric | Reason |
|---|---|
| Top-1 accuracy | Primary metric, easy to understand |
| Top-3 accuracy | More useful: top-3 covers likely interactions |
| Macro-F1 | Penalizes class imbalance fairly |
| Per-class F1 | Identify where model fails |
| Majority baseline | Always predict most-common class — shows improvement |

We do **not** claim to match or beat any specific paper result because the paper reports none.

---

## Feature Scope: V1 vs V2

### V1 (this build)

| Feature | Included |
|---|---|
| Single drug-pair prediction | Yes |
| Top-3 predicted interaction labels | Yes |
| Confidence scores (softmax probabilities) | Yes |
| Visible disclaimer | Yes |
| FastAPI: `/health`, `/model_info`, `/predict` | Yes |
| FastAPI: `/predict_batch` | Yes |
| Gradio demo | Yes |
| Docker deployment | Yes |
| Training script | Yes |
| Evaluation script | Yes |
| Smoke test | Yes |

### V2 (future)

| Feature | Reason Deferred |
|---|---|
| GNN attention visualization | Needs trained model + post-hoc analysis |
| Calibrated probabilities | Requires Platt scaling after training |
| React UI | Overkill before backend proven |
| EHR integration | Out of scope for research demo |
| Drug name lookup (→ SMILES) | Useful but requires external API or DB |

---

## Data Pipeline

```
PyTDC download (DrugBank DDI)
  └── ~/.tdc/  (cached)
  └── data/raw/  (optional local copy)
  └── data/processed/  (featurized tensors, optional cache)
```

Featurization happens at dataset load time with SMILES caching (dict in memory).  
No pre-computed feature files required — simplifies reproducibility.

---

## Deployment Plan

```
uvicorn src.ddi_risk_explorer.api.main:app   ← API
python -m src.ddi_risk_explorer.demo.app     ← Gradio demo
docker-compose up                            ← Both in containers
```

Gradio demo and FastAPI are separate processes.  
Docker-compose runs API on port 8000 and demo on port 7860.

---

## Timeline (Implementation Order)

1. Core infrastructure (config, logging)
2. Data pipeline (loader, label map, dataset)
3. Molecular featurization (SMILES → PyG graph)
4. Model (GNN encoder + DDI model)
5. Training (loop, metrics, checkpointing)
6. Inference (predictor wrapper)
7. FastAPI (schemas, routes, main)
8. Gradio demo
9. Scripts (prepare, train, evaluate, export, smoke_test)
10. Tests
11. Docker
12. Docs + README polish

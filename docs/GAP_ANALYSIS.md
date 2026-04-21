# Gap Analysis

**Date:** 2026-04-21

Compares current repo state against what a production MVP and research portfolio require.

---

## Gap Summary Table

| Area | Current State | Required for MVP | Gap Size |
|---|---|---|---|
| Data loading | `raise NotImplementedError` | Runnable DrugBank loader with splits | Large |
| SMILES → graph | `raise NotImplementedError` | RDKit molecular graph with atom features | Large |
| GNN model | Empty class stubs | GAT encoder + pair classifier | Large |
| Training loop | `raise NotImplementedError` | Full train/val/early-stop loop with checkpointing | Large |
| Evaluation | Not started | Top-1 acc, top-3 acc, macro-F1, per-class report | Large |
| Inference API | `/health` only | `/predict`, `/predict_batch`, `/model_info` | Large |
| Gradio demo | `print(...)` placeholder | Two-drug input → label + score + disclaimer | Large |
| Scripts | Empty directory | `prepare_data`, `train_model`, `evaluate_model`, `smoke_test` | Large |
| Tests | Empty directory | Unit tests for data, features, inference, API | Large |
| Deployment | Empty directory | Dockerfile, docker-compose.yml | Large |
| README | 4 lines | Full project README with architecture, run instructions | Large |
| Model card | Placeholder | Actual metrics, data details, limitations | Medium |
| Config | Partial | Needs ModelConfig, TrainingConfig, paths for metrics/figures | Small |
| Logging | Missing | Structured logging module | Small |

---

## Detailed Gaps

### Gap 1: No model training pipeline
- **Missing:** `DDIPairDataset`, `collate_ddi`, training loop, optimizer, scheduler, checkpointing
- **Impact:** Cannot produce any results
- **Resolution:** Implement `training/dataset.py` + `training/train.py` + `training/metrics.py`

### Gap 2: No molecular featurization
- **Missing:** SMILES → PyG `Data` object conversion, atom feature vector
- **Impact:** Model has no inputs
- **Resolution:** Implement `features/graphs.py` using RDKit

### Gap 3: No model implementation
- **Missing:** `GNNEncoder` (GAT-based), `DDIModel` (encoder + classifier head)
- **Impact:** Nothing to train or infer with
- **Resolution:** Implement `models/gnn_encoder.py` + `models/ddi_model.py`

### Gap 4: No inference module
- **Missing:** Checkpoint loading, single-pair prediction, label decoding, confidence scores
- **Impact:** No predictions possible
- **Resolution:** Implement `inference/predictor.py`

### Gap 5: Incomplete API
- **Missing:** `/predict`, `/predict_batch`, `/model_info` endpoints, request/response schemas, error handling
- **Impact:** Not a usable API
- **Resolution:** Implement `api/schemas.py` + `api/routes.py`, extend `api/main.py`

### Gap 6: No demo
- **Missing:** Gradio interface, drug input fields, result display, disclaimer
- **Impact:** Not demonstrable
- **Resolution:** Implement `demo/app.py`

### Gap 7: No scripts
- **Missing:** All of `scripts/`
- **Impact:** Not reproducible from command line
- **Resolution:** Implement all 5 scripts

### Gap 8: No tests
- **Missing:** All of `tests/`
- **Impact:** No confidence in correctness
- **Resolution:** Implement tests for each module

### Gap 9: No deployment configuration
- **Missing:** Dockerfile, docker-compose.yml
- **Impact:** Not containerizable
- **Resolution:** Write both deployment files

### Gap 10: No real evaluation targets
- **Missing:** Paper reports no metrics; we have no baseline to compare to
- **Decision:** We report our own metrics honestly and compare to a majority-class baseline
- **This is scientifically correct behavior**

---

## What Is Not a Gap

- Repository structure: passes checker with 0 errors
- Config skeleton: exists and is reasonable
- PyTDC integration: notebook proves it works
- Documentation framework: all docs files exist (content is thin but structure is right)
- `.env.example`, `.gitignore`, `Makefile`: present and correct

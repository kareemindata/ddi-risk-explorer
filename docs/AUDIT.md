# Repository Audit

**Date:** 2026-04-21  
**Auditor:** Claude (lead ML systems engineer)  
**Scope:** Full repository audit against paper claims, notebook implementation, and production requirements

---

## 1. Paper vs. Implementation Comparison

### 1.1 What the Paper Claims

The paper ("DDI using AI" conference draft) describes:

- A GNN-based framework for drug-drug interaction prediction
- Multi-class classification over interaction types
- Use of molecular structure (SMILES/graphs) as input features
- Dataset: references both Twosides and DrugBank

**Critical finding:** The paper is a conference draft / literature review hybrid. It contains:
- No quantitative results for the authors' own model
- No reported accuracy, AUC, F1, or any metric from their experiments
- No specification of GNN type (says "a mix of GNNs" without detail)
- No hyperparameters or training configuration
- No ablation studies

The only quantitative numbers cited are from *other papers*:
- BERT-D2 baseline (cited, not theirs): 90.69% accuracy, 81.97% F1

**This means there are no paper results to reproduce or validate against. Any metrics we produce will be original.**

### 1.2 What the Notebook Implements

`notebooks/01_eda_drugbank.ipynb` performs:
- Loads DrugBank DDI via PyTDC (`tdc.multi_pred.DDI`)
- Shows the 86-class interaction label map
- Displays dataset splits and basic statistics
- Produces distribution plots

**The notebook contains zero model training, zero evaluation, and zero inference.** It is pure EDA.

### 1.3 Dataset Facts (Ground Truth from Notebook)

| Property | Value |
|---|---|
| Dataset | DrugBank DDI (via PyTDC) |
| Total pairs | 191,808 |
| Train split | 134,265 |
| Valid split | 19,181 |
| Test split | 38,362 |
| Num classes | 86 (labels 1–86) |
| Drug representation | SMILES strings |
| Drug IDs | DrugBank IDs (e.g., DB00460) |

Class distribution is heavily skewed:
- Label 49 ("risk/severity of adverse effects") dominates
- Labels 47, 73, 4 are also high-frequency
- Many labels have very few examples (long tail)

---

## 2. Current Code State

| Component | File | Status |
|---|---|---|
| Config | `src/ddi_risk_explorer/config.py` | Skeleton — Settings dataclass exists, paths need extension |
| Data loading | `src/ddi_risk_explorer/data/loaders.py` | Stub — `raise NotImplementedError` |
| Graph features | `src/ddi_risk_explorer/features/graphs.py` | Stub — `raise NotImplementedError` |
| GNN encoder | `src/ddi_risk_explorer/models/gnn_encoder.py` | Stub — empty class |
| Pair classifier | `src/ddi_risk_explorer/models/pair_classifier.py` | Stub — empty class |
| Training | `src/ddi_risk_explorer/training/train.py` | Stub — `raise NotImplementedError` |
| Inference | `src/ddi_risk_explorer/inference/predictor.py` | Stub — `raise NotImplementedError` |
| API | `src/ddi_risk_explorer/api/main.py` | Minimal — only `/health` endpoint |
| Demo | `src/ddi_risk_explorer/demo/app.py` | Stub — `print(...)` placeholder |
| Scripts | `scripts/` | Empty directory |
| Tests | `tests/` | Empty directory |
| Deployment | `deployment/` | Empty directory |

**Implementation coverage: ~5% (config scaffold + one API stub)**

---

## 3. Documentation Completeness

| Document | Status | Gap |
|---|---|---|
| ARCHITECTURE.md | Placeholder | High-level only, no component contracts |
| DECISIONS.md | Placeholder | No actual decisions logged |
| EVAL_PLAN.md | Placeholder | No concrete targets (no paper metrics) |
| MODEL_CARD.md | Placeholder | Missing training data details, actual limitations |
| PRODUCT_SPEC.md | Good | Well-specified MVP scope |
| TASKS.md | Placeholder | No concrete task tracking |
| AUDIT.md | This file | New |
| GAP_ANALYSIS.md | New | New |
| MVP_PLAN.md | New | New |
| README.md | Minimal | Needs full polish |

---

## 4. Technical Debt and Risks

| Risk | Severity | Notes |
|---|---|---|
| No paper metrics to validate against | Medium | We must generate and honestly report our own |
| RDKit required for SMILES parsing | High | Must be in environment; conda install needed for some platforms |
| PyTorch Geometric required | High | Heavy dependency; must pin versions carefully |
| 86-class imbalance | High | Focal loss or class-weighted CE required |
| Long SMILES strings | Medium | Some SMILES fail to parse; need graceful fallback |
| No GPU assumption | Medium | Pipeline must run on CPU (slower but works) |
| TDC download on first run | Low | Cached after first download; internet required |

---

## 5. Strengths

- Clean directory structure (passes repo checker with 0 errors)
- Real dataset: DrugBank DDI is a standard, well-cited benchmark
- GNN framing is scientifically defensible
- 86-class multi-class task is non-trivial and portfolio-worthy
- PyTDC integration is reproducible and citable

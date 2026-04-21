# Repository Restructure Plan

**Date:** 2026-04-21  
**Status:** No major restructure needed — directory skeleton is correct.

---

## Current Structure Assessment

The repository structure passes the automated checker with 0 errors, 0 warnings.  
All required and recommended directories exist.  
The `src/ddi_risk_explorer/` package layout is correct.

**No directory restructuring required.**

---

## File-Level Changes Required

### New files to create

```
src/ddi_risk_explorer/
  logging_config.py          ← structured logging setup
  data/
    __init__.py
    loaders.py               ← REPLACE stub with full implementation
    label_map.py             ← 86-class label definitions
    dataset.py               ← DDIPairDataset (PyTorch Dataset)
  features/
    __init__.py
    graphs.py                ← REPLACE stub with SMILES→PyG implementation
  models/
    __init__.py
    gnn_encoder.py           ← REPLACE stub with GAT implementation
    ddi_model.py             ← NEW: full model (encoder + classifier)
    pair_classifier.py       ← REPLACE stub (absorbed into ddi_model.py)
  training/
    __init__.py
    train.py                 ← REPLACE stub with full training loop
    metrics.py               ← NEW: evaluation metric computation
  inference/
    __init__.py
    predictor.py             ← REPLACE stub with full inference wrapper
  api/
    __init__.py
    main.py                  ← REPLACE stub with full FastAPI app
    schemas.py               ← NEW: Pydantic request/response models
    routes.py                ← NEW: route handlers
  demo/
    __init__.py
    app.py                   ← REPLACE stub with Gradio interface

scripts/
  prepare_data.py            ← download and validate dataset
  train_model.py             ← CLI training entrypoint
  evaluate_model.py          ← run evaluation on test set
  export_artifacts.py        ← export model card metrics
  smoke_test.py              ← end-to-end sanity check

tests/
  __init__.py
  conftest.py
  test_data.py
  test_features.py
  test_inference.py
  test_api.py

deployment/
  Dockerfile
  docker-compose.yml
  .dockerignore
```

### Files to modify

```
src/ddi_risk_explorer/config.py   ← add ModelConfig, TrainingConfig, path helpers
README.md                          ← full project README
docs/MODEL_CARD.md                 ← fill in actual content after training
docs/DECISIONS.md                  ← log all architectural decisions
docs/TASKS.md                      ← track progress throughout build
pyproject.toml                     ← add dev dependencies and entry points
```

### Files to leave unchanged

```
CLAUDE.md
check_repo_structure.py
structure_check_report.json
.env.example
.gitignore
Makefile
notebooks/01_eda_drugbank.ipynb
references/papers/DDI_using_AI_Conf_Draft_2.pdf
```

---

## Orphaned Directories

The following empty top-level directories in `src/` are not part of the package and appear to be scaffolding artifacts. They are harmless but should be confirmed as intentional:

```
src/api/
src/data/
src/demo/
src/features/
src/inference/
src/models/
src/training/
```

These do not affect functionality. They will not be deleted (could be intentional parallel structure) but will not be populated.

---

## Package Init Files

Each subdirectory of `src/ddi_risk_explorer/` needs an `__init__.py` to be a proper Python package. These will be created as part of implementation.

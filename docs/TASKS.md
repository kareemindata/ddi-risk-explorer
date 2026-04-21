# Project Tasks

**Last updated:** 2026-04-21

---

## Completed

- [x] Repo structure checker passes (0 errors, 0 warnings)
- [x] EDA notebook: DrugBank DDI loaded, 86-class label map confirmed, 191,808 pairs confirmed
- [x] AUDIT.md written — paper vs. notebook vs. code comparison
- [x] GAP_ANALYSIS.md written — all implementation gaps identified
- [x] MVP_PLAN.md written — architecture decision (GAT molecular encoder), v1 scope
- [x] REPO_RESTRUCTURE_PLAN.md written — file-level change plan
- [x] DECISIONS.md updated with first decisions

## In Progress

- [ ] Core infrastructure: config.py (extended), logging_config.py
- [ ] Data pipeline: loaders.py, label_map.py, dataset.py
- [ ] Molecular featurization: features/graphs.py (SMILES → PyG Data)
- [ ] Models: gnn_encoder.py (GAT), ddi_model.py
- [ ] Training: training/train.py, training/metrics.py
- [ ] Inference: inference/predictor.py
- [ ] API: api/schemas.py, api/routes.py, api/main.py
- [ ] Demo: demo/app.py (Gradio)
- [ ] Scripts: prepare_data, train_model, evaluate_model, export_artifacts, smoke_test
- [ ] Tests: test_data, test_features, test_inference, test_api
- [ ] Deployment: Dockerfile, docker-compose.yml
- [ ] README.md and MODEL_CARD.md polish

## Next (V2)

- [ ] GNN attention visualization (post-hoc interpretability)
- [ ] Calibrated probability outputs (Platt scaling)
- [ ] Drug name → SMILES lookup (PubChem API integration)
- [ ] React frontend replacing Gradio
- [ ] Hyperparameter search (Optuna)
- [ ] Cross-validation evaluation

## Won't Do (V1)

- Clinical deployment
- EHR integration
- Multi-drug (>2) interaction prediction
- Real-time hospital system integration

# Phase 2 — Full-Data No-Drop Predictor: Model Artifact Inventory & Serving Gate

**Purpose:** inventory the committed RQ5 artifacts needed to serve the full-data no-drop
predictor, and identify the one blocker. No modeling, no retraining performed.

## 1. Servable default — recommendation

**Stage 2 single-head ASL** as the product default (per your preference): the *conservative
clinical-tail baseline* — most STABLE serious-rare across 5 seeds (std 0.0002). Stage 3B
transfer is documented as an **optional "aggregate architecture" comparison**, exposed
later, not the first default. (Both are the SAME `MultiModalDrugModel` family; ASL is the
single-head arm, 3B the stratified-transfer arm.)

## 2. Committed artifacts present (sufficient to BUILD the predictor)

| Need | Artifact | Status |
|---|---|---|
| Label index (full 12,725 labels) | `artifacts/research/tables/label_index.csv` (meddra_id, name, frequency, band, severity, severity_weight) | ✅ present |
| Frequency-band metadata | `artifacts/research/rq5/rq5_full_label_band_index.csv` | ✅ present |
| Severity / known-signal metadata | `label_index.csv` + `artifacts/research/tables/rq6_label_signals.csv` (PRR/IC025) | ✅ present |
| Drug graph embeddings (frozen GINE) | `rq5_drug_graph_emb.npz` (1499) + `rq5_drug_graph_emb_recovered.npz` (1531) | ✅ present |
| Drug id vocab | `rq5_drug_id_vocab.csv` (1916) | ✅ present |
| Drug name tokens / tokenizer | `rq5_drug_name_tokens.json` (token_vocab + per-drug tokens) | ✅ present |
| Representation map (category/has_graph) | `rq5_drug_representation_map.csv` | ✅ present |
| Pairs + label matrix (for any rebuild) | `rq5_full_pairs_dataset.csv`, `rq5_full_labels.npz` | ✅ present |
| Model architecture code | `src/ddi_risk_explorer/research/multimodal.py` (`MultiModalDrugModel` = Stage 2 ASL arch) | ✅ present |
| Frozen GINE encoder checkpoint | `artifacts/checkpoints/model.pt` (used to build graph_emb) | ✅ present |
| Evaluation metadata (the model's accepted metrics) | `rq5_multiseed_summary.csv`, `stage4_exp_summary.csv` (arm A1 = ASL current) | ✅ present |

## 3. The blocker — NO trained full-data checkpoint is committed

**The trained Stage-2 ASL `MultiModalDrugModel` weights were never persisted.** Verified:

- `scripts/run_rq5_multiseed.py`, `run_rq5_stage3b.py`, `run_rq5_fulldata_experiments.py`,
  `stage4_run_experiment.py` contain **no `torch.save`** — they save metrics + per-label AP
  CSV/JSON only; each trained model is discarded after evaluation.
- A scan of **every** `.pt` in the repo finds **none** with the `MultiModalDrugModel`
  signature (no `id_emb`, no 12,725-wide output head). The committed checkpoints are:
  - `model.pt`, `model_cold.pt`, `model_warm.pt`, `model_ms_{cold,warm}_*.pt` — the DrugBank
    **GINE link model** (encoder + DDI `head`), NOT the side-effect multi-label model;
  - `twosides_head.pt` — the **legacy frequency-thresholded** side-effect head (the Phase-1
    demo predictor; 1,134 labels, threshold-deleted — contradicts no-drop).

So the *features, labels, architecture, and accepted metrics* of the full-data no-drop
model are all committed, but **the trained predictor weights are not** — there is nothing
to load and serve.

## 4. Decision required (the instruction conflicts with reality)

Phase 2 says *"only expose the already-committed full-data no-drop model artifacts"* AND
*"do not retrain."* These cannot both be satisfied: the servable weights do not exist, and
the only way to obtain them is to run the (already-committed, already-accepted) Stage-2 ASL
training once to **persist** them. Options:

- **Option A (recommended) — one-time materialization (reproduction, not new modeling).**
  Run the EXISTING committed Stage-2 ASL code/config/seed ONCE, with the sole change being a
  `torch.save` of the trained weights to `artifacts/checkpoints/rq5_asl_fulldata.pt`. No
  architecture change, no hyperparameter change, no new experiment — it reproduces the
  already-accepted model and saves it. Then build the serving wrapper + API on the saved
  checkpoint. (Technically this *runs training once*; I will not do it without your explicit
  OK, since you said "do not retrain.")
- **Option B — serving scaffolding now, legacy stays active.** Build the full-data serving
  wrapper + API fields + risk-card schema (`model_family`, `default_model`, `label_space`,
  `tail_preservation`) that load `rq5_asl_fulldata.pt` *when present*; until it exists the API
  keeps the legacy predictor, clearly labeled "full-data predictor not yet materialized." No
  retraining; but the demo still serves legacy predictions for now.
- **Option C — defer Phase 2** until a checkpoint is materialized by another route.

**My recommendation: Option A** — it is the only path that actually makes the demo serve
tail-preserving full-data predictions, and materializing an already-accepted model spec is
reproduction-for-serving, not "new modeling." But it requires running training once, so I am
stopping for your explicit approval rather than assuming it.

*No code was run to train or change any model in producing this inventory.*

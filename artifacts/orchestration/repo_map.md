# Repository Map — DDI Risk Explorer

> **Provenance.** Date: 2026-06-26 · Branch: `refactor/risk-stratified-progressive-transfer`
> · Parent commit: `b26c8ad` · Author: hand-authored this session (Repository Cartography Squad,
> emulated as a work package — no agents spawned). · Status: **Phase 1 cartography, initial pass.**
> Read-only inventory. No scientific code or artifact was modified to produce this file.

> **Reading caveat.** Pipeline edges below are **inferred from script names + `configs/` +
> `research/config.py`, NOT yet code-verified.** Treat every "→" as a hypothesis for the
> Cartography follow-up (script-dependency agent) to confirm by reading imports and I/O. Items
> marked *(candidate duplicate/stale)* are suspicions, not assertions — none confirmed dead.

---

## 0. Top-level layout

```
ddi-risk-explorer/
├── src/ddi_risk_explorer/   50 .py  — library (data, models, research, product, api, training)
├── scripts/                 82 .py  — entry points (pipeline stages, experiments, builders)
├── configs/                  1      — layered_ddi.yaml
├── tests/                    9 .py  — pytest suite
├── data/                            — TWOSIDES + drug resolution caches (twosides_clean.csv = 2.4 GB)
├── artifacts/             1,127 f   — checkpoints, metrics, research outputs, reports, figures
├── paper/                           — THREE manuscript sources (see §6)
├── deployment/ assets/ docs/ deploy*/ — HF Space, demo UI, docs
├── README.md  Makefile  pyproject.toml  requirements.txt  Demo.html  index.html
```

Git: branch `refactor/risk-stratified-progressive-transfer` off `research/longtail-tail-preservation`
(parent `b26c8ad`). Not pushed.

---

## 1. Data paths (from `research/config.py`)

| Logical | Path | Notes |
|---|---|---|
| TWOSIDES (clean, used) | `data/twosides_clean.csv` | **2.4 GB** — full version-pinned release |
| TWOSIDES (legacy) | `data/twosides.csv` | 1.5 MB — Phase-0 gate rejects as degenerate |
| Label name map | `data/twosides_se_name_map.json` | 504 KB — MedDRA code→name; required for auditable run |
| Drug inventory / resolution | `data/drug_inventory.csv`, `drug_smiles_map_validated.csv`, `drug_encodability.csv`, `ambiguous_mappings.csv`, `drug_resolution_failures.csv`, `invalid_smiles.csv` | RxNorm→SMILES + QC outputs |
| Caches | `data/pubchem_name_smiles_cache.json`, `data/external_evidence_cache/`, `data/stage4_cache/`, `data/raw/` | |
| DrugBank | `data/drugbank.tab` | Layer-1 / GINE pretraining source |
| Default checkpoint | `artifacts/checkpoints/model.pt` | |

---

## 2. Library modules (`src/ddi_risk_explorer/`)

- **data/** — `twosides_loader.py`, `twosides_dataset.py`, `dataset.py`, `loaders.py`,
  `label_map.py` (TWOSIDES ingest + label universe).
- **models/** — `gnn_encoder.py` (GINEConv ×4), `ddi_model.py`, `pair_classifier.py`,
  `se_head.py` (Layer-1 DrugBank + Layer-2 side-effect heads).
- **features/** — `graphs.py` (SMILES→graph, atom/bond featurization).
- **research/** — the long-tail track (new-direction core):
  `config.py` (seeds, bands, severity, cutoffs, paths), `phase0_data_gate.py`,
  `drug_resolver.py`, `smiles_qc.py`, `severity.py`, `disproportionality.py` (PRR/ROR/IC),
  `label_layers.py` (**stratum scheme — see §5 finding**), `layered_eval.py`,
  `losses.py` (BCE/wBCE/focal/ASL/DB), `metrics.py`, `models.py`, `multimodal.py`
  (`MultiModalDrugModel`, `StratifiedMultiModalModel`, `LayeredMultiModalModel`), `rq_report.py`.
- **training/** — `train.py`, `train_twosides.py`, `metrics.py`, `twosides_metrics.py`.
- **inference/** — `predictor.py`, `se_predictor.py`.
- **product/** — `service.py`, `fulldata_predictor.py`, `app.py`, `schema.py`, `demo_data.py`.
- **api/** — `main.py`, `routes.py`, `schemas.py` (FastAPI). **demo/** — `app.py` (Gradio).

---

## 3. Entry scripts (`scripts/`, 82) grouped by stage

> *(inferred grouping; confirm I/O in Cartography follow-up)*

**Data ingest / QC**: `fetch_twosides.py`, `_download_twosides.py`, `prepare_data.py`,
`qc_smiles.py`, `resolve_drug_structures.py`.
**Phase-0 gate**: `run_research_phase0.py`.
**RQ datasets**: `prep_rq5_fulldata.py`, `prep_rq5_modeling.py`, `build_rq5_dataset.py`,
`build_label_semantics.py`, `materialize_rq5_asl_fulldata.py`.
**RQ experiments**: `run_rq5_experiment1.py`, `run_rq5_fulldata_experiments.py`,
`run_rq5_stage3a.py`, `run_rq5_stage3b.py`, `run_rq5_stage3c.py`,
`finalize_rq5_*.py` (×6: fulldata_answer, multiseed, stage2, stage3a/b/c),
`run_research_rq2_rq3.py`, `run_research_rq6.py`, `sweep_twosides_thresholds.py`.
**Layered framework (new-direction precursor)**: `run_layered_experiment.py`
(reads `configs/layered_ddi.yaml`), `preflight_layered.py`, `overfit_layered.py`,
`build_layered_summary.py`.
**Multi-seed**: `run_multi_seed.py`, `run_rq5_multiseed.py` *(candidate duplicate — confirm)*.
**Encoder / SOTA**: `run_gine_finetune.py`, `approach_sota.py`, `run_benchmark_protocol.py`,
`run_ablations.py`.
**Stage-4 representation recovery**: `stage4_recovery.py`, `stage4_build_recovered_features.py`,
`stage4_run_experiment.py`, `stage4_baseline_reconciliation.py`, `stage4_recovery_report.py`.
**Calibration / triage**: `analyze_calibration.py`, `phase4_calibration_triage_eval.py`,
`phase4_report.py`, `phase4b_serious_rare_triage.py`.
**External evidence / gold set**: `build_serious_rare_candidate_pool_v0.py`,
`fetch_external_evidence_v0.py`, `build_evidence_packets_v0.py`,
`build_adjudication_package_v0_1.py`, `ingest_adjudication_reviews_v0_1.py`,
`build_reviewer_pilot_v0_1.py`, `post_fanout_refinement_v0_1.py`.
**Legacy train/eval** *(candidate duplicate/stale trio — confirm)*: `train_model.py`,
`train_twosides.py`, `train_twosides_curated.py`; `evaluate_model.py`, `evaluate_twosides.py`.
**Verification**: `verify_project.py` (46 empirical checks), `smoke_test.py`,
`smoke_test_fulldata_serving.py`.
**Reports / figures / paper**: `build_thesis_report.py`, `build_rq5_synthesis.py`,
`render_paper_figures.py`, `render_paper_diagrams.py`, `build_ieee_html.py`, `build_ieee_tex.py`,
`build_explainer_html.py`, `render_explainer_figures.py`, `build_site.py`, `render_site_figures.py`,
`make_*_figures.py` (×3), `export_artifacts.py`, `finalize_v1.py`.
**Deploy / demo / serving**: `deploy_hf_space_v2.py`, `deploy_layer2_to_space.py`,
`recreate_hf_space.py`, `update_hf_space.py`, `push_to_hf.py`, `run_product_demo.py`,
`build_industry_demo_v0.py`, `dump_attention.py`.

---

## 4. Existing artifacts & metrics (1,127 files)

| Dir | Files | Holds |
|---|---:|---|
| `artifacts/checkpoints/` | 32 | `model.pt`, warm/cold, ablations A–I, multiseed ×5, `rq5_asl_fulldata.pt`, twosides heads |
| `artifacts/metrics/` | 30 | `results_{warm,cold}.json`, `results_ablate_{A..I}.json`, `results_ms_{cold,warm}_{seed}.json`, `calibration_{cold,warm}.json`, `twosides_sweep.json`, `v1_summary.json` |
| `artifacts/research/rq5/` | 90 | `rq5_full_metrics.json`(+`_random`), `label_layer_summary.json`, `rq5_stage3{a,b,c}_metrics.json`, `rq5_multiseed_*` (summary/pairwise/stability/serious_rare/per-label-AP/raw/sanity), dataset cards |
| `artifacts/research/layered/` | 60 | layered A–F × seeds × {cold,warm} runs + `layered_results.md` |
| `artifacts/research/stage4/` | 55 | recovery report/manifest, 2×2 experiment |
| `artifacts/research/gold_standard/` | 27 | candidate pool, evidence, adjudication harness |
| `artifacts/research/product_eval/` | 11 | calibration/triage (`phase4_*`) |
| `artifacts/research/tables/` | 10 | RQ2/RQ3 CSVs (e.g. `rq3_severity_by_band.csv`) |
| `artifacts/research/reports/` | 36 | the markdown reports + the **`paper_ieee.*`** I generated this session |
| `artifacts/ablations/` `A..I` | 2 each | per-arm |
| `artifacts/attention/`, `figures/`, `multiseed/`, `sample_predictions/` | | viz / serving |

**Target denominator/orchestration dirs that DO NOT exist yet** (to be created by their squads,
never pre-stubbed): `denominators/`, `product_universe/`, `medical_validity/`, `weak_labels/`,
`splits/`, `layers/`, `progressive_transfer/`, `baselines/`, `evaluation/`, `calibration/`,
`external_evidence/`, `benchmarks/`, `statistics/`, `tests/` (report), and this `orchestration/`.

---

## 5. TOP OPEN FINDING — competing layer/denominator schemes (spine of this task)

There are **two different stratification schemes live in the repo**, and they do not agree:

| Scheme | Source | Bands | rare def | serious-rare |
|---|---|---|---|---|
| **5-band frequency** | `research/config.py` `FREQUENCY_BANDS` + `band_of()` | common ≥200 · mid 50–200 · rare **10–50** · extreme 1–10 · **absent** 0 | 10–49 | (not a band; severity is orthogonal) |
| **4-stratum layered** | `research/label_layers.py` → `label_layer_summary.json` | common 4,684 · mid 1,967 · rare **4,879** · serious_rare 1,195 | **0–49** (folds extreme+absent) | 1,195 (rare∧serious), 1,098 trainable |

Consequence already shipped in the paper I built this session
(`paper_ieee_dont_drop_the_tail.md` / `paper_ieee.pdf`): **the two schemes are mixed.**
- Fig. 2 (pyramid) uses the **4-stratum** counts (4,684 / 1,967 / 4,879 / 1,195).
- §III text uses the **5-band** scheme **plus "771 serious-rare evaluable"** (a third number =
  serious-rare labels with ≥1 cold-test positive).
- Fig. 7 (forest plot) plots **5 bands** (common/mid/rare/extreme/serious-rare).

So at least **four serious-rare-adjacent denominators** coexist without a single naming table:
12,725 (reachable) · 10,773 (full-arm evaluable) · 1,195 (serious_rare total) · 771
(serious_rare cold-test-evaluable) — exactly the failure the Denominator squad must fix.
**Do NOT reconcile now** (FIRST ACTIONS = inventory + stop). Recorded for Phase 2.

---

## 6. Paper sources — three, disambiguated (do not assume the `.md` is canonical)

| File | Identity | mtime | Role for the NEW direction |
|---|---|---|---|
| `paper/ddi_gnn_paper.tex` (+`references.bib`, 19) | **Published** companion — "Edge-Aware GNN for DDI Typing…", IEEE Xplore **11428029** | 2026-05-22 | **Frozen prior work.** Cite, do not rewrite. |
| `paper/ddi_tail_paper.tex` (+`references_tail.bib`, 31; Part-B = `% VERIFY`) | **Long-tail flagship** LaTeX manuscript — "Don't Drop the Tail…" | 2026-06-22 | Long-tail/new-direction narrative, **LaTeX form**. |
| `artifacts/research/reports/paper_ieee_dont_drop_the_tail.md` (+ generated `paper_ieee.{tex,html,pdf}`) | Long-tail manuscript, **markdown** — "Keep the Fatal Few" | 2026-06-25 | Long-tail/new-direction narrative, **actively maintained this session** (added §VI-H matched protocol, 7 figures). |

**Divergence risk:** the long-tail paper exists as BOTH `paper/ddi_tail_paper.tex` (2026-06-22)
and the markdown (2026-06-25, newer, where my recent edits live). They are parallel and may have
drifted. The Paper-Rewrite squad (Phase 8) must pick **one** canonical source for the new direction
and reconcile the other; until then, **canonical-for-new-direction is undecided** (flagged, not
chosen). The published GNN paper is out of scope except as cited prior work.

---

## 7. Build / run entry points

`Makefile` targets: `check, data, smoke, train, train-quick, evaluate, api, demo, test,
docker-up, docker-down`. `pyproject.toml`: name `ddi-risk-explorer` v0.1.0, py≥3.10, pytest config.
Deps (from `requirements.txt`/imports): torch, torch_geometric, rdkit, scikit-learn, scipy, pandas,
numpy, fastapi, gradio, matplotlib, pyyaml. No local LaTeX/pandoc engine (PDF built via Chrome
headless this session).

See `repo_graph.json` for the machine-readable (inferred) pipeline edges and
`master_review.md` for the orchestration plan, squads, gates, and non-negotiables.

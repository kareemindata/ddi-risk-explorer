# DDI Risk Explorer — Code Architecture Mind-Map

*Maps the committed codebase: packages → modules → scripts → artifacts, and the
data → model → evaluation → evidence → product flow. Two renderings: a **Mermaid mindmap**
(for viewers that support it) and an identical **nested text outline** (always renders).
Grounded in the actual files under `src/ddi_risk_explorer/` and `scripts/`.*

---

## 1. Mermaid mind-map (visual)

```mermaid
mindmap
  root((DDI Risk Explorer))
    Research engine<br/>src/ddi_risk_explorer/research
      Data gate
        phase0_data_gate.py · RQ1 audit
        drug_resolver.py · RxNorm→SMILES
        smiles_qc.py · RDKit QC + classify
        severity.py · severity keyword map
      Modeling
        multimodal.py · MultiModal + Stratified models
        losses.py · BCE/wBCE/focal/ASL/DB
        models.py · model defs
        metrics.py · per-band/SR AUPRC, R@/P@
      Pharmacovigilance
        disproportionality.py · PRR/ROR/IC025 RQ6
        rq_report.py · RQ synthesis
    Supporting packages
      data/ · dataset, label_map, loaders, twosides_*
      features/ · graphs.py (frozen GINE)
      models/ · gnn_encoder, ddi_model, pair_classifier, se_head
      training/ · train, train_twosides, metrics
      inference/ · predictor, se_predictor
    Product
      product/ · app, service, fulldata_predictor, schema, demo_data
      product/static · PV-review dashboard
      api/ · main, routes, schemas
    Scripts pipeline
      Ingest & build
        fetch/prep/build_rq5_dataset
        resolve_drug_structures, qc_smiles
        build_label_semantics
      Research phases
        run_research_phase0
        run_research_rq2_rq3
        run_research_rq6
      RQ5 stages
        run_rq5_fulldata_experiments · Stage 1-2
        run_rq5_stage3a/b/c · Stage 3
        run_rq5_multiseed · CIs
        finalize_rq5_*
      Stage 4 recovery
        stage4_baseline_reconciliation
        stage4_recovery
        stage4_build_recovered_features
        stage4_run_experiment
      Eval & calibration
        phase4_calibration_triage_eval
        phase4b_serious_rare_triage
        phase4_report
      Gold-standard pathway
        build_serious_rare_candidate_pool_v0
        build_evidence_packets_v0
        fetch_external_evidence_v0
        post_fanout_refinement_v0_1
        build_adjudication_package_v0_1
        ingest_adjudication_reviews_v0_1
      Synthesis & figures
        build_rq5_synthesis
        render_paper_figures
        materialize_rq5_asl_fulldata
    Artifacts
      research/rq5 · metrics, multiseed, perlabel AP
      research/reports · paper, synthesis, figures
      checkpoints · rq5_asl_fulldata.pt
      product_eval · phase4_*
```

---

## 2. Nested text outline (authoritative fallback)

```
DDI Risk Explorer
│
├── src/ddi_risk_explorer/research/        ← THE THESIS ENGINE
│   ├── phase0_data_gate.py                RQ1 — reject unfit data (audit gate)
│   ├── drug_resolver.py                   RxNorm → SMILES (PubChem/DrugBank)
│   ├── smiles_qc.py                       RDKit QC; classify_and_canonicalize →
│   │                                        {None, combination, biologic, trivial, invalid}
│   ├── severity.py                        mild→fatal keyword map (auditable)
│   ├── disproportionality.py              RQ6 — PRR / ROR / IC025
│   ├── multimodal.py                      MultiModalDrugModel (graph+id+name+cat+flags),
│   │                                        StratifiedMultiModalModel (decoupled heads + transfer)
│   ├── losses.py                          BCE / weighted-BCE / focal / ASL(γ⁻4 γ⁺1 clip.05) / DB
│   ├── metrics.py                         per-band & serious-rare AUPRC, macro/micro, R@15/P@15
│   ├── models.py · config.py · rq_report.py
│
├── src/ddi_risk_explorer/  (supporting)
│   ├── data/        dataset.py, label_map.py, loaders.py, twosides_dataset/loader.py
│   ├── features/    graphs.py            frozen GINE molecular-graph features
│   ├── models/      gnn_encoder.py, ddi_model.py, pair_classifier.py, se_head.py
│   ├── training/    train.py, train_twosides.py, metrics.py
│   ├── inference/   predictor.py, se_predictor.py
│   ├── product/     app.py, service.py, fulldata_predictor.py, schema.py, demo_data.py,
│   │                static/index.html   ← PV-review dashboard (10-case demo)
│   ├── api/         main.py, routes.py, schemas.py
│   └── demo/        app.py
│
├── scripts/   (pipeline, by phase)
│   ├── INGEST/BUILD   _download_twosides, fetch_twosides, prepare_data,
│   │                  prep_rq5_modeling/fulldata, build_rq5_dataset,
│   │                  resolve_drug_structures, qc_smiles, build_label_semantics
│   ├── RESEARCH       run_research_phase0 (RQ1), run_research_rq2_rq3 (thresholding/outlier),
│   │                  run_research_rq6 (disproportionality)
│   ├── RQ5 STAGES     run_rq5_fulldata_experiments (Stage 1-2 arms A-H),
│   │                  run_rq5_stage3a/b/c (scratch/transfer/lexical),
│   │                  run_rq5_multiseed (5-seed CIs),
│   │                  finalize_rq5_{stage2,stage3a,stage3b,stage3c,multiseed,fulldata_answer}
│   ├── STAGE 4        stage4_baseline_reconciliation (5-state taxonomy),
│   │                  stage4_recovery (RxNav/PubChem/ChEMBL/UniChem/DailyMed),
│   │                  stage4_build_recovered_features, stage4_run_experiment (2×2×5seed),
│   │                  stage4_recovery_report
│   ├── EVAL/CALIB     phase4_calibration_triage_eval, phase4b_serious_rare_triage,
│   │                  phase4_report, analyze_calibration, evaluate_model/twosides
│   ├── GOLD-STD PATH  build_serious_rare_candidate_pool_v0, build_evidence_packets_v0,
│   │                  fetch_external_evidence_v0 (openFDA FAERS/label + PubMed),
│   │                  post_fanout_refinement_v0_1, build_adjudication_package_v0_1,
│   │                  ingest_adjudication_reviews_v0_1, build_reviewer_pilot_v0_1
│   ├── PRODUCT/DEMO   build_industry_demo_v0, run_product_demo,
│   │                  materialize_rq5_asl_fulldata, smoke_test_fulldata_serving
│   └── SYNTH/FIG      build_rq5_synthesis, build_thesis_report, render_paper_figures,
│                      make_{readme,twosides,explainer}_figures, export_artifacts
│
└── artifacts/
    ├── research/rq5/      rq5_full_metrics.json, rq5_stage3{a,b,c}_metrics.json,
    │                      rq5_multiseed_{summary,pairwise,stability,serious_rare}.csv,
    │                      rq5_multiseed_perlabel_ap_{ASL,3B}_{seed}.csv, datasets, band index
    ├── research/reports/  paper_ieee_*, paper_dont_drop_*, rq5_synthesis/consolidation/package,
    │                      thesis_companion_full.md, figures/, phase0_data_card.json
    ├── checkpoints/       rq5_asl_fulldata.pt (+ manifest)
    └── product_eval/      phase4_report.md, phase4_priority_thresholds.json
```

---

## 3. End-to-end flow (the spine)

```
TWOSIDES raw
   │  run_research_phase0  +  phase0_data_gate.py
   ▼  (RQ1: reject broken cache, accept pinned release)
Drug resolution + QC
   │  resolve_drug_structures · smiles_qc.py · severity.py
   ▼  → 1,916 drugs (1,499 graph / 417 non-graph), severity map
RQ5 modeling dataset
   │  build_rq5_dataset · prep_rq5_fulldata
   ▼  211,989 pairs × 12,725 labels · bands (train prevalence) · cold-drug split
Stage 1-2  losses & ablations          run_rq5_fulldata_experiments
   │  multimodal.py + losses.py  → arms A-H  → ASL selected (rq5_full_metrics.json)
Stage 3  decoupled heads               run_rq5_stage3a/b/c
   │  3A scratch (starved) → 3B transfer (recovers 4-5×) → 3C lexical (harmful)
Stage 4  representation recovery        stage4_* (5/178, 27/62; predictive NULL)
   │
Multi-seed CIs (AUTHORITATIVE)          run_rq5_multiseed
   │  ASL vs 3B → serious-rare UNRESOLVED (paired CI ∋ 0; seed flip)
Calibration & triage (RQ7)              phase4_calibration_triage_eval
   │  ECE 0.14-0.28 · global top-K all-common · SR-restricted ranking (2.18× p90)
Disproportionality + external evidence  run_research_rq6 · fetch_external_evidence_v0
   │  PRR/ROR/IC025 (RQ6) · FAERS/label/PubMed corroboration (335 pool)
Human adjudication boundary             build_adjudication_package_v0_1  ── NO labels by code
   │
Product (PV-review triage demo)         materialize_rq5_asl_fulldata · run_product_demo
   ▼  full-data no-drop predictor + evidence drawer + confounding flags
Paper & figures                         build_rq5_synthesis · render_paper_figures
```

**Color key for the story:** ✅ ASL tail-preservation & transfer recovery are real and measured;
⚠️ serious-rare superiority is *unresolved*, Stage-4 is a *null*, lexical semantics is *harmful*,
scores are *uncalibrated*; 🔒 all gold-standard/causal/clinical-label decisions are frozen behind
human pharmacist adjudication.

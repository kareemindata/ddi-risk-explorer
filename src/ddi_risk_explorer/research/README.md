# Long-Tailed DDI Side-Effect Prediction — Evidence-Generating Research System

A PhD-grade framework where **every research question is answered by code, data,
metrics, and reproducible experiments — not opinion**. Each RQ has a fixed
answer shape (`Hypothesis / Experiment / Metrics / Key Results / Evidence /
Answer / Limitations / Next Step`) enforced by `rq_report.RQAnswer.validate()`:
an RQ with no computed `key_results` is *rejected*.

The central thesis under study: **frequency thresholding on FAERS-derived
polypharmacy data silently deletes the rare-but-serious adverse-event tail,
inflates macro-AUROC, and produces a non-auditable model. Keeping the full
label space with disproportionality-aware, severity-weighted, frequency-
stratified long-tail learning is the scientifically and clinically defensible
alternative.**

Layer 1 (DrugBank 86-class, 96% top-1, multi-seed + calibration) is **kept as
a clean-benchmark methods baseline** and is *not* discarded — see RQ4.

---

## Pipeline order (each stage gated by the previous)

| Stage | Question | Module | Status |
|---|---|---|---|
| 0 | reproducibility / config | `config.py` | ✅ runs |
| 1 | **RQ1** data foundation & auditability | `phase0_data_gate.py` | ✅ runs — **HARD GATE** |
| 2 | **RQ2** is frequency thresholding legitimate? | `metrics.py` + driver | ⛔ blocked by RQ1 |
| 3 | **RQ3** are rare SEs "outliers"? | `severity.py` | ⛔ blocked by RQ1 |
| 4 | **RQ4** is clean-benchmark research enough? | Layer-1 splits + `metrics.py` | partial (Layer 1 done) |
| 5 | **RQ5** can long-tail learning preserve the tail? | `models.py` + `losses.py` | ✅ code runs; ⛔ training blocked by RQ1 |
| 6 | **RQ6** disproportionality vs raw frequency | `disproportionality.py` | ✅ runs |
| 7 | **RQ7** severity-weighted evaluation | `metrics.py` + `severity.py` | ✅ runs |
| 8 | evidence report | `rq_report.py` | ✅ runs |

**⛔ Everything downstream of RQ1 is blocked until the data gate passes.** Right
now it does **not** pass — see below.

---

## Phase 0 result on the current data (already executed)

`python scripts/run_research_phase0.py` → **exit code 2, pipeline HALTED.**

```
rows                  : 10,468
unique drug pairs     : 145          [FAIL  C2: < 5000]
unique side effects   : 1,007        [PASS  C3]
label freq max/med/min: 66 / 6 / 1   [FAIL  C4: max < 100 -> degenerate snapshot]
labels without name   : 0  (0.0%)    [PASS  C5]
persisted name map    : False        [FAIL  C6]
VERDICT: UNFIT
```

This is the cached PyTDC TwoSides — the degenerate snapshot. There is **no
`common` band at all** (band counts: common 0 / mid 12 / rare 358 / extreme 637),
so frequency-stratified learning is *mathematically impossible* on it. The gate
refuses to proceed and writes `artifacts/research/reports/phase0_data_card.json`.

### Remediation (Phase 0 → fit)
1. Download a **version-pinned, complete** TwoSides release — Tatonetti/Stanford
   TWOSIDES (2012, nsides.io) or **OnSIDES**. Pin the file hash in `config.py`.
2. Persist a `{label_id → UMLS CUI → MedDRA preferred term}` map at
   `data/twosides_se_name_map.json` (≥99% coverage).
3. Re-run the gate. Only on `VERDICT: FIT` do RQ2–RQ7 unlock.

---

## Module map

### `config.py` — single source of truth
Seeds, device, **frequency bands** (`common ≥200 / mid 50–200 / rare 10–50 /
extreme 1–10`), **severity categories + weights**, **threshold grid**
(`1,5,10,25,50,100,200`), **disproportionality cutoffs** (PRR≥2, ROR-lo>1,
IC025>0), Phase-0 fitness bars. `set_global_seed`, `reproducibility_report`.

### `phase0_data_gate.py` — RQ1 (hard gate)
`run_phase0(cfg)` measures the data card (rows, pairs, labels, freq distribution,
unnamed fraction, name-map coverage, per-band counts), applies pass/fail bars
(C1–C6), and **raises `DataGateError`** with exact remediation if UNFIT. Writes
the data card + checks tables. Schema-detects PyTDC / nSIDES / OnSIDES columns.

### `losses.py` — RQ5 arms
`bce`, `weighted_bce` (inverse-freq pos_weight), `focal` (Lin 2017),
`asl` (Asymmetric Loss, Ben-Baruch 2021), `db` (Distribution-Balanced Loss,
Wu ECCV 2020). `build_loss(name, pos_freq, n_samples)`. All verified to backprop.

### `metrics.py` — the tail cannot hide
Per-label AP/AUROC; macro+micro; **per-frequency-band** macro AP/AUROC;
**severity-weighted macro-AP + missed-serious-rate** (RQ7); precision/recall@k;
multi-label ECE; `n_labels_above_ap` (the honest replacement for the legacy
"2/1134 reached AUROC 0.95"); **bootstrap CIs** for any scalar. `full_evaluation`
returns one `EvalReport` per model arm.

### `disproportionality.py` — RQ6
`prr`, `ror` (+95% CI), `information_component` (IC + IC025, BCPNN shrinkage).
`compute_signal` decides "signal" by the config cutoffs.
`contingency_from_cooccurrence` builds the vectorized 2×2 tables.
**Demonstrated:** a SE with only 3 co-occurrences → PRR 597, IC025 5.24,
SIGNAL=True — deleted by a ≥200 frequency cut, kept by disproportionality.

### `severity.py` — RQ3 + RQ7
Auditable keyword heuristic mapping SE **name → ordinal severity**
(`mild<moderate<serious<severe<fatal`); conservative default `moderate`;
swappable for an expert MedDRA-IME map via `load_map`. `serious_mask` counts how
many serious labels a threshold deletes. `build_severity_vectors` yields the
per-label weight array for severity-weighted metrics.

### `models.py` — RQ5 contribution
`FrequencyStratifiedHeads`: one **shared frozen GINE encoder** + **parallel
band-specific classifier heads** (Decoupling, Kang ICLR 2020). `forward_bands`
(train: each head, its own re-balancing loss on its columns) and `forward`
(infer: reassemble the **full** L-dim logits — nothing hidden). `warm_start_from`
implements the operator's "use high-frequency weights" insight *correctly*:
copies the shared trunk from a common head to a rarer head, but leaves the final
classifier fresh + zero-biased so it is **re-balanced**, not inheriting head-class
bias. Parallel (not sequential) to avoid error compounding. `assign_bands` routes
each label column to its band by train frequency.

### `rq_report.py` — evidence enforcement
`RQAnswer` (validated: no evidence → no answer), `ThesisReport` (renders
Markdown + JSON from results), `RQ_CATALOG` (fixed RQ wording), `new_answer`.

---

## RQ5 experiment matrix (unlocks after Phase 0 = FIT)

| # | Arm | Loss | Label space |
|---|---|---|---|
| 1 | threshold baseline (legacy) | bce | ≥200 only (tail deleted) |
| 2 | full labels, naive | bce | all |
| 3 | weighted | weighted_bce | all |
| 4 | focal | focal | all |
| 5 | ASL | asl | all |
| 6 | DB loss | db | all |
| 7 | stratified heads | per-band | all |
| 8 | stratified + transfer init | per-band + warm_start | all |
| 9 | + label-semantic head (extreme tail) | per-band + text-emb | all |

Each arm reports overall + per-band + serious-rare + AUPRC + calibration +
per-label AP + P@k/R@k + #rare-labels-above-meaningful-AP + bootstrap CI. The
claim "keep beats delete" is settled by **per-band and severity-weighted**
numbers, not the macro headline.

---

## Reproduce

```bash
python scripts/run_research_phase0.py        # Section 0 + RQ1 gate (halts: exit 2)
python scripts/run_research_phase0.py --no-halt   # measure only
```

Self-tests of losses / metrics / disproportionality / severity / model run green
on synthetic long-tail data (see commit message for the transcript).

## What this system proves vs does not

**Proves now** (computed): the cached data is unfit and the pipeline correctly
refuses it (RQ1); disproportionality keeps rare strong signals a frequency cut
deletes (RQ6); the rare tail carries serious outcomes via the severity map (RQ3
mechanism); the long-tail architecture + losses are correct and trainable (RQ5
code).

**Cannot prove until Phase 0 = FIT**: the *empirical* RQ2/RQ5/RQ7 numbers
(threshold-vs-keep performance, per-band lift from transfer init, severity-
weighted model ranking) — because the real frequency distribution and names are
required and the current snapshot has neither.

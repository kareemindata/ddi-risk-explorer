# Phase 5.9 — Experimental Upgrade Design (Option 2)
## Making the system capable of answering the mechanism question

> DESIGN ONLY — no training executed here. This roadmap states what must be acquired/built and the
> exact protocol; execution is a separately authorised phase, gated on the pre-registered probe.
> Provenance 2026-06-28. Assumes NO missing data currently exists (everything below is to be obtained).

### 1. What is missing (precise)
| missing item | why it blocks the question | current status |
|---|---|---|
| **Drug-intrinsic mechanism labels** (CYP/UGT enzyme role; transporters; protein targets; pathways) | no target to probe/decode mechanism against → verdict E | absent in-project; external |
| **Persisted strict-cold checkpoints + activation hooks** for M3/M8/M9/MB1/MB2 | the decisive (inductive) failure models cannot be analysed | NOT persisted (in-memory) |
| **An inductive (unseen-drug) probe regime** | transductive probes inflate and cannot adjudicate cold failure | only transductive available |
| **A mechanism-level evaluation target** | serious-rare AUPRC has a sparsity ceiling; cannot show mechanism gain | not defined |

### 2. How to obtain / proxy each (drug-intrinsic ONLY; pair-level DDI tables forbidden = leakage)
- **Enzymes/transporters:** DrugBank (enzymes, transporters fields); FDA/Flockhart CYP substrate/
  inhibitor/inducer tables; PharmGKB. → per-drug × enzyme membership (SAFE, one-drug property).
- **Targets:** ChEMBL bioactivity, DrugBank targets, DGIdb. → per-drug × protein.
- **Pathways:** Reactome / KEGG via UniProt (target → pathway). → per-drug × pathway.
- **Coarse MoA prior:** WHO ATC level-4 / DrugBank categories (cheap, low-resolution fallback).
- **Approximation (flagged):** structure→target ML predictors only if labelled as approximations with
  their own error budget; never as ground truth.
- **Quarantine:** any pair-level DDI/mechanism assertion → `audit_only/`, usable ONLY for post-hoc
  validation of recovered mechanisms, never as a model/probe input on the cold benchmark.

### 3. Exact evaluation-protocol modifications
1. **Persist everything:** every trained model saves `model_state_dict` + `model_config` + the split id
   + registered forward hooks (drug rep, pair rep, head-input) — the one cheap change that would have
   prevented this phase's Team-I block.
2. **Pre-registered recoverability probe FIRST** (`phase5_75/13_…`): on TRAIN-only strict-cold data,
   measure residual mutual information `MI(shared-mechanism ; observed serious-rare | structure)`,
   indication-controlled. **Decision gate:** null residual MI ⇒ STOP (mechanism unrecoverable, proven);
   positive + biologically coherent ⇒ proceed.
3. **Inductive probe regime:** all representation probes run on **strict drug-disjoint cold** splits
   (unseen drugs), with held-out CV, balanced metrics, and comparison to the model's own head — so
   "decodable" means "generalises", not "memorised".
4. **Mechanism-level metric:** primary = pair→mechanism retrieval (Recall@k / AUPRC vs prevalence);
   serious-rare AUPRC retained as secondary, honest-negative-tolerant.
5. **Coverage reporting:** annotated-core fraction of serious-rare positives; claims restricted to it.

### 4. What new checkpoints must be trained
- **C1 — re-trained strict-cold M3/M8/M9/MB1/MB2 WITH persistence + hooks** (no architecture change;
  same configs as Phase 5/5.5M). Purpose: enable the Team-I representation analysis that is currently
  blocked. *Cheap; should happen regardless of the mechanism question.*
- **C2 — a mechanism-decoding linear/kNN PROBE head** (frozen backbone) once mechanism labels exist —
  diagnostic, not a new model.
- **C3 — (GATED on probe positive) a mechanism-router model** (Phase 5.75 cell O2). Trained only if the
  recoverability probe excludes 0. NOT trained otherwise.

### 5. How success is measured (pre-committed)
| question | success criterion |
|---|---|
| Is mechanism recoverable at all? | residual mechanism MI CI excludes 0, biologically coherent top mechanisms (gate) |
| Does the rep encode mechanism? (A/B/C decidable) | held-out, inductive mechanism-decoding probe ≫ chance AND beyond structure |
| Is the limitation routing vs representation? | inductive probe ≫ head on serious-rare specifically (not on common) |
| Does mechanism routing help? | C3 beats ASL on mechanism-retrieval with paired CI on final holdout; serious-rare AUPRC secondary |

### 6. Minimal implementation roadmap (ordered, cheapest-first)
1. **(days) Persistence patch** to the training harnesses (save state_dict+config+hooks) and re-run
   strict-cold M3…MB2 → unblocks Team I. *No new science; pure reproducibility.*
2. **(weeks) Acquire drug-intrinsic mechanism annotations** (DrugBank/ChEMBL/Reactome/ATC), build the
   leakage-classified drug→enzyme/target/pathway tables; report coverage.
3. **(days) Run the pre-registered MI recoverability probe** on train-only strict-cold. **GATE.**
4. **(if and only if gate passes) Build C3 mechanism-router**, evaluate by mechanism-level retrieval +
   the dev/final discipline from Phase 5.5M.
5. **(any outcome) Report**; a null gate is a publishable information-theoretic negative, not a failure.

### 7. Explicit non-goals / guardrails
No pair-level DDI tables as inputs; no architecture tuning on test splits; no upgrading chemistry
decodability to a mechanism claim; no C3 build absent a positive gate. "Conditional" must not soften
into a green light.

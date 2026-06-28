# Phase 5.75 — Mechanism-Aware Knowledge Routing Framework (Deliverables 2 + multi-source routing)

> No code. Provenance 2026-06-28.

## Replace weight-copying with selective routing
OLD: `Common Head → Rare Head` (global, frequency-keyed weight copy).
NEW:
```
                 drug-pair (drug-intrinsic features only)
                              │
                  ┌───────────▼───────────┐
                  │   MECHANISM ROUTER     │  scores relevance of each candidate mechanism
                  └───────────┬───────────┘
            sparse, selective │ (top-k mechanisms; everything else ignored)
            ┌─────────────────┼─────────────────┐
            ▼                 ▼                 ▼
   ┌───────────────┐  ┌───────────────┐  ┌───────────────┐
   │ MECHANISM     │  │ MECHANISM     │  │ MECHANISM     │   experts share statistical
   │ EXPERT: CYP3A4│  │ EXPERT: hERG  │  │ EXPERT: …     │   strength ACROSS labels that
   └───────┬───────┘  └───────┬───────┘  └───────┬───────┘   share a mechanism
           └──────────────────┼──────────────────┘
                              ▼
                  ┌───────────────────────┐
                  │ CLINICAL OBSERVATION   │  read out labels from the active mechanisms
                  │ HEADS (per organ event)│  (a label is a NOISY observation of a mechanism)
                  └───────────────────────┘
```
**Transfer becomes SELECTIVE, not GLOBAL.** A pair only borrows strength from the mechanisms it is
routed to. A serious-rare label is no longer learned from ~1–2 of its own positives; it is read out
from a **mechanism expert pooled over all labels that share that mechanism** — the only principled way
to beat the per-label sparsity ceiling (arithmetic in `10_…`).

## The routing decision must be MULTI-SOURCE (never one similarity score)
Routing relevance `r(pair → mechanism)` is a **learned function of several drug-intrinsic signals**,
each with a different failure mode. Single-score routing is forbidden (it is what 5.5M was —
structure-only).

### Multi-source routing dependency graph
```
                         ┌────────────────────── routing relevance r(pair→mechanism) ───────────────────────┐
                         │            │            │            │            │            │            │
            chemical-similarity  graph-topology  functional-grp  MECHANISTIC   target      pathway     clinical-phenotype   evidence
            (Morgan/MACCS)       (GINE/WL)       (SMARTS)        (enzyme role) (drug→prot) (prot→path) (organ-group prior)  confidence
            └─ weak proxy ──┘    └─ weak proxy ─┘ └─ weak proxy ─┘ └─ LOAD-BEARING (external, drug-intrinsic) ─┘ └ prior ┘ └ down-weights noisy O ┘
```
| routing source | derivable now? | leakage class | role |
|---|---|---|---|
| chemical similarity (Morgan/MACCS) | yes (5.5M) | safe | weak proxy (already shown insufficient) |
| graph-topology (GINE) | yes | safe | weak proxy (already an ASL input) |
| functional-group (SMARTS) | yes (5.5M) | safe | weak proxy |
| **enzyme substrate/inhibitor/inducer** | **NO — external** | **safe (drug-intrinsic)** | **PK mechanism key (load-bearing)** |
| **drug → target (protein)** | **NO — external** | **safe (drug-intrinsic)** | **PD mechanism key (load-bearing)** |
| **target → pathway** | **NO — external** | **safe (drug-intrinsic)** | **PD mechanism key** |
| clinical-phenotype (organ group) | yes (5.5M) | safe but endpoint-derived | prior only, low weight |
| evidence confidence (PRR/IC) | yes | **full-universe → audit-only** | down-weight noisy O, NOT a routing input on cold |

**Rule:** mechanism routing inputs must be **drug-intrinsic** (properties of a single drug). Pair-level
DDI-mechanism tables are the answer key (`05_…`, `09_…`).

## Why selective routing could (in principle) help where global transfer did not
Global/frequency transfer moved a generic trunk to every rare head → no biological selectivity, and on
strict cold the rare heads still had ~1–2 positives. Mechanism routing instead makes a serious-rare
label **inherit an expert estimated from thousands of same-mechanism positives**, conditioned on the
pair actually being routed there. The benefit is *statistical strength sharing along a biologically
valid axis* — contingent on that axis carrying signal (the recoverability probe decides this).

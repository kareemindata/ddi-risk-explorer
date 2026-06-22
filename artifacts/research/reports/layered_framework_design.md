# Layered DDI / Adverse-Event Prediction Framework — Design

## The contribution (what this is, in one sentence)

> A **frequency- and severity-aware layered** DDI / adverse-event prediction framework that
> decomposes a massively imbalanced label space into clinically meaningful prediction layers,
> transfers signal from common labels to sparse rare / serious-rare labels, and evaluates each layer
> with **imbalance-aware metrics** rather than inflated global AUROC.

It is **not** "get a high AUROC." Global AUROC is high precisely because ~99% of the
(pair × label) cells are easy negatives; the single common layer alone holds **98.9% of all positive
examples** (`label_layer_counts.md`). A single head over that space optimises the common labels and
lets the rare, clinically critical ones collapse. The layered framework refuses that.

## Why a single head is not enough

| | single head (baseline) | layered framework |
|---|---|---|
| label space | one giant imbalanced head | 4 layers, each scored against itself |
| optimisation | common labels dominate the loss | per-layer loss + per-layer weight; common cannot dominate |
| the tail | hidden behind a macro/AUROC average | rare & serious-rare are independently trained **and** evaluated |
| seriousness | ignored | a dedicated **serious_rare** layer (rarity ∧ clinical seriousness) |

## The four layers

| Layer | Name | Definition | Role |
|---|---|---|---|
| 1 | **common** | train frequency ≥ 200 | learns the strongest **shared representation** |
| 2 | **mid** | 50 ≤ freq < 200 | benefits from the common-layer representation / transfer |
| 3 | **rare** | freq < 50 and **not** serious | low-frequency labels that ordinary global training collapses |
| 4 | **serious_rare** | rare/extreme/absent **and** clinically serious | least frequent but clinically most important — its own head, loss, evaluation |

**Layer 4 is not frequency-only.** A label is serious_rare if it is at the rare end **and** serious —
by severity metadata (severity ∈ {serious, severe, fatal}) or by a configurable serious-label
list / taxonomy placeholder (`stratification.serious_labels`). A *frequent* serious label stays in
`common` (it has ample signal); the override only pulls serious labels out of the sparse tail. See
[label_stratification_method.md](label_stratification_method.md).

## Architecture — shared representation, parallel heads (NOT a cascade)

`LayeredMultiModalModel` (in `research/multimodal.py`):

```
no-drop multi-modal drug rep  (graph + id + name + category + missing-modality flags)
        │  (every drug kept; graph slot zeroed+flagged when absent — no drug dropped)
        ▼
pair feature  [r1, r2, |r1−r2|, r1·r2]      ← ONE shared representation
        ├──────────────┬──────────────┬─────────────────┐
   common_head      mid_head        rare_head      serious_rare_head     ← PARALLEL heads
   (4,684 lbls)    (1,967)          (4,879)        (1,195)
```

- **Parallel, not cascade.** Every head reads the *same* shared pair representation simultaneously
  (decoupling, Kang et al. 2020). Layer-1 predictions do **not** decide layer-3/4 predictions, so
  common-label bias cannot be amplified down a chain.
- **Each head outputs only its layer's labels**; at inference the per-head logits are scattered back
  into the full label matrix — no label hidden, no pair dropped (no-drop preserved).
- **Transfer / shared prior (optional).** `warm_start_from_common()` copies the trained common-head
  **trunk** into the rarer heads; each head's **final classifier stays fresh + zero-bias**, so the
  common-label frequency bias cannot leak into rare predictions — only the useful representation
  transfers. The rare and serious_rare heads remain **independently trainable and evaluated**.

## Loss — per layer, common cannot dominate

Each layer has its own loss **type** and **weight** (`configs/layered_ddi.yaml`):

```yaml
loss:
  common:       { type: asl,   weight: 1.0 }
  mid:          { type: asl,   weight: 1.5 }
  rare:         { type: focal, weight: 2.0 }
  serious_rare: { type: focal, weight: 3.0 }
```

Total loss = Σ_layer (weight · layer_loss). Types: bce / weighted_bce / focal / asl / db. Up-weighting
the rare layers stops the 98.9%-of-positives common layer from swamping the gradient.

## Evaluation — per layer, imbalance-aware, AUROC secondary

Per layer (`research/layered_eval.py`): **micro-AP, macro-AP, Recall@K, Precision@K,
recall@fixed-precision, n_labels, n_positives, coverage**; micro/macro AUROC reported **only as
secondary context**. Reported separately for the **warm (random)** and **cold (unseen-drug)** splits.

## The target gate (honest by construction)

Targets: **≥ 0.80 per layer (cold)**, **≥ 0.96 per layer (warm)** — checked with an **AP-based**
metric (`micro_ap` by default, or a transparent `layer_success_score` = harmonic mean of micro-AP
and Recall@K, which **never hides the raw AP**). **AUROC can never satisfy the gate** — the gate
function raises if asked to use it. Results are mean ± std across seeds; weak/failed layers are
reported with their gap to target, never hidden, never seed-cherry-picked.

See [metrics_targets_reality.md](metrics_targets_reality.md) for the honest expectation: on AP, the
common (and warm) layers can approach the bars, but the **cold-split rare / serious_rare layers are
very unlikely to reach 0.80** — that is a property of the problem, reported plainly, not tuned away.

## Files

- `research/label_layers.py` — stratification → `label_layers.csv`, `label_layer_summary.json`, `label_layer_counts.md`
- `research/multimodal.py` — `LayeredMultiModalModel`
- `research/layered_eval.py` — per-layer metrics, `layer_success_score`, `target_gate`
- `scripts/run_layered_experiment.py` — arms A–F, warm+cold, multi-seed
- `configs/layered_ddi.yaml` — stratification + per-layer loss + targets + arms

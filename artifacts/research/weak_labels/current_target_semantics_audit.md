# Current Target-Matrix Semantics Audit — Phase 3 / Gate B

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · from code reads
> (`run_layered_experiment.py`, `losses.py`, `run_rq5_fulldata_experiments.py`) + the target matrix
> `rq5_full_labels.npz`. No training.

## Where the target matrix is constructed / loaded

- Materialised to `artifacts/research/rq5/rq5_full_labels.npz` (sparse), loaded at
  `run_layered_experiment.py:52`: `Y = sp.load_npz(...).tocsr(); Y.data = np.ones_like(Y.data)`
  → **binarised observed co-reports**. Shape **(211,989 pairs x 12,725 labels)**, nnz **42,919,390**.

## Where missing labels become zeros

- The matrix is **sparse**; absent (pair, label) entries are **implicit zeros** (none stored
  explicitly — verified: 0 stored zeros). **Density = 0.0159**, i.e. **98.41% of all entries are
  UNOBSERVED** and materialise as 0 when a dense batch row is formed (`Y[j].toarray()`).

## Where losses treat zeros as negatives

All five losses consume the dense 0/1 target and treat **every 0 as a negative / complement**:
- `BCELoss` — `bce_with_logits(logits, targets)` (`losses.py:37`): 0 ⇒ negative.
- `WeightedBCELoss` — `pos_weight = neg/pos` (`:50-55`): up-weights positives, 0 ⇒ negative.
- `FocalLoss` — `(1 - targets)` negative term (`:71-72`).
- `AsymmetricLoss` — decoupled pos/neg focusing + `clip` shift on confident negatives (`:79-84`):
  down-weights *easy* negatives but still **treats unobserved as negatives**.
- `DistributionBalancedLoss` — negative-tolerant re-weighting, same 0-as-negative premise.

→ Training optimises "unobserved = 0 = negative". ASL/DB merely soften it; none model unobserved as
*unlabelled*.

## Where metrics compare predictions against zeros

- AP / AUROC (`run_rq5_fulldata_experiments.py`, `metrics.py`) score each label's predictions against
  the 0/1 column — i.e. against **observed positives vs all-unobserved-as-negative**. AUPRC therefore
  measures retrieval of **observed co-reports**, not true clinical events.

## Do any confirmed negatives exist?

**No.** There is **no curated/confirmed-negative set** anywhere in the modeled matrix. Every 0 is an
*unobserved* entry. (The only negative-ish curated data is the small Phase-2.5/gold candidate pool's
"hard negatives/unsupported" set — separate, ~200 items, not part of training Y.)

## Distinguished entry classes (current state)

| class | count / fraction | how it is treated now |
|---|---|---|
| observed positives (O=1) | 42,919,390 (1.59%) | positives |
| unobserved entries (O=0) | ~98.41% | **treated as negatives** by all losses + metrics |
| sampled-unlabelled | 0 | not used (no PU/sampled-negative path yet) |
| confirmed negatives | 0 | none exist |

## Conclusion

The pipeline currently makes the **unobserved = negative** assumption end-to-end. That is standard
multi-label practice but is **scientifically a weak-label / positive-unlabelled (PU) setting**: O=0
does not mean Y\*=0 (no adverse event). The observation-model framing (`observation_model.md`) and the
sensitivity modes (`loss_sensitivity_plan.md`) are the prepared corrections; the metric language guard
(`metric_language_guard.md`) constrains how results may be described.

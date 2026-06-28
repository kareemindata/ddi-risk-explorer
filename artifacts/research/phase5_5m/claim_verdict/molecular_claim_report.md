# Molecular Claim Verdict (Phase 5.5M-H) — predeclared rule applied

> Provenance 2026-06-28 · scripts/phase5_5m_evaluate.py · FINAL holdout seeds 2024/4096/8192 (run once,
> never used for selection). Observed-signal ranking; not clinical.

## Verdict: C — UNSUPPORTED by current implementation

The original molecular-knowledge-transfer claim is **NOT supported** under strict drug-disjoint cold:

1. **MB2 (molecular-ANCHOR transfer — the real test) adds exactly nothing over MB1** (INCLUDES_0_UNRESOLVED; the
   per-label transfer gate learned ~0). The structure-grounded *transfer* mechanism does not work.
2. **MB1 (explicit molecular pair features) does NOT beat ASL on the held-out splits**
   (MB1-M3 serious-rare INCLUDES_0_UNRESOLVED: -0.00046
   [CI includes 0, mean negative]). The small +0.00018 dev effect **did not replicate** -> it was noise;
   the dev/final protocol caught it.
3. **Neither beats the failed M9** in a way that matters (MB1-M9 INCLUDES_0_UNRESOLVED); all of M3/MB1/MB2/M9
   sit in the same serious-rare band.

## What this means (honest, NOT project failure)
- The M9 negative (frequency transfer) **and** the MB negative (molecular feature/anchor transfer)
  together show: **the serious-rare bottleneck under strict drug-disjoint cold is label SPARSITY (an
  information ceiling: ~1-2 train positives per serious-rare label, ~7-8/478 rankable), not the
  transfer mechanism or the feature set.** Plain ASL (already GINE-aware) is as good as anything tried.
- The original claim is **unsupported by current data/implementation** — it is not falsified in
  principle, but no transfer (frequency or molecular) rescues serious-rare here. Honest scope:
  - **Supported:** the strict drug-disjoint no-drop benchmark; the honest negatives; clean cold
    generalization (ID-independent).
  - **Unsupported:** any common->serious-rare knowledge transfer (frequency OR molecular) improving
    serious-rare ranking under strict cold.
- **Forbidden** (unchanged): clinical detector, causal prediction, calibrated probability, "drugs form
  new harmful chemical bonds in vivo."

## Scope of any chemistry statement
Molecular features apply only to graph-valid small molecules (1,499 drugs / both-graph pairs); non-graph
products are retained via non-structural modalities and never faked. The verdict holds on the
full no-drop universe and (by construction, since mol features are zeroed for non-graph) the
small-molecule subset.

## What could still test the claim (future, not this phase)
More data (additional FAERS/TWOSIDES releases; temporal split); mechanistic features (CYP/transporter/
target) from external curated sources; an expert-adjudicated serious-rare gold set. None available now.

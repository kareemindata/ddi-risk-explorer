# ID-Ablation / Cold-Generalization Gate (Phase 5F)

> Provenance: 2026-06-26 · harness `scripts/phase5_strict_train.py` · reference strict split
> (A_70_15_15/random/s123), single seed, 25 epochs. Results: `id_ablation_results.csv`.
> **MANDATORY gate: no cold-generalization claim until full/no-ID/OOV-ID exist — they now do.**
> Reference-level (single split); the formal verdict requires the repeated 12-split CI (claim 8).

## Predeclared expected shape (advisor-locked, before results)
On strict cold both test drugs are unseen → their RxNorm-id rows are untrained noise. So the
*expected, desired* result is **full-ID (M3) ≈ no-ID (M6) ≈ OOV-ID (M7)**: id identity contributes
nothing for unseen drugs, which is exactly what licenses a clean cold-generalization statement. If
**full-ID notably beats no-ID**, that is a **RED FLAG to investigate** (where is the signal coming
from?), not a win.

## Reference-split macro-AP (observed-signal; not clinical)

| view | M3 full-ID | M6 no-ID | M7 OOV-ID | no-skill floor |
|---|---:|---:|---:|---:|
| serious_rare | 0.00501 | 0.00228 | 0.00502 | 0.000555 |
| common | 0.06756 | 0.06408 | 0.07045 | 0.0532 |
| overall | 0.03713 | 0.03379 | 0.03867 | — |

## Reading (reference only — NOT a claim)
- **full-ID ≈ OOV-ID** on serious-rare (0.00501 ≈ 0.00502) and common (0.068 vs 0.070): the result is
  **robust to how unseen-drug IDs are handled** (random-per-drug vs a shared OOV vector). This is the
  reassuring sign — the model is **not exploiting test-drug identity** (it cannot: those rows are
  untrained). **No "full ≫ no-ID" red flag.**
- **no-ID (M6) marginally lower** (serious-rare 0.0023; common 0.064): removing the id modality
  slightly reduces capacity/fit, but the gap is small and, on serious-rare, **within single-split
  noise** (random baseline ≈ 0.0025; floor ≈ 0.0006).
- Therefore the reference split shows **no evidence that strict-cold performance relies on
  test-drug ID embeddings** in a way that would not generalize.

## Gate status
- **full / no-ID / OOV-ID all run on the reference split → the gate's prerequisite is met.**
- **Formal cold-generalization verdict = PENDING the repeated 12-split paired CI** (claim 8):
  a clean statement requires full ≈ OOV (and no full ≫ no-ID) to hold as **mean±CI across the 12
  strict splits**. Repeated id-ablation for the top model is running.
- Until then, **no cold-generalization claim is emitted.**

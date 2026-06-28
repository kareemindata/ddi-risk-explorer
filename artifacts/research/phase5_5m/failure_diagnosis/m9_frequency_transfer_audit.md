# M9 Frequency-Transfer Audit (Phase 5.5M-A)

> Provenance 2026-06-28 · code read of `research/multimodal.py` (LayeredMultiModalModel,
> warm_start_from_common, warm_start_band) + Phase-5 results. M9 stays the **failed frequency-layer
> transfer baseline** — this result remains visible; it is not hidden.

## What M9 actually transferred
`LayeredMultiModalModel.warm_start_from_common()` → `warm_start_band("common", t)` for
t ∈ {mid, rare, serious_rare}: it **copies the common head's TRUNK weights** (all layers except the
final classifier) into each rarer head, then leaves the final classifier fresh + zero-biased
(bias-leak guard). The heads are **grouped purely by FREQUENCY band**.

| question | answer |
|---|---|
| Was transfer based on frequency only? | **YES** — the source is the common head, the same for ALL rare/serious-rare labels regardless of mechanism or chemistry. |
| Did it use molecular substructures / bond patterns? | **NO** in the transfer. (The frozen GINE graph is an *input modality* to the shared encoder — already available to plain ASL — but the head-transfer never uses molecular similarity.) |
| Medically-related label anchors? | **NO.** |
| Label-mechanism grouping? | **NO.** |
| Pairwise molecular interaction features? | **NO** beyond the generic `[r1,r2,|r1-r2|,r1*r2]` pair rep. |
| Did it collapse to / underperform ASL? | On serious-rare ≈ ASL (M9-M3 CI includes 0); on **common micro-AP it is WORSE than ASL by -0.063 [-0.072,-0.055]** — the frequency-decoupled heads (with -1e4 fill) damage the pooled frequent signal. |

## Conclusion
M9 transferred a **generic trunk grouped by frequency**, not knowledge grounded in molecular structure
or label mechanism. Its failure (M9−M3 serious-rare CI includes 0; common micro-AP significantly
negative) falsifies *frequency-layer trunk transfer* — **not** the original molecular-knowledge-transfer
claim, which it never tested. (See `m9_vs_molecular_claim_gap.md`.)

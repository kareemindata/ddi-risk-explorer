# Molecular Rescue Architectures (Phase 5.5M-F)

> Provenance 2026-06-28 · scripts/phase5_5m_rescue.py. Every rescue model uses molecular/bond
> knowledge or molecularly-justified anchors; none is a renamed M9; each is compared to ASL (M3) and
> the failed M9 on the **same** strict splits.

## MB1 — molecular-feature-augmented ranker
Existing GINE-aware drug encoder → pair representation `[r1, r2, |r1−r2|, r1·r2]` (512), **concatenated
with explicit molecular PAIR features** before the head:
- **Tanimoto similarity** of the two drugs' Morgan/ECFP4 fingerprints,
- **|descriptor difference|** and **descriptor product** (17 physicochemical descriptors),
- **functional-group co-occurrence** (20 SMARTS flags, AND of the two drugs),
- has-molecule-pair flag.
ASL loss. *Advisor caveat: this is closest to what ASL already does (GINE is already an input), so it
is the weaker test — "more features", not transfer.*

## MB2 — chemical-anchor transfer (the real test)
MB1 base, plus a **serious-rare anchor-transfer** head: for each serious-rare label *j*, its logit is
refined by the base model's logits for *j*'s **top-3 molecularly-similar same-organ-group common/mid
source labels** (from `serious_rare_molecular_anchor_map.csv`), through a **per-label learned gate**
(initialized 0):
```
refined_logit[:, j] = base_logit[:, j] + gate[j] * mean_k base_logit[:, anchor(j, k)]
```
This transfers common-label knowledge to serious-rare **only along molecular + organ-system anchors**
— label-specific and mechanism-gated, the opposite of M9's global frequency-band trunk copy. Bias-leak
safe (gate starts at 0; no common bias copied into the serious-rare classifier).

## MB6 — small-molecule subset scope
Not a separate model: the **evaluation scope** for the molecular claim is the graph-valid
small-molecule pair subset (cleanest for bond-aware claims); the full no-drop universe is reported
separately (non-graph products via non-structural modalities, never faked).

## Deferred (no fishing — advisor)
MB3 (label-group prototype), MB4 (cross-attention), MB5 (GNN+FP hybrid) are built **only if MB2 shows
life on dev**. A clean negative after honestly attempting MB1+MB2 is a complete result (verdict C).

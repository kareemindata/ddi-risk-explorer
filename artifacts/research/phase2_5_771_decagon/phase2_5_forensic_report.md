# Phase 2.5 Forensic Report — "771 vs Decagon Benchmark Denominator"

> Provenance: 2026-06-26 · branch `refactor/risk-stratified-progressive-transfer` · commit derived
> at runtime · scripts `phase2_5_771_decagon.py` (+ source reads of `run_benchmark_protocol.py`,
> `run_rq5_fulldata_experiments.py`). Evidence-gathering only — **no training, no paper edit, no
> artifact deleted/overwritten, no silent correction.** Every claim proven from code + committed data.

## 1. Executive summary

- **What is 771?** `771` = **`serious_rare_test_evaluable`** — the number of serious-rare labels
  (frequency band ∈ {rare, extreme} **AND** severity ∈ {serious, severe, fatal} **AND** ≥1 test
  positive) on the **cold** split under **natural imbalance**. Answer **(A)**.
- **What is the Decagon benchmark label count?** **964** (the top‑964 most frequent labels;
  "Decagon‑matched") or **3,472** (freq ≥ 500; "Decagon‑style") — selected by **train frequency**,
  evaluated **warm/transductive** with **balanced 1:1** negatives.
- **Relationship?** **They are completely DISJOINT** — `771 ∩ 964 = 0` (Jaccard 0.0). They sit at
  opposite ends of the frequency axis. 771 is **not** the Decagon denominator, **not** an
  intersection, **not** a benchmark artifact.

## 2. Evidence table

| denominator | value | source (script / artifact) | selection rule | status |
|---|---:|---|---|---|
| serious_rare_test_evaluable | **771** | `run_rq5_fulldata_experiments.py:158,170` → `rq5_full_label_coverage.csv`; reproduced in `layers/layer_index.csv` | band∈{rare,extreme} ∧ severity serious/severe/fatal ∧ test‑pos (cold) | **active** |
| Decagon‑matched | **964** | `run_benchmark_protocol.py:118` → `benchmark_protocol_result.json` | `argsort(-train_freq)[:964]`, balanced 1:1, warm | active |
| Decagon‑style | **3,472** | `run_benchmark_protocol.py:117` | `train_freq ≥ 500`, balanced 1:1, warm | active |
| threshold‑200 frequent (=common) | 4,684 | `band_index.band` | train_freq ≥ 200 | active |
| canonical serious_rare total | 1,098 | `layers/layer_index.csv` | rare/extreme ∧ serious (absent excluded) | active (Phase 2) |
| old 4‑stratum serious_rare | 1,195 | `label_layers.py` → `label_layer_summary.json` | rare/extreme/**absent** ∧ serious | active but **broader**; NOT 771's lineage |

## 3. Code trace

**serious‑rare 771** — `scripts/run_rq5_fulldata_experiments.py`:
```
n_test_pos = Yte.sum(0)                                                   # line 157
sr = (severity in {serious,severe,fatal}) AND (band in {rare,extreme})    # line 158  (absent EXCLUDED)
serious_rare_evaluated = sum( (AP not NaN) AND sr )                       # line 170  -> 771
n_absent_serious  (the 97 absent-serious) counted SEPARATELY              # line 228-229, 309
```
No Decagon/benchmark code touches this path. The canonical `layer_index.is_serious_rare_test_evaluable`
re‑derives the identical 771.

**Decagon benchmark** — `scripts/run_benchmark_protocol.py`:
```
tf = band_index["train_freq"]                  # line 68  (TRAIN frequency)
top964   = np.argsort(-tf)[:964]               # line 118 -> Decagon-matched  (964)
freq_cols = np.where(tf >= 500)[0]             # line 117 -> Decagon-style    (3,472)
make_splits(cold, "warm"); score warm-test     # line 67  (transductive)
balanced_eval(... n = min(len(pos), len(neg))) # line 44  (1:1 balanced)
```

## 4. Label-set overlap results (proof)

| comparison | A | B | A∩B | Jaccard | reading |
|---|---:|---:|---:|---:|---|
| **771 vs Decagon‑964** | 771 | 964 | **0** | 0.0 | disjoint |
| **771 vs Decagon‑3472** | 771 | 3,472 | **0** | 0.0 | disjoint |
| **771 vs threshold‑200** | 771 | 4,684 | **0** | 0.0 | disjoint (rare/extreme vs ≥200) |
| Decagon‑964 vs threshold‑200 | 964 | 4,684 | 964 | 0.206 | 964 ⊂ frequent |
| Decagon‑964 vs common | 964 | 4,684 | 964 | 0.206 | 964 ⊂ common |

The serious‑rare tail and the benchmark frequent set **cannot** overlap: a label with train_freq<50
(rare/extreme) cannot also be among the top‑964 / freq≥500 most frequent. Verified empirically = 0.

## 5. Figures

- `fig_labelset_counts.png` — bar chart of the six label‑set sizes (771 / 964 / 3,472 / 4,684 /
  1,098 / 1,195). Proves 771 is the smallest, tail‑end set.
- `fig_overlap_summary.png` — stacked "A‑only / intersection / B‑only" bars for the three key pairs;
  the intersection segment is **zero** for 771‑vs‑964 and 771‑vs‑threshold‑200.

## 6. Paper-risk assessment

- **On the 771‑vs‑Decagon question specifically, the manuscript is CORRECT and unambiguous.**
  `paper_ieee_dont_drop_the_tail.md` uses 771 only in §III / §VI‑A (serious‑rare evaluable) and 964
  only in §II / §VI‑H (Decagon‑matched). They are never conflated; no sentence equates them.
- **The occurrence scan found ZERO project lines** (excluding this audit's own files) that associate
  `771` with Decagon/benchmark/964/963.
- **Distinct, already‑logged risk (NOT this question):** the same paper mixes *layer schemes*
  (Fig. 2 uses 4‑stratum counts incl. 1,195; §III uses the 5‑band scheme; Fig. 7 plots 5 bands).
  That is the `1,195 vs 1,098` framing issue from Phase 2 — handled by the canonical schema, deferred
  to Phase 8. It is **not** a 771/Decagon confusion.
- **Phase‑8 wording recommendation:** keep "771 serious‑rare evaluable" and "964 frequent labels
  (Decagon‑matched)" in separate, clearly‑labelled sentences; add one clarifying footnote — *"The
  serious‑rare evaluation set (771) and the frequent‑label benchmark set (964) are disjoint by
  construction (opposite ends of the frequency distribution); the matched‑protocol comparison
  concerns only the frequent slice."*

## 7. Hardest-reviewer interpretation

- **771 is not Decagon's count** → the attack vector is *reader confusion*, not error: a skim reader
  could see "771" and "964" and wonder if the tail result feeds the benchmark. Mitigation = the
  disjointness footnote above. There is **no denominator‑mixing error** on this axis.
- **Canonical vs stale:** `run_rq5_fulldata_experiments.py` (rule band∈{rare,extreme}) is the
  **active** serious‑rare evaluator and is consistent with the Phase‑2 canonical (absent excluded).
  `label_layers.py` serious_rare=1,195 (includes absent) is a **separate, broader** definition used
  only by `label_layer_summary.json`; not stale, but it must not be cited as the evaluation
  denominator. The genuine residual risk is the **layer‑scheme mix in the paper figures** (Phase 8),
  not the 771/Decagon pairing.
- **Inconclusive?** No. All acceptance criteria are provable from committed code + data.

## 8. Gate verdict

**PASS.** (1) every 771 occurrence indexed; (2) benchmark label set traced from executable code;
(3) 771 set traced from executable code; (4) overlap computed (= 0); (5) report states 771 is **not**
the Decagon denominator; (6) report identifies the paper does **not** mix these two (a *separate*
layer‑scheme mix is logged for Phase 8); (7) no Phase 3 work started.

**Phase 3 is permitted** after this clarification — pending the user's explicit go‑ahead (the user
said "Phase 2.5 only").

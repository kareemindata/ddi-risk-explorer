# Strict Cold Split — Integrity Proof (Phase 3.5)

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · script
> `scripts/phase3_5_build_strict_cold_split.py` · verified by `tests/test_phase3_5_strict_cold_split.py`.
> Reference materialization: **A_70_15_15 · label_blind_random · seed 123** (see feasibility report —
> the single split is for wiring; the benchmark is the repeated gate-passing set).

## Drug-disjointness (the whole point)

| overlap | drugs | status |
|---|---:|:--:|
| train ∩ test | **0** | PASS |
| train ∩ valid | **0** | PASS |
| valid ∩ test | **0** | PASS |

Drug partition: **train 1,341 · valid 287 · test 288** (sum 1,916; every drug in exactly one
partition). Contrast the old semi-cold split: train∩test drug overlap = **1,217**.

## Pair-disjointness + duplicate/reversed safety

| check | value | status |
|---|---:|:--:|
| canonical pair overlap train/test | 0 | PASS |
| canonical pair overlap train/valid | 0 | PASS |
| canonical pair overlap valid/test | 0 | PASS |
| reversed-pair leakage | 0 (impossible: cross-partition pairs are withheld) | PASS |
| duplicate / self pairs | 0 / 0 | PASS |
| train pairs use ONLY train drugs | True | PASS |

## Cross-partition handling (no silent insertion)

Every pair whose two drugs fall in **different** partitions is assigned to
`cross_partition_withheld` and **never** used as train/valid/test:
**95,981 pairs (45.28%)** withheld; **54.72%** retained
(train 107,246 / valid 4,323 / test 4,439). This is the price of strict disjointness and is
**counted, not hidden**.

## Why disjointness is guaranteed by construction

A pair enters split `s` only if **both** drugs are partitioned to `s`. Since drug partitions are
disjoint, no drug (hence no canonical pair, hence no reversed pair) can appear in two splits. The
empirical checks above confirm the construction.

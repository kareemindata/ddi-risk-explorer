# Occurrence Index — 771 / Decagon / benchmark terms

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit 1616634 · script `scripts/phase2_5_771_decagon.py` · proven from code+data.

Scanned `scripts, src, tests, paper, docs, configs, reports, orchestration` (+ README, coverage,
label_layer_summary); **excluded this audit's own `phase2_5*` files**. Total matched lines:
**1246** across 114 files.

By reference (rows = refers_to, cols = file kind):
```
kind               code  orchestration  paper  report/artifact
refers_to                                                     
decagon/benchmark    78             11     39               86
other                 3              1      0                1
serious_rare        540             47    128              312
```

**Key finding:** every in-project line containing `771` refers to the **serious-rare** context
(`Serious-Rare Evaluated`, the arms-table serious-rare column, `serious_rare_test_evaluable`,
"771 such labels are evaluable"). **0** project lines associate `771` with
Decagon/benchmark/964/963 (the 19 self-references in the audit script are excluded). Full index:
`occurrence_index.csv`.

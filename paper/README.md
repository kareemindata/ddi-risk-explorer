# Conference paper — DDI Risk Explorer

IEEE conference paper (IEEEtran, conference mode) for the DDI Risk Explorer
project. Every number, table, and figure is grounded in the repository's
real artifacts — no figure or metric is synthetic.

## Files

| File | Purpose |
|---|---|
| `ddi_gnn_paper.tex` | Paper source (IEEEtran conference). |
| `references.bib` | Bibliography. |
| `ddi_gnn_paper.docx` | Editable Word version (generated from the `.tex`). |
| `build_docx.py` | Regenerates the `.docx` from the `.tex` (uses pandoc). |
| `ieee.csl` | IEEE citation style — used by pandoc to produce numbered refs. |

## Where the numbers come from

| Paper element | Source artifact |
|---|---|
| Warm-split metrics (96.39 / 99.69 / 93.20) | `artifacts/metrics/results_warm.json`, `v1_summary.json` |
| Cold-drug metrics (64.14 / 84.14 / 46.69)  | `artifacts/metrics/results_cold.json`, `v1_summary.json` |
| Majority baseline (31.72 %)                | `artifacts/metrics/results_warm.json` → `baseline` |
| TwoSides sweep (AUROC / AP per threshold)  | `artifacts/metrics/twosides_sweep.json` |
| Architecture, hyperparameters, param counts | `src/ddi_risk_explorer/models/`, top-level `README.md` |
| All 9 figures | `artifacts/figures/*.png` |

The `.tex` reads figures directly from `../artifacts/figures/` via
`\graphicspath`.

## Build the PDF (primary submission format)

The cleanest path is **[Overleaf](https://overleaf.com)** — upload
`ddi_gnn_paper.tex` + `references.bib` (and `../artifacts/figures/` along
with them); IEEEtran is built in. Or compile locally:

```bash
pdflatex ddi_gnn_paper
bibtex   ddi_gnn_paper
pdflatex ddi_gnn_paper
pdflatex ddi_gnn_paper
```

## Build the Word file

`ddi_gnn_paper.docx` is already generated. To rebuild after editing the
`.tex`:

```bash
PANDOC=/path/to/pandoc python build_docx.py
```

`build_docx.py` makes a Word-friendly copy of the `.tex` (TikZ diagram →
plain table; `\multicolumn`-spanned feature table → uniform table — both
features pandoc cannot otherwise render), then runs pandoc with the IEEE
citation style.

### Known imperfections of the Word version

- Two-column IEEE layout is lost (single column).
- Figure / table cross-references render as `[1]`, `[2]`, ... rather than
  "Fig. 1", "Table I" — pandoc cannot resolve LaTeX `\ref` numbering
  cleanly into Word fields. Easy to fix in Word with Insert → Cross-
  reference.
- Author block formatting is plain (the `\IEEEauthorblockN` macros don't
  exist in Word).

These don't affect content — only layout. The Word file is for
**editing**; the PDF (from LaTeX) is for **submission**.

## Before submission

- **Confirm the author list and affiliations** — see the `DECISION
  REQUIRED` comment at the top of `ddi_gnn_paper.tex`.
- Add the target conference name and the IEEE copyright notice.
- This is the **conference-tier** paper. A journal extension additionally
  needs: multi-seed runs with confidence intervals, reproduced SOTA
  baselines (SSI-DDI / MHCADDI / DeepDDI under one pipeline), ablations,
  and calibration analysis. Those require new experiment runs — see the
  paper's Future Work section.

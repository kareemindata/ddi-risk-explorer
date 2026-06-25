# Compiling the IEEE paper PDF

`paper_ieee.tex` is a complete IEEEtran two-column manuscript.

## Easiest: Overleaf (no install)
1. Go to overleaf.com -> New Project -> Blank Project.
2. Replace `main.tex` with the contents of `paper_ieee.tex` (or upload the file).
3. Compiler is `pdfLaTeX` (default). Click **Recompile** -> two-column PDF.
   IEEEtran.cls and all packages are bundled by Overleaf.

## Local: with a TeX distribution (MiKTeX / TeX Live)
```
pdflatex paper_ieee.tex
pdflatex paper_ieee.tex   # twice for refs/labels
```

## Notes
- Generated from `paper_ieee_dont_drop_the_tail.md` by `scripts/build_ieee_tex.py` (re-run after editing the markdown).
- Figures are not auto-embedded (the markdown does not place them). To add the rendered figures, drop e.g. `\begin{figure}\includegraphics[width=\columnwidth]{figures/fig3_multiseed_forest.png}\caption{...}\end{figure}` where appropriate.
- Wide results tables use `table*` (span both columns) with `\resizebox` to fit.
- This file was generated without a local LaTeX engine; if a package is missing on your system, Overleaf will still compile it.

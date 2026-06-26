# IEEE paper - PDF and sources

## The PDF (deliverable)
**`paper_ieee.pdf`** - two-column IEEE-style manuscript ("Keep the Fatal Few"), with seven
embedded figures (Fig. 1 delete-vs-no-drop; Fig. 2 the four frequency layers; Fig. 3
cold-vs-warm split; Fig. 4 the architecture; Fig. 5 the GINE encoder; Fig. 6 GNN message
passing across layers; Fig. 7 the central multi-seed forest plot). Open it directly; nothing
else is needed to read it.

How it is produced (no LaTeX engine is installed on this machine):
```
python scripts/render_paper_diagrams.py   # the two illustration figures
python scripts/build_ieee_html.py         # markdown -> paper_ieee.html (IEEE two-column CSS, figures embedded)
chrome --headless=new --disable-gpu --no-pdf-header-footer \
       --print-to-pdf="paper_ieee.pdf" "file:///.../paper_ieee.html"
```

## Want the exact IEEEtran (LaTeX) PDF instead?
`paper_ieee.tex` is a complete IEEEtran two-column source (from `scripts/build_ieee_tex.py`),
including the two figures via `\includegraphics{figures/fig_paper_*.png}`. It needs a LaTeX
engine, which is **not installed here**:
1. overleaf.com -> New Project -> Blank Project.
2. Upload `paper_ieee.tex` **and** the `figures/fig_paper_layers.png` / `fig_paper_arch.png`
   (keep the `figures/` folder path); compiler = pdfLaTeX; **Recompile**.
   (Local alternative: MiKTeX/TeX Live -> `pdflatex paper_ieee.tex` twice.)

## Files
- `paper_ieee.pdf`  - the compiled two-column PDF (Chrome print engine), figures embedded.
- `paper_ieee.html` - IEEE-styled two-column HTML (intermediate; viewable in a browser).
- `paper_ieee.tex`  - IEEEtran LaTeX source for the exact IEEE-class PDF (Overleaf).
- `figures/fig_paper_layers.png`, `figures/fig_paper_arch.png` - the two illustration figures.
- `scripts/render_paper_diagrams.py`, `scripts/build_ieee_html.py`, `scripts/build_ieee_tex.py` - generators.

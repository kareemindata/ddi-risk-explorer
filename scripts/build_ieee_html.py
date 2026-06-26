#!/usr/bin/env python
"""Render the IEEE paper markdown as a self-contained two-column IEEE-styled HTML,
then (separately) Chrome headless prints it to PDF. UTF-8 throughout, so unicode
math (>=, x, gamma, Delta) is kept as-is. Output: artifacts/research/reports/paper_ieee.html
"""
from __future__ import annotations
import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "research" / "reports" / "paper_ieee_dont_drop_the_tail.md"
OUT = ROOT / "artifacts" / "research" / "reports" / "paper_ieee.html"
FIGDIR = ROOT / "artifacts" / "research" / "reports" / "figures"


def figure(png: str, num: int, caption: str, wide: bool = True) -> str:
    b64 = base64.b64encode((FIGDIR / png).read_bytes()).decode()
    cls = "figwrap wide" if wide else "figwrap"
    return (f'<figure class="{cls}"><img src="data:image/png;base64,{b64}"/>'
            f'<figcaption><strong>Fig. {num}.</strong> {caption}</figcaption></figure>')

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text: str) -> str:
    hold: list[str] = []

    def keep(x: str) -> str:
        hold.append(x); return f"\x00{len(hold)-1}\x00"

    text = re.sub(r"`([^`]+)`", lambda m: keep("<code>" + esc(m.group(1)) + "</code>"), text)
    text = re.sub(r"https?://[^\s)]+", lambda m: keep('<a href="%s">%s</a>' % (m.group(0), m.group(0))), text)
    text = esc(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)
    for i, x in enumerate(hold):
        text = text.replace(f"\x00{i}\x00", x)
    return text


def cells(row: str):
    return [c.strip() for c in row.strip().strip("|").split("|")]


def table(header, sep, rows, num, caption):
    aln = []
    for c in cells(sep):
        c = c.strip()
        aln.append("right" if c.endswith(":") and not c.startswith(":") else
                   ("center" if c.startswith(":") and c.endswith(":") else "left"))
    h = cells(header); ncol = len(h)
    wide = "wide" if ncol >= 5 else ""
    out = [f'<div class="tablewrap {wide}">',
           f'<div class="tabcap">TABLE {ROMAN[num-1]}<br><span>{caption}</span></div>',
           '<table class="ieee">', "<thead><tr>"]
    out += [f'<th style="text-align:{a}">{inline(c)}</th>' for c, a in zip(h, aln)]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(
            f'<td style="text-align:{a}">{inline(c)}</td>' for c, a in zip(cells(r), aln)) + "</tr>")
    out += ["</tbody></table>", "</div>"]
    return "\n".join(out)


def convert_body(lines, figs):
    out, i, n = [], 0, len(lines)
    cur_head, sec, tnum = "Results", 0, 0
    pending = []
    while i < n:
        ln = lines[i]
        if not ln.strip() or re.match(r"^---+\s*$", ln):
            i += 1; continue
        m = re.match(r"^### [A-Z]\.\s+(.*)$", ln)
        if m:
            cur_head = m.group(1)
            out.append(f'<h3 class="subsec">{inline(ln[4:].strip())}</h3>')
            if cur_head.startswith("Multi-seed confidence intervals"):
                pending += [figs["results"]]
            i += 1; continue
        m = re.match(r"^## [IVX]+\.\s+(.*)$", ln)
        if m:
            cur_head = m.group(1); sec += 1
            out.append(f'<h2 class="sec">{inline(ln[3:].strip())}</h2>')
            if cur_head.startswith("Introduction"):
                pending += [figs["nodrop"]]
            elif cur_head.startswith("Data and Problem"):
                pending += [figs["layers"], figs["split"]]
            elif cur_head.startswith("Methods"):
                pending += [figs["arch"], figs["gnn"], figs["gnn_layers"]]
            i += 1; continue
        m = re.match(r"^## (.*)$", ln)
        if m:
            cur_head = m.group(1)
            out.append(f'<h2 class="sec nonum">{inline(m.group(1))}</h2>'); i += 1; continue
        if ln.lstrip().startswith("|") and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i + 1]):
            header = ln; sep = lines[i + 1]; i += 2; rows = []
            while i < n and lines[i].lstrip().startswith("|"):
                rows.append(lines[i]); i += 1
            tnum += 1
            cap = "Drug inventory" if cur_head.startswith("Data and Problem") else re.sub(r"\s+", " ", cur_head)
            out.append(table(header, sep, rows, tnum, inline(cap))); continue
        if ln.lstrip().startswith(">"):
            buf = []
            while i < n and lines[i].lstrip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i])); i += 1
            out.append('<blockquote>' + inline(" ".join(b for b in buf if b.strip())) + "</blockquote>")
            continue
        if re.match(r"^\s*\d+\.\s+", ln):
            out.append("<ol>")
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item = re.sub(r"^\s*\d+\.\s+", "", lines[i]); j = i + 1
                while j < n and lines[j].strip() and not re.match(r"^\s*(\d+\.|[-*])\s+|^#|^\||^>", lines[j]) \
                        and (len(lines[j]) - len(lines[j].lstrip())) >= 2:
                    item += " " + lines[j].strip(); j += 1
                out.append("<li>" + inline(item) + "</li>"); i = j
            out.append("</ol>"); continue
        if re.match(r"^\s*[-*]\s+", ln):
            out.append("<ul>")
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                out.append("<li>" + inline(re.sub(r"^\s*[-*]\s+", "", lines[i])) + "</li>"); i += 1
            out.append("</ul>"); continue
        buf = []
        while i < n and lines[i].strip() and not re.match(r"^(#|\||>|\s*(\d+\.|[-*])\s|---+\s*$)", lines[i]):
            buf.append(lines[i].strip()); i += 1
        out.append("<p>" + inline(" ".join(buf)) + "</p>")
        if pending:
            out.extend(pending); pending = []
    return "\n".join(out)


CSS = """
@page { size: letter; margin: 0.62in 0.58in; }
* { box-sizing: border-box; }
body { font: 9.6pt/1.23 "Times New Roman", Times, serif; text-align: justify;
       column-count: 2; column-gap: 0.24in; margin: 0; color: #000; -webkit-column-count: 2; }
.title { column-span: all; -webkit-column-span: all; text-align: center; font-size: 19pt;
         font-weight: bold; line-height: 1.14; margin: 0 0 6pt; }
.author { column-span: all; -webkit-column-span: all; text-align: center; font-size: 10.5pt; margin: 0 0 4pt; }
.fnote { column-span: all; -webkit-column-span: all; font-size: 7.6pt; color: #222;
         border-top: 0.5pt solid #999; padding-top: 3pt; margin: 0 0 8pt; line-height: 1.2; }
p { margin: 0 0 0; text-indent: 1.1em; }
p + p { text-indent: 1.1em; }
.abstract, .keywords { text-indent: 0; margin-bottom: 4pt; }
.abstract { font-weight: bold; font-size: 9pt; }
.keywords { font-style: italic; font-size: 9pt; }
.abstract .lead { font-style: italic; } .keywords .lead { font-style: italic; font-weight: bold; }
h2.sec { text-align: center; font-variant: small-caps; text-transform: lowercase;
         font-size: 10pt; font-weight: bold; margin: 9pt 0 3pt; }
h2.sec.nonum { font-variant: small-caps; }
h3.subsec { font-style: italic; font-weight: normal; font-size: 9.6pt; margin: 6pt 0 2pt; }
ol, ul { margin: 2pt 0 2pt 0; padding-left: 1.4em; }
li { margin-bottom: 1.5pt; }
blockquote { margin: 3pt 0; padding: 3pt 6pt; border-left: 2pt solid #999;
             background: #f4f4f4; font-size: 9pt; text-indent: 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 0.9em; }
.tablewrap { margin: 5pt 0 6pt; break-inside: avoid; page-break-inside: avoid; }
.tablewrap.wide { column-span: all; -webkit-column-span: all; }
.tabcap { text-align: center; font-size: 7.8pt; line-height: 1.2; margin-bottom: 2pt; }
.tabcap span { font-variant: small-caps; }
table.ieee { border-collapse: collapse; width: 100%; font-size: 7.8pt;
             border-top: 1.1pt solid #000; border-bottom: 1.1pt solid #000; }
table.ieee thead th { border-bottom: 0.8pt solid #000; padding: 2pt 4pt; font-weight: bold; }
table.ieee td { padding: 1.5pt 4pt; }
.wide table.ieee { font-size: 8pt; }
a { color: #000; text-decoration: none; }
h2.refhead { text-align: center; font-variant: small-caps; font-size: 10pt; margin: 9pt 0 3pt; }
.ref { font-size: 8pt; text-indent: -1.1em; padding-left: 1.1em; margin-bottom: 2pt; text-align: left; }
.figwrap { margin: 6pt 0 7pt; text-align: center; break-inside: avoid; page-break-inside: avoid; }
.figwrap.wide { column-span: all; -webkit-column-span: all; }
.figwrap img { width: 100%; max-width: 100%; height: auto; }
.figwrap.wide img { width: 90%; }
figcaption { font-size: 8pt; text-align: justify; margin: 3pt auto 0; text-indent: 0; max-width: 92%; }
"""


def main() -> int:
    md = SRC.read_text(encoding="utf-8")
    lines = md.split("\n")
    title = lines[0].lstrip("# ").strip()

    m = re.search(r"^\*(IEEE-format manuscript.*?)\*\s*$", md, re.M | re.S)
    fnote = " ".join(m.group(1).split()) if m else ""
    abm = re.search(r"## Abstract\s+(.*?)\n\n\*\*Index Terms\*\*", md, re.S)
    abstract = " ".join(abm.group(1).split()) if abm else ""
    ixm = re.search(r"\*\*Index Terms\*\*\s*[—-]+\s*(.*?)\n\n", md, re.S)
    keywords = " ".join(ixm.group(1).split()) if ixm else ""

    figs = {
        "nodrop": figure(
            "fig_paper_nodrop.png", 1,
            "<strong>Delete vs. keep.</strong> The field deletes low-frequency labels (a "
            "&ge;200 cut), discarding the entire serious/severe/fatal tail (0 serious-rare "
            "evaluated); our no-drop system keeps all 211,989 pairs and 12,725 labels and "
            "triages the tail by severity."),
        "layers": figure(
            "fig_paper_layers.png", 2,
            "<strong>The four frequency layers</strong> partitioning all 12,725 side-effect "
            "labels. The common base holds 98.9% of reports; the serious-rare apex is the "
            "clinically critical tail. A &ge;200-frequency cut keeps only the common base and "
            "deletes the other three bands (8,041 labels), including the entire "
            "serious/severe/fatal tail (1,195 labels)."),
        "split": figure(
            "fig_paper_split.png", 3,
            "<strong>Cold-drug inductive vs. warm transductive evaluation.</strong> The cold "
            "split holds out whole drugs (unseen at test) &mdash; the realistic deployment "
            "regime; the warm/random split shares drugs across train and test and is used only "
            "as a sanity check."),
        "arch": figure(
            "fig_paper_arch.png", 4,
            "<strong>Multi-modal no-drop architecture.</strong> Each drug is encoded from a "
            "frozen GINE graph branch + RxNorm-id + name-token + category modalities (the graph "
            "slot is zeroed, not faked, for non-graph drugs); the pair feature [r1, r2, "
            "|r1&minus;r2|, r1&middot;r2] is scored through frequency-stratified decoupled heads "
            "with common&rarr;tail transfer initialization, over the full 12,725-label space "
            "&mdash; no pair or label dropped."),
        "gnn": figure(
            "fig_paper_gnn.png", 5,
            "<strong>The frozen GINE molecular encoder.</strong> A drug's atom/bond graph passes "
            "through four edge-aware GINEConv layers and mean+max+sum pooling to a 128-d vector; "
            "pretrained on DrugBank, then frozen. Non-graph drugs (biologics, vaccines, "
            "electrolytes) bypass this branch."),
        "gnn_layers": figure(
            "fig_paper_gnn_layers.png", 6,
            "<strong>How the GNN works across its layers.</strong> Message passing on a molecule "
            "graph: at each GINEConv layer every atom updates its vector by aggregating its "
            "neighbours' vectors along the bond (edge) features. After k layers a node v encodes "
            "its k-hop neighbourhood &mdash; its receptive field grows (gold) &mdash; so four "
            "layers give every atom a 4-hop view, then pooled to the 128-d drug vector."),
        "results": figure(
            "fig_paper_results.png", 7,
            "<strong>The central multi-seed result (5 seeds).</strong> Paired difference "
            "&Delta; = 3B (transfer-stratified) &minus; ASL per metric, with 95% confidence "
            "intervals; the dashed line is &Delta; = 0. Transfer-stratified heads win on common, "
            "macro, and Precision@15 (CI excludes 0), but the serious-rare clinical tail and the "
            "other tail bands cross zero &mdash; statistically unresolved. This honest "
            "&lsquo;no clear winner on the tail&rsquo; is the paper's central finding."),
    }
    body_start = next(k for k, l in enumerate(lines) if l.startswith("## I. Introduction"))
    refs_start = next(k for k, l in enumerate(lines) if l.startswith("## References"))
    body = convert_body(lines[body_start:refs_start], figs)

    refs = []
    for e in re.split(r"\n(?=\[\d+\])", "\n".join(lines[refs_start + 1:]).strip()):
        mm = re.match(r"\[(\d+)\]\s*(.*)", e, re.S)
        if not mm:
            continue
        refs.append(f'<div class="ref">[{mm.group(1)}] ' + inline(" ".join(mm.group(2).split())) + "</div>")

    html = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{esc(title)}</title><style>{CSS}</style></head><body>",
        f'<div class="title">{inline(title)}</div>',
        '<div class="author">Kareem Waly<br>'
        '<span style="font-size:9.5pt">karimkhaled350@gmail.com</span></div>',
        f'<div class="fnote">{inline(fnote)}</div>' if fnote else "",
        f'<p class="abstract"><span class="lead">Abstract&mdash;</span>{inline(abstract)}</p>',
        f'<p class="keywords"><span class="lead">Index Terms&mdash;</span>{inline(keywords)}</p>',
        body,
        '<h2 class="refhead">References</h2>',
        "\n".join(refs),
        "</body></html>",
    ]
    OUT.write_text("\n".join(html), encoding="utf-8")

    readme = """# IEEE paper - PDF and sources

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
chrome --headless=new --disable-gpu --no-pdf-header-footer \\
       --print-to-pdf="paper_ieee.pdf" "file:///.../paper_ieee.html"
```

## Want the exact IEEEtran (LaTeX) PDF instead?
`paper_ieee.tex` is a complete IEEEtran two-column source (from `scripts/build_ieee_tex.py`),
including the two figures via `\\includegraphics{figures/fig_paper_*.png}`. It needs a LaTeX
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
"""
    (OUT.parent / "paper_ieee_README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {OUT.name} ({len(OUT.read_text(encoding='utf-8'))} chars, {len(refs)} refs) + README")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Convert the IEEE paper markdown into a submission-ready IEEEtran two-column .tex.

No LaTeX engine is required to GENERATE the .tex; compile it on Overleaf (which
bundles IEEEtran) or locally with pdflatex after a TeX install. Output:
  artifacts/research/reports/paper_ieee.tex
  artifacts/research/reports/paper_ieee_README.md
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts" / "research" / "reports" / "paper_ieee_dont_drop_the_tail.md"
OUT = ROOT / "artifacts" / "research" / "reports" / "paper_ieee.tex"

# unicode -> LaTeX (math wrapped in $...$ so it works in text mode)
UNI = {
    "≥": "$\\geq$", "≤": "$\\leq$", "≈": "$\\approx$", "×": "$\\times$", "±": "$\\pm$",
    "−": "$-$", "·": "$\\cdot$", "∈": "$\\in$", "∋": "$\\ni$", "∧": "$\\wedge$",
    "≫": "$\\gg$", "Δ": "$\\Delta$", "→": "$\\rightarrow$", "⇄": "$\\leftrightarrow$",
    "–": "--", "—": "---", "§": "\\S{}", "…": "\\ldots{}", "≠": "$\\neq$",
    "’": "'", "‘": "`", "→": "$\\rightarrow$", "✓": "$\\checkmark$",
    "α": "$\\alpha$", "β": "$\\beta$", "γ": "$\\gamma$",
    # accented Latin (author names in references)
    "á": "\\'a", "é": "\\'e", "í": "\\'i", "ó": "\\'o", "ú": "\\'u", "ñ": "\\~n",
    "ü": '\\"u', "ö": '\\"o', "ä": '\\"a', "è": "\\`e", "ê": "\\^e", "ç": "\\c{c}",
    "Á": "\\'A", "É": "\\'E", "Ö": '\\"O',
}

# ASCII approximations for unicode INSIDE code spans (\texttt can't take $...$)
CODE_ASCII = {"−": "-", "·": ".", "→": "->", "⁻": "-", "⁺": "+", "≥": ">=", "≤": "<=",
              "×": "x", "≈": "~", "±": "+/-", "∈": " in ", "∧": " and ", "–": "-",
              "—": "--", "Δ": "Delta", "γ": "gamma", "§": "S", "≫": ">>", "·": "."}


def _code(s: str) -> str:
    for u, a in CODE_ASCII.items():
        s = s.replace(u, a)
    return s


def _esc(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def inline(text: str, body: bool = True) -> str:
    hold: list[str] = []

    def keep(x: str) -> str:
        hold.append(x); return f"\x00{len(hold)-1}\x00"

    # protect code spans (ASCII-ify unicode, escape, \texttt)
    text = re.sub(r"`([^`]+)`", lambda m: keep("\\texttt{" + _esc(_code(m.group(1))) + "}"), text)
    # protect URLs
    text = re.sub(r"https?://[^\s)]+", lambda m: keep("\\url{" + m.group(0) + "}"), text)
    # curly-quote ASCII pairs -> `` ''
    text = re.sub(r'"([^"]*)"', lambda m: "``" + m.group(1) + "''", text)
    # escape LaTeX specials in the remaining plain text
    text = _esc(text)
    # combined Greek-with-superscript
    text = text.replace("γ⁻", "$\\gamma^{-}$").replace("γ⁺", "$\\gamma^{+}$")
    text = text.replace("⁻", "$^{-}$").replace("⁺", "$^{+}$")
    # remaining unicode
    for u, l in UNI.items():
        text = text.replace(u, l)
    text = text.replace(">", "$>$").replace("<", "$<$")
    # bold (non-greedy so it can contain an inner *italic*), then italic
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\\emph{\1}", text)
    # citations [n] -> \cite{refn}  (body only)
    if body:
        text = re.sub(r"\[(\d+)\]", r"\\cite{ref\1}", text)
    for i, s in enumerate(hold):
        text = text.replace(f"\x00{i}\x00", s)
    return text


def cells(row: str):
    return [c.strip() for c in row.strip().strip("|").split("|")]


def table(header, sep, rows, caption):
    aln = []
    for c in cells(sep):
        c = c.strip()
        aln.append("r" if c.endswith(":") and not c.startswith(":") else
                   ("c" if c.startswith(":") and c.endswith(":") else "l"))
    colspec = "".join(aln)
    h = cells(header); ncol = len(h)
    wide = ncol >= 5
    body = ["\\hline"]
    body.append(" & ".join(inline(c) for c in h) + " \\\\")
    body.append("\\hline")
    for r in rows:
        body.append(" & ".join(inline(c) for c in cells(r)) + " \\\\")
    body.append("\\hline")
    tab = "\\begin{tabular}{" + colspec + "}\n" + "\n".join(body) + "\n\\end{tabular}"
    env = "table*" if wide else "table"
    size = "\\footnotesize" if wide else ""
    inner = ("\\resizebox{\\textwidth}{!}{%\n" + tab + "}") if wide else tab
    return (f"\\begin{{{env}}}[t]\n\\centering\n{size}\n"
            f"\\setlength{{\\tabcolsep}}{{4pt}}\n\\caption{{{caption}}}\n{inner}\n\\end{{{env}}}")


def caption_of(prev: str) -> str:
    t = re.sub(r"`[^`]*`", "", prev)
    t = re.sub(r"\(\s*[,;]?\s*\)", "", t)          # drop empty () left by stripped code
    t = re.sub(r"\*+", "", t)
    t = re.sub(r"\s+", " ", t).strip().rstrip(":,. ").strip()
    return inline(t[:120]) if t else "Results."


def _fig(png, label, cap):
    return (r"\begin{figure*}[t]\centering"
            r"\includegraphics[width=0.92\textwidth]{figures/" + png + "}"
            r"\caption{" + cap + r"}\label{fig:" + label + r"}\end{figure*}")


FIG_NODROP = _fig("fig_paper_nodrop.png", "nodrop",
    r"\textbf{Delete vs.\ keep.} The field deletes low-frequency labels (a $\geq$200 cut), "
    r"discarding the entire serious/severe/fatal tail (0 serious-rare evaluated); our no-drop "
    r"system keeps all 211,989 pairs and 12,725 labels and triages the tail by severity.")
FIG_LAYERS = _fig("fig_paper_layers.png", "layers",
    r"\textbf{The four frequency layers} partitioning all 12,725 side-effect labels. The common "
    r"base holds 98.9\% of reports; the serious-rare apex is the clinically critical tail. A "
    r"$\geq$200-frequency cut keeps only the common base and deletes the other three bands "
    r"(8,041 labels), including the entire serious/severe/fatal tail (1,195 labels).")
FIG_SPLIT = _fig("fig_paper_split.png", "split",
    r"\textbf{Cold-drug inductive vs.\ warm transductive evaluation.} The cold split holds out "
    r"whole drugs (unseen at test) --- the realistic deployment regime; the warm/random split "
    r"shares drugs across train and test and is used only as a sanity check.")
FIG_ARCH = _fig("fig_paper_arch.png", "arch",
    r"\textbf{Multi-modal no-drop architecture.} Each drug is encoded from a frozen GINE graph "
    r"branch plus RxNorm-id, name-token, and category modalities (the graph slot is zeroed, not "
    r"faked, for non-graph drugs); the pair feature $[r_1, r_2, |r_1-r_2|, r_1\cdot r_2]$ is "
    r"scored through frequency-stratified decoupled heads with common$\rightarrow$tail transfer "
    r"initialization, over the full 12,725-label space --- no pair or label dropped.")
FIG_GNN = _fig("fig_paper_gnn.png", "gnn",
    r"\textbf{The frozen GINE molecular encoder.} A drug's atom/bond graph passes through four "
    r"edge-aware GINEConv layers and mean+max+sum pooling to a 128-d vector; pretrained on "
    r"DrugBank, then frozen. Non-graph drugs (biologics, vaccines, electrolytes) bypass this branch.")
FIG_GNNLAYERS = _fig("fig_paper_gnn_layers.png", "gnnlayers",
    r"\textbf{How the GNN works across its layers.} Message passing on a molecule graph: at each "
    r"GINEConv layer every atom updates its vector by aggregating its neighbours' vectors along the "
    r"bond (edge) features. After $k$ layers a node $v$ encodes its $k$-hop neighbourhood --- its "
    r"receptive field grows --- so four layers give every atom a 4-hop view, then pooled to the "
    r"128-d drug vector.")
FIG_RESULTS = _fig("fig_paper_results.png", "results",
    r"\textbf{The central multi-seed result (5 seeds).} Paired difference $\Delta$ = 3B "
    r"(transfer-stratified) $-$ ASL per metric, with 95\% confidence intervals; the dashed line is "
    r"$\Delta$ = 0. Transfer-stratified heads win on common, macro, and Precision@15 (CI excludes "
    r"0), but the serious-rare clinical tail and the other tail bands cross zero --- statistically "
    r"unresolved. This honest ``no clear winner on the tail'' is the paper's central finding.")


def convert_body(lines):
    out = []
    i, n = 0, len(lines)
    cur_head = "Results"
    pending = []
    while i < n:
        ln = lines[i]
        if not ln.strip():
            i += 1; continue
        if re.match(r"^---+\s*$", ln):
            i += 1; continue
        m = re.match(r"^### [A-Z]\.\s+(.*)$", ln)         # subsection
        if m:
            cur_head = m.group(1)
            out.append("\\subsection{" + inline(m.group(1)) + "}")
            if cur_head.startswith("Multi-seed confidence intervals"):
                pending += [FIG_RESULTS]
            i += 1; continue
        m = re.match(r"^## [IVX]+\.\s+(.*)$", ln)          # numbered section
        if m:
            cur_head = m.group(1)
            out.append("\\section{" + inline(m.group(1)) + "}")
            if cur_head.startswith("Introduction"):
                pending += [FIG_NODROP]
            elif cur_head.startswith("Data and Problem"):
                pending += [FIG_LAYERS, FIG_SPLIT]
            elif cur_head.startswith("Methods"):
                pending += [FIG_ARCH, FIG_GNN, FIG_GNNLAYERS]
            i += 1; continue
        m = re.match(r"^## (.*)$", ln)                      # unnumbered section (Reproducibility)
        if m:
            cur_head = m.group(1)
            out.append("\\section*{" + inline(m.group(1)) + "}"); i += 1; continue
        # table (caption = current section/subsection title)
        if ln.lstrip().startswith("|") and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i + 1]):
            header = ln; sep = lines[i + 1]; i += 2; rows = []
            while i < n and lines[i].lstrip().startswith("|"):
                rows.append(lines[i]); i += 1
            cap = "Drug inventory" if cur_head.startswith("Data and Problem") else cur_head
            out.append(table(header, sep, rows, caption_of(cap))); continue
        # blockquote
        if ln.lstrip().startswith(">"):
            buf = []
            while i < n and lines[i].lstrip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i])); i += 1
            out.append("\\begin{quote}\n" + inline(" ".join(b for b in buf if b.strip())) + "\n\\end{quote}")
            continue
        # ordered list
        if re.match(r"^\s*\d+\.\s+", ln):
            out.append("\\begin{enumerate}")
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item = re.sub(r"^\s*\d+\.\s+", "", lines[i]); j = i + 1
                while j < n and lines[j].strip() and not re.match(r"^\s*(\d+\.|[-*])\s+|^\s*$|^#|^\||^>", lines[j]) \
                        and (len(lines[j]) - len(lines[j].lstrip())) >= 2:
                    item += " " + lines[j].strip(); j += 1
                out.append("\\item " + inline(item)); i = j
            out.append("\\end{enumerate}"); last_para = ""; continue
        # bullet list
        if re.match(r"^\s*[-*]\s+", ln):
            out.append("\\begin{itemize}")
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                out.append("\\item " + inline(re.sub(r"^\s*[-*]\s+", "", lines[i]))); i += 1
            out.append("\\end{itemize}"); last_para = ""; continue
        # paragraph (join wrapped lines)
        buf = []
        while i < n and lines[i].strip() and not re.match(r"^(#|\||>|\s*(\d+\.|[-*])\s|---+\s*$)", lines[i]):
            buf.append(lines[i].strip()); i += 1
        para = " ".join(buf); last_para = para
        out.append(inline(para) + "\n")
        if pending:
            out.extend(pending); pending = []
    return "\n".join(out)


def main() -> int:
    md = SRC.read_text(encoding="utf-8")
    lines = md.split("\n")

    title = lines[0].lstrip("# ").strip()
    note = ""
    m = re.search(r"^\*(IEEE-format manuscript.*?)\*\s*$", md, re.M | re.S)
    if m:
        note = " ".join(m.group(1).split())

    abm = re.search(r"## Abstract\s+(.*?)\n\n\*\*Index Terms\*\*", md, re.S)
    abstract = " ".join(abm.group(1).split()) if abm else ""
    ixm = re.search(r"\*\*Index Terms\*\*\s*[—-]+\s*(.*?)\n\n", md, re.S)
    index_terms = " ".join(ixm.group(1).split()) if ixm else ""

    body_start = next(k for k, l in enumerate(lines) if l.startswith("## I. Introduction"))
    refs_start = next(k for k, l in enumerate(lines) if l.startswith("## References"))
    body = convert_body(lines[body_start:refs_start])

    ref_text = "\n".join(lines[refs_start + 1:])
    bib = []
    for e in re.split(r"\n(?=\[\d+\])", ref_text.strip()):
        m = re.match(r"\[(\d+)\]\s*(.*)", e, re.S)
        if not m:
            continue
        bib.append("\\bibitem{ref" + m.group(1) + "} " + inline(" ".join(m.group(2).split()), body=False))

    tex = []
    tex.append("\\documentclass[conference]{IEEEtran}")
    tex.append("\\IEEEoverridecommandlockouts")
    tex += ["\\usepackage{amsmath,amssymb}", "\\usepackage{graphicx}", "\\usepackage{booktabs}",
            "\\usepackage{array}", "\\usepackage{textcomp}", "\\usepackage{url}",
            "\\usepackage[hidelinks]{hyperref}", "\\usepackage{cite}"]
    tex.append("\\begin{document}")
    thanks = ("\\thanks{" + inline(note) + "}") if note else ""
    tex.append("\\title{" + inline(title, body=False) + thanks + "}")
    tex.append("\\author{\\IEEEauthorblockN{Kareem Waly}\n"
               "\\IEEEauthorblockA{karimkhaled350@gmail.com}}")
    tex.append("\\maketitle")
    tex.append("\\begin{abstract}\n" + inline(abstract) + "\n\\end{abstract}")
    tex.append("\\begin{IEEEkeywords}\n" + inline(index_terms) + "\n\\end{IEEEkeywords}")
    tex.append(body)
    tex.append("\\begin{thebibliography}{99}")
    tex += bib
    tex.append("\\end{thebibliography}")
    tex.append("\\end{document}")

    OUT.write_text("\n\n".join(tex) + "\n", encoding="utf-8")
    # README is authored by build_ieee_html.py (the PDF builder) to avoid clobbering.
    print(f"wrote {OUT.name} ({len(OUT.read_text(encoding='utf-8'))} chars, {len(bib)} references)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

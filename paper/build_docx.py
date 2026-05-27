"""Generate an editable Word (.docx) version of the paper from the LaTeX master.

Pandoc cannot render TikZ and does not parse \multicolumn-spanned booktabs
tables, so this script makes a Word-friendly copy of ddi_gnn_paper.tex
(architecture diagram -> plain 2-column table; feature table -> uniform
3-column table) and converts it with pandoc + the IEEE citation style.

Usage:  python build_docx.py
Needs:  pandoc (set the PANDOC env var to the binary, or have it on PATH).
Output: ddi_gnn_paper.docx
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "ddi_gnn_paper.tex"), encoding="utf-8").read()

# 1. TikZ architecture figure -> plain 2-column table (pandoc cannot render TikZ)
i = src.index(r"\begin{tikzpicture}")
a = src.rindex(r"\begin{figure}[t]", 0, i)
b = src.index(r"\end{figure}", i) + len(r"\end{figure}")
arch = r"""\begin{table}[t]
\caption{Pipeline overview: two tasks, one shared encoder. The GINEConv
encoder is trained on Task~1, then frozen to serve Task~2.}
\label{fig:arch}
\centering
\begin{tabular}{@{}ll@{}}
\toprule
\textbf{Stage} & \textbf{Component} \\
\midrule
Input & SMILES $\rightarrow$ RDKit $\rightarrow$ molecular graphs (77-d atom, 14-d bond) \\
Shared encoder & GINEConv $\times 4$, weight-tied for drug A and drug B \\
Task 1 head & Bilinear co-attention over per-atom embeddings $\rightarrow$ 86-way softmax \\
Task 2 head & Frozen encoder $\rightarrow$ pooled embeddings $\rightarrow$ multi-label sigmoid \\
\bottomrule
\end{tabular}
\end{table}"""
src = src[:a] + arch + src[b:]

# 2. feature table with \multicolumn group rows -> uniform 3-column table
j = src.index(r"\label{tab:features}")
a = src.rindex(r"\begin{table}[t]", 0, j)
b = src.index(r"\end{table}", j) + len(r"\end{table}")
feat = r"""\begin{table}[t]
\caption{Atom (node) and bond (edge) features. Atom features total 77
dimensions; bond features total 14.}
\label{tab:features}
\centering
\small
\begin{tabular}{@{}llr@{}}
\toprule
\textbf{Type} & \textbf{Feature} & \textbf{Dim} \\
\midrule
Atom & Atom type (one-hot, 43 elements + other) & 44 \\
Atom & Degree (0--6) & 7 \\
Atom & Implicit hydrogen count (0--4) & 5 \\
Atom & Formal charge ($-2$ to $+2$) & 5 \\
Atom & Hybridization (5 types + other) & 6 \\
Atom & Chirality tag (3 + other) & 4 \\
Atom & Radical electron count (0--2 + other) & 4 \\
Atom & Is aromatic / is in ring & 2 \\
Bond & Bond type (single/double/triple/aromatic/other) & 5 \\
Bond & Is conjugated / is in ring & 2 \\
Bond & Stereo configuration (6 + other) & 7 \\
\bottomrule
\end{tabular}
\end{table}"""
src = src[:a] + feat + src[b:]

word_src = os.path.join(HERE, "_word_src.tex")
with open(word_src, "w", encoding="utf-8", newline="\n") as f:
    f.write(src)

pandoc = os.environ.get("PANDOC", "pandoc")
cmd = [
    pandoc, "_word_src.tex", "-o", "ddi_gnn_paper.docx",
    "--citeproc", "--bibliography=references.bib", "--csl=ieee.csl",
    "-M", "reference-section-title=References",
    "--resource-path=.;../artifacts/figures",
]
result = subprocess.run(cmd, cwd=HERE)
try:
    os.remove(word_src)
except OSError:
    pass

if result.returncode == 0:
    print("OK -> ddi_gnn_paper.docx")
sys.exit(result.returncode)

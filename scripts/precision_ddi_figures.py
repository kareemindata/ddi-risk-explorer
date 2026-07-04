#!/usr/bin/env python
"""PrecisionDDI — architecture diagram + validation figures for the project report (English, paper-style)."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "artifacts" / "research" / "precision_ddi"; FIG = PD / "figures"; FIG.mkdir(parents=True, exist_ok=True)
TEAL, GOLD, BLUE, GREY, RED = "#0f7b6c", "#b5722a", "#2a6f97", "#8a8f8c", "#b23b3b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 135, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})

val = json.loads((PD.parent / "phase6/precision_validation.json").read_text())
metrics = json.loads((PD / "metrics.json").read_text())
tpm = json.loads((ROOT / "data/external/gtex/enzyme_liver_tpm.json").read_text())

# ---- 1. Architecture diagram ----
fig, ax = plt.subplots(figsize=(9.5, 5.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
def box(x, y, w, h, txt, c, fc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                ec=c, fc=fc or "white", lw=1.8, alpha=1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10, color="#1c2426", wrap=True)
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, color=GREY, lw=1.5))
box(0.2, 4.3, 2.2, 1.1, "Drug A\n(SMILES)", TEAL); box(0.2, 0.6, 2.2, 1.1, "Drug B\n(SMILES)", TEAL)
box(3.0, 4.3, 2.3, 1.1, "Enzyme roles\ninhibitor / substrate\n/ inducer (FDA)", GOLD)
box(3.0, 0.6, 2.3, 1.1, "Enzyme roles\n(FDA)", GOLD)
box(3.0, 2.5, 2.3, 1.0, "Expression\nGTEx by subgroup", BLUE)
box(6.0, 2.5, 2.2, 1.9, "Directional\ninteraction\nA⊣E × B(E)\n× expr(E,group)", TEAL, "#eef6f4")
box(8.6, 3.4, 1.3, 1.1, "Risk:\nman/woman", RED, "#faeeee")
box(8.6, 1.6, 1.3, 1.1, "Risk:\nelderly/child", RED, "#faeeee")
for y in (4.85, 1.15): arrow(2.4, y, 3.0, y)
arrow(5.3, 4.85, 6.2, 3.9); arrow(5.3, 1.15, 6.2, 2.9); arrow(5.3, 3.0, 6.0, 3.2)
arrow(8.2, 3.7, 8.6, 3.9); arrow(8.2, 3.2, 8.6, 2.1)
ax.text(5, 5.7, "PrecisionDDI — architecture", ha="center", fontsize=13, fontweight="bold", color=TEAL)
plt.tight_layout(); plt.savefig(FIG / "architecture.png"); plt.close()

# ---- 2. Scaffold generalization (re-plot, English) ----
sg = metrics["scaffold_generalization_AUROC"]; bins = ["similar", "novel"]
plt.figure(figsize=(6, 4.4)); x = np.arange(2); w = .36
for k, n in enumerate(["structure", "enzyme"]):
    v = [sg[b][n][0] for b in bins]; e = [[sg[b][n][0] - sg[b][n][1] for b in bins], [sg[b][n][2] - sg[b][n][0] for b in bins]]
    plt.bar(x + (k - .5) * w, v, w, yerr=e, capsize=5, color=[TEAL, GOLD][k], label=n)
plt.axhline(.5, ls="--", c=GREY, lw=1); plt.xticks(x, ["Similar scaffold", "Novel scaffold"])
plt.ylabel("AUROC"); plt.ylim(.4, .75); plt.title("Mechanism generalizes to novel drugs; structure collapses")
plt.legend(); plt.tight_layout(); plt.savefig(FIG / "scaffold_generalization.png"); plt.close()

# ---- 3. Validation panel ----
fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
a = val["A_mechanism_enrichment"]
ax[0].bar(["metabolic\nDDIs", "non-metabolic\nDDIs", "random\npairs"],
          [a["flag_rate_METABOLIC_drugbank_pairs"], a["flag_rate_NON_metabolic_drugbank_pairs"], a["flag_rate_RANDOM_noninteracting_pairs"]],
          color=[TEAL, GREY, "#d0ccc2"]); ax[0].set_title(f"Mechanism enrichment ({a['enrichment_metabolic_vs_random']}×)"); ax[0].set_ylabel("enzyme-flag rate")
ax[1].bar(["TDC\n(QSAR)", "FDA\n(clinical)"], [1 / 12, 6 / 6], color=[RED, TEAL]); ax[1].set_ylim(0, 1)
ax[1].set_title("Enzyme-call accuracy vs known drugs"); ax[1].set_ylabel("spot-check accuracy")
c = val["C_sex_direction"]; ks = list(c.keys()); vs = [c[k] for k in ks]
ax[2].bar(ks, vs, color=[TEAL if v > 1 else GOLD for v in vs]); ax[2].axhline(1, ls="--", c=GREY, lw=1)
ax[2].set_title("Sex risk ratio (F/M) by enzyme"); ax[2].set_ylabel("female / male risk"); ax[2].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(FIG / "validation_panel.png"); plt.close()

# ---- 4. GTEx enzyme expression ----
labels = [k for k in tpm if tpm[k]]; vals = [tpm[k] for k in labels]
plt.figure(figsize=(8, 3.6)); plt.bar(labels, vals, color=TEAL)
plt.ylabel("liver TPM (GTEx)"); plt.title("Real hepatic expression of drug-metabolizing enzymes / transporters")
plt.xticks(rotation=30, ha="right"); plt.tight_layout(); plt.savefig(FIG / "expression.png"); plt.close()
print("figures:", sorted(p.name for p in FIG.glob("*.png")))

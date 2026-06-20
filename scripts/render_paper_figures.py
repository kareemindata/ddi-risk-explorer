#!/usr/bin/env python
"""Render paper figures + typeset tables from committed artifacts (no modeling).

Outputs -> artifacts/research/reports/figures/:
  fig1_architecture.png      full-data no-drop multi-modal schematic
  fig2_stage_timeline.png    per-band AUPRC across Stage 2 -> 3C (single-seed dev values)
  fig3_multiseed_forest.png  ASL vs 3B mean +/- 95% CI per metric + paired delta(3B-ASL)
  tables.md                  Tables 1-3 (multi-seed summary / pairwise / stability) typeset
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "reports" / "figures"
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})


def fig1():
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    def box(x, y, w, h, t, c="#dce8fb", ec="#3b6fb0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                    fc=c, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.2)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     lw=1.1, color="#555"))
    ax.text(5, 5.7, "Full-data no-drop multi-modal DDI side-effect model", ha="center", fontsize=10.5, weight="bold")
    # drug A modalities
    mods = ["frozen GINE graph\n(or zeroed + flag)", "RxNorm-id emb", "name-token bag", "category emb"]
    for i, m in enumerate(mods):
        box(0.2, 4.3 - i * 0.95, 2.2, 0.72, m, "#eaf2fd")
    box(2.8, 2.9, 1.5, 1.2, "fuse →\ndrug rep r1", "#cfe6cf", "#3a8a3a")
    ax.text(1.3, 5.3, "Drug A (any type — no drop)", ha="center", fontsize=8, style="italic")
    for i in range(4):
        arrow(2.4, 4.66 - i * 0.95, 2.8, 3.5)
    box(2.8, 1.2, 1.5, 1.2, "drug rep r2\n(Drug B, same)", "#cfe6cf", "#3a8a3a")
    box(4.7, 2.1, 1.9, 1.4, "pair feature\n[r1, r2, |r1−r2|, r1·r2]", "#fdf0cf", "#c79a2a")
    arrow(4.3, 3.5, 4.7, 3.0); arrow(4.3, 1.8, 4.7, 2.4)
    box(7.0, 2.4, 2.7, 0.9, "single head (Stage 2 ASL)", "#f5d6d6", "#b04a4a")
    box(7.0, 1.3, 2.7, 0.9, "stratified band heads\n(Stage 3B transfer)", "#f5d6d6", "#b04a4a")
    arrow(6.6, 2.85, 7.0, 2.85); arrow(6.6, 2.6, 7.0, 1.85)
    ax.text(8.35, 0.85, "→ 12,725 labels (full, no threshold)", ha="center", fontsize=8, style="italic")
    fig.savefig(OUT / "fig1_architecture.png"); plt.close(fig)


def fig2():
    full = json.loads((RQ5 / "rq5_full_metrics.json").read_text())["results"]["E_fulldata_hybrid_asl"]
    s3a = json.loads((RQ5 / "rq5_stage3a_metrics.json").read_text())["metrics"]
    s3b = json.loads((RQ5 / "rq5_stage3b_metrics.json").read_text())["metrics"]
    s3c = json.loads((RQ5 / "rq5_stage3c_metrics.json").read_text())["metrics"]

    def band(d, b):
        return (d.get("per_band_ap", {}) or {}).get(b) if "per_band_ap" in d else d.get(b)
    stages = ["Stage 2\nASL", "Stage 3A\nscratch", "Stage 3B\ntransfer", "Stage 3C\nlexical"]
    src = [full, s3a, s3b, s3c]
    series = {"common": [], "rare": [], "serious-rare": []}
    for d in src:
        series["common"].append(band(d, "common"))
        series["rare"].append(band(d, "rare"))
        series["serious-rare"].append(d.get("serious_rare_ap"))
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    x = np.arange(len(stages))
    for k, mk, c in [("common", "o-", "#3b6fb0"), ("rare", "s-", "#c79a2a"), ("serious-rare", "^-", "#b04a4a")]:
        ax.plot(x, series[k], mk, color=c, label=k, lw=1.6, ms=6)
    ax.set_xticks(x); ax.set_xticklabels(stages); ax.set_ylabel("macro-AUPRC (log)")
    ax.set_yscale("log"); ax.set_ylim(3e-4, 1.2e-1)
    ax.set_title("Fig 2. Per-band AUPRC across Stage 2 → 3C (cold-drug, single-seed dev)")
    ax.legend(loc="center right"); ax.grid(alpha=0.3, which="both")
    ax.annotate("3A scratch heads\nstarved → noise floor", (1, series["serious-rare"][1]),
                textcoords="offset points", xytext=(34, 2), ha="left", fontsize=7.5, color="#b04a4a")
    ax.annotate("transfer recovers tail\n(rare 4–5×, serious-rare ~3×)", (2, series["rare"][2]),
                textcoords="offset points", xytext=(0, 14), ha="center", fontsize=7.5, color="#c79a2a")
    ax.annotate("lexical init\nhurts tail", (3, series["serious-rare"][3]), textcoords="offset points",
                xytext=(-22, -4), ha="center", fontsize=7.5, color="#b04a4a")
    fig.savefig(OUT / "fig2_stage_timeline.png"); plt.close(fig)


def _parse(cell):
    if "±" in str(cell):
        m, h = str(cell).split("±"); return float(m), float(h)
    return float(cell), 0.0


def fig3():
    s = pd.read_csv(RQ5 / "rq5_multiseed_summary.csv")
    pw = pd.read_csv(RQ5 / "rq5_multiseed_pairwise.csv")
    metrics = ["common", "mid", "rare", "extreme", "serious_rare_ap", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k"]
    labels = ["common", "mid", "rare", "extreme", "serious-rare", "macro", "micro", "Recall@15", "Precision@15"]
    asl = {m: _parse(s[s.Model == "ASL_single_head"][m].iloc[0]) for m in metrics}
    tb = {m: _parse(s[s.Model == "3B_transfer"][m].iloc[0]) for m in metrics}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    y = np.arange(len(metrics))[::-1]
    a1.errorbar([asl[m][0] for m in metrics], y + 0.13, xerr=[asl[m][1] for m in metrics], fmt="o",
                color="#b04a4a", label="Stage 2 ASL", capsize=3, ms=5)
    a1.errorbar([tb[m][0] for m in metrics], y - 0.13, xerr=[tb[m][1] for m in metrics], fmt="s",
                color="#3b6fb0", label="Stage 3B transfer", capsize=3, ms=5)
    a1.set_yticks(y); a1.set_yticklabels(labels); a1.set_xscale("log"); a1.set_xlabel("AUPRC / @15 (log)")
    a1.set_title("Fig 3a. Multi-seed mean ± 95% CI (5 seeds)"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
    # paired delta (3B - ASL)
    d = {r["Metric"]: (r["Delta_mean"], r["Delta_CI_halfwidth"]) for _, r in pw.iterrows()}
    dm = [d[m][0] for m in metrics]; dh = [0 if pd.isna(d[m][1]) else d[m][1] for m in metrics]
    for yi, mi, hi in zip(y, dm, dh):
        sig = hi > 0 and abs(mi) > hi
        a2.errorbar([mi], [yi], xerr=[hi], fmt="D", color="#3a8a3a" if sig else "#888",
                    ecolor="#3a8a3a" if sig else "#888", capsize=3, ms=5)
    a2.axvline(0, color="#b04a4a", lw=1, ls="--")
    a2.set_yticks(y); a2.set_yticklabels(labels); a2.set_xlabel("Δ (3B − ASL)")
    a2.set_title("Fig 3b. Paired Δ; CI crossing 0 = unresolved"); a2.grid(alpha=0.3)
    a2.annotate("serious-rare\nUNRESOLVED", (d["serious_rare_ap"][0], y[4]), textcoords="offset points",
                xytext=(14, -2), fontsize=7.5, color="#b04a4a")
    fig.savefig(OUT / "fig3_multiseed_forest.png"); plt.close(fig)


def tables():
    s = pd.read_csv(RQ5 / "rq5_multiseed_summary.csv")
    pw = pd.read_csv(RQ5 / "rq5_multiseed_pairwise.csv")
    st = pd.read_csv(RQ5 / "rq5_multiseed_stability.csv")

    def md(df):
        c = list(df.columns); o = ["| " + " | ".join(c) + " |", "|" + "|".join(["---"] * len(c)) + "|"]
        for _, r in df.iterrows():
            cells = ["" if pd.isna(r[x]) else str(r[x]) for x in c]
            o.append("| " + " | ".join(cells) + " |")
        return "\n".join(o)
    (OUT / "tables.md").write_text("\n".join([
        "# Paper Tables (rendered from committed multi-seed artifacts)\n",
        "## Table 1 — Multi-seed summary (mean ± 95% CI, 5 seeds)\n", md(s),
        "\n## Table 2 — Paired difference (3B − ASL), 95% CI\n", md(pw),
        "\n## Table 3 — Seed stability (mean / std / min / max)\n", md(st),
        "\n*Serious-rare/rare/extreme paired CIs include 0 → clinical-tail superiority statistically "
        "unresolved. 3B significant only on common + Precision@15 (macro marginal).*\n"]), encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig1(); fig2(); fig3(); tables()
    print("rendered ->", OUT)
    for f in sorted(OUT.iterdir()):
        print("  ", f.name, f"({f.stat().st_size//1024} KB)" if f.suffix == ".png" else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())

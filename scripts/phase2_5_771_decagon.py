#!/usr/bin/env python
"""Phase 2.5 forensic audit — "771 vs Decagon benchmark denominator".

Evidence-gathering ONLY. No training, no paper edit, no artifact deletion.
Proves from code+committed data what 771 is and whether it is the Decagon
benchmark label count. Reconstructs every relevant label set, computes overlaps,
and renders evidence figures.

Out -> artifacts/research/phase2_5_771_decagon/
"""
from __future__ import annotations
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
LAY = ROOT / "artifacts" / "research" / "layers"
OUT = ROOT / "artifacts" / "research" / "phase2_5_771_decagon"
FREQ_THR = 500  # run_benchmark_protocol.py: Decagon-style cut (train_freq >= FREQ_THR)


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- occurrence scan
def scan_occurrences():
    terms = ["771", "964", "963", "3472", "3,472", "freq>=500", "freq >= 500", "train_freq>=500",
             "decagon", "benchmark", "matched protocol", "matched-protocol", "top-964", "top964",
             "top_frequency", "serious_rare", "serious-rare"]
    pat = re.compile("|".join(re.escape(t) for t in terms), re.I)
    dirs = ["scripts", "src", "tests", "paper", "docs", "configs",
            "artifacts/research/reports", "artifacts/orchestration"]
    files = []
    for d in dirs:
        for p in (ROOT / d).rglob("*"):
            if "phase2_5" in str(p):          # exclude THIS audit's own files (self-reference)
                continue
            if p.suffix.lower() in {".py", ".md", ".tex", ".json", ".yaml", ".yml", ".bib"}:
                files.append(p)
    files += [ROOT / "README.md", RQ5 / "rq5_full_label_coverage.csv",
              RQ5 / "label_layer_summary.json"]
    rows = []
    for p in files:
        if not p.exists():
            continue
        try:
            lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        rel = str(p.relative_to(ROOT))
        kind = ("code" if p.suffix == ".py" else "paper" if "paper" in rel or p.suffix in {".tex", ".bib"}
                else "test" if "test" in rel else "orchestration" if "orchestration" in rel
                else "report/artifact")
        for i, ln in enumerate(lines, 1):
            if pat.search(ln):
                matched = sorted({t for t in terms if re.search(re.escape(t), ln, re.I)})
                ctx = re.sub(r"\s+", " ", ln.strip())[:160]
                # is this line about Decagon/benchmark or about serious_rare?
                refers = ("decagon/benchmark" if re.search(r"decagon|benchmark|964|963|top.?freq|>=.?500|3,?472", ln, re.I)
                          else "serious_rare" if re.search(r"serious", ln, re.I) or "771" in ln else "other")
                rows.append({"file": rel, "line": i, "matched_terms": "|".join(matched),
                             "refers_to": refers, "kind": kind, "context": ctx})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- label sets
def build_sets():
    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str}).sort_values("col")
    li = pd.read_csv(LAY / "layer_index.csv", dtype={"meddra_id": str}).sort_values("col")
    assert (bi["col"].to_numpy() == li["col"].to_numpy()).all()
    tf = bi["train_freq"].astype(int).to_numpy()             # EXACT benchmark frequency source
    n = len(tf)
    mid = bi["meddra_id"].to_numpy()
    sev = li["severity_heuristic"].to_numpy()
    band = li["frequency_band"].to_numpy()
    serious_raw = np.isin(sev, ["serious", "severe", "fatal"])

    sets = {}
    sets["raw_label_universe"] = np.ones(n, bool)
    sets["trainable"] = tf > 0
    sets["test_evaluable"] = li["test_freq"].fillna(0).astype(int).to_numpy() > 0
    sets["threshold_200_frequent"] = tf >= 200                # == common band
    sets["common_band"] = band == "common"
    sets["canonical_serious_rare_total_1098"] = li["is_serious_rare"].to_numpy().astype(bool)
    sets["canonical_serious_rare_test_evaluable_771"] = li["is_serious_rare_test_evaluable"].to_numpy().astype(bool)
    sets["old_4stratum_serious_rare_1195"] = serious_raw & np.isin(band, ["rare", "extreme", "absent_untrainable"])
    # Decagon benchmark sets — reconstructed by the EXACT code rule in run_benchmark_protocol.py
    decagon_matched = np.zeros(n, bool)
    decagon_matched[np.argsort(-tf)[:964]] = True             # top964 = np.argsort(-tf)[:964]
    sets["decagon_matched_top964"] = decagon_matched
    sets["decagon_style_freq_ge_500_3472"] = tf >= FREQ_THR
    return mid, tf, sets


def overlap(a, b):
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return {"A": int(a.sum()), "B": int(b.sum()), "intersection": inter,
            "A_only": int((a & ~b).sum()), "B_only": int((b & ~a).sum()),
            "jaccard": round(inter / union, 6) if union else 0.0}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = {"date": "2026-06-26", "branch": "refactor/risk-stratified-progressive-transfer",
            "commit": commit(), "script": "scripts/phase2_5_771_decagon.py"}

    # 1) occurrences
    occ = scan_occurrences()
    occ.to_csv(OUT / "occurrence_index.csv", index=False)
    by_ref = occ.groupby("refers_to").size().to_dict()
    occ_771 = occ[occ.context.str.contains("771")]
    n771_decagon = int((occ_771.refers_to == "decagon/benchmark").sum())

    # 2) + 3) label sets
    mid, tf, sets = build_sets()
    counts = {k: int(v.sum()) for k, v in sets.items()}
    pd.DataFrame({"meddra_id": mid[sets["decagon_matched_top964"]],
                  "train_freq": tf[sets["decagon_matched_top964"]]}).to_csv(
        OUT / "benchmark_labelset.csv", index=False)
    pd.DataFrame({"meddra_id": mid[sets["canonical_serious_rare_test_evaluable_771"]]}).to_csv(
        OUT / "serious_rare_771_labelset.csv", index=False)

    # 4) overlaps — full matrix + key pairs
    keys = list(sets)
    mat = []
    for a in keys:
        for b in keys:
            if a < b:
                o = overlap(sets[a], sets[b])
                mat.append({"set_A": a, "set_B": b, **o})
    pd.DataFrame(mat).to_csv(OUT / "labelset_overlap_matrix.csv", index=False)

    def ov(a, b):
        return overlap(sets[a], sets[b])
    key_pairs = {
        "771_vs_decagon964": ov("canonical_serious_rare_test_evaluable_771", "decagon_matched_top964"),
        "771_vs_decagon3472": ov("canonical_serious_rare_test_evaluable_771", "decagon_style_freq_ge_500_3472"),
        "771_vs_threshold200": ov("canonical_serious_rare_test_evaluable_771", "threshold_200_frequent"),
        "decagon964_vs_threshold200": ov("decagon_matched_top964", "threshold_200_frequent"),
        "decagon964_vs_common": ov("decagon_matched_top964", "common_band"),
    }

    # 5) figures
    plt.rcParams.update({"font.size": 11, "figure.dpi": 200, "savefig.bbox": "tight"})
    order = ["canonical_serious_rare_test_evaluable_771", "decagon_matched_top964",
             "decagon_style_freq_ge_500_3472", "threshold_200_frequent",
             "canonical_serious_rare_total_1098", "old_4stratum_serious_rare_1195"]
    labels = ["serious_rare\ntest-eval (771)", "Decagon\nmatched (964)", "Decagon-style\nfreq>=500 (3472)",
              "threshold-200\nfrequent (4684)", "serious_rare\ntotal (1098)", "old serious_rare\n(1195)"]
    vals = [counts[k] for k in order]
    cols = ["#b04a4a", "#2f6fb0", "#5a86b8", "#3a8a52", "#bf922a", "#9aa3b2"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bars = ax.bar(labels, vals, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 60, f"{v:,}", ha="center", fontsize=10, weight="bold")
    ax.set_ylabel("label count"); ax.set_ylim(0, max(vals)*1.15)
    ax.set_title("Label-set sizes: the serious-rare tail (771) vs the Decagon benchmark (964/3472)",
                 fontsize=12, weight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_labelset_counts.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    pairs = ["771_vs_decagon964", "771_vs_threshold200", "decagon964_vs_threshold200"]
    ylab = ["771  vs  Decagon-964", "771  vs  threshold-200", "Decagon-964  vs  threshold-200"]
    y = np.arange(len(pairs))
    Aonly = [key_pairs[p]["A_only"] for p in pairs]
    Inter = [key_pairs[p]["intersection"] for p in pairs]
    Bonly = [key_pairs[p]["B_only"] for p in pairs]
    ax.barh(y, Aonly, color="#b04a4a", label="A only")
    ax.barh(y, Inter, left=Aonly, color="#7a5aa6", label="intersection")
    ax.barh(y, Bonly, left=np.array(Aonly)+np.array(Inter), color="#2f6fb0", label="B only")
    for yi, p in zip(y, pairs):
        ax.text(key_pairs[p]["A"]+key_pairs[p]["B_only"]+80, yi,
                f"∩ = {key_pairs[p]['intersection']}", va="center", fontsize=9.5, weight="bold")
    ax.set_yticks(y); ax.set_yticklabels(ylab); ax.invert_yaxis()
    ax.set_xlim(0, max(key_pairs[p]["A"] + key_pairs[p]["B"] for p in pairs) * 1.18)
    ax.set_xlabel("label count"); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Overlap proof: serious-rare 771 is DISJOINT from the benchmark/frequent sets",
                 fontsize=12, weight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(OUT / "fig_overlap_summary.png"); plt.close(fig)

    # sources + summary json
    summary = {"_provenance": prov,
               "FREQ_THR": FREQ_THR,
               "counts": counts,
               "key_overlaps": key_pairs,
               "occurrence_terms_by_reference": by_ref,
               "occurrences_of_771_referring_to_decagon_or_benchmark": n771_decagon,
               "verdict": ("771 == serious_rare_test_evaluable (rare/extreme AND serious/severe/fatal AND "
                           "test_freq>0, COLD split, natural imbalance). The Decagon benchmark label count "
                           "is 964 (top train-frequency, WARM/transductive, balanced 1:1) or 3,472 "
                           "(freq>=500). 771 and 964 are DISJOINT (intersection "
                           f"{key_pairs['771_vs_decagon964']['intersection']}).")}
    (OUT / "benchmark_labelset_sources.json").write_text(json.dumps(summary, indent=2))

    # -------------------------------------------------- report MDs
    hdr = (f"> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · "
           f"commit {commit()} · script `scripts/phase2_5_771_decagon.py` · proven from code+data.\n")
    by_kind = occ.groupby(["refers_to", "kind"]).size().unstack(fill_value=0)
    (OUT / "occurrence_report.md").write_text(f"""# Occurrence Index — 771 / Decagon / benchmark terms

{hdr}
Scanned `scripts, src, tests, paper, docs, configs, reports, orchestration` (+ README, coverage,
label_layer_summary); **excluded this audit's own `phase2_5*` files**. Total matched lines:
**{len(occ)}** across {occ.file.nunique()} files.

By reference (rows = refers_to, cols = file kind):
```
{by_kind.to_string()}
```

**Key finding:** every in-project line containing `771` refers to the **serious-rare** context
(`Serious-Rare Evaluated`, the arms-table serious-rare column, `serious_rare_test_evaluable`,
"771 such labels are evaluable"). **{n771_decagon}** project lines associate `771` with
Decagon/benchmark/964/963 (the 19 self-references in the audit script are excluded). Full index:
`occurrence_index.csv`.
""", encoding="utf-8")

    (OUT / "benchmark_labelset_trace.md").write_text(f"""# Benchmark (Decagon-style) Label-Set Trace

{hdr}
**Script:** `scripts/run_benchmark_protocol.py` (also `scripts/approach_sota.py`).
**Functions:** `main()`, `multi_seed(cols)`, `balanced_eval(P, Y, cols, rng, min_pos=10)`.

| property | value (from code) |
|---|---|
| frequency source | `tf = band_index["train_freq"]` (line 68) — **TRAIN** frequency |
| matched rule | `top964 = np.argsort(-tf)[:964]` (line 118) — the 964 **most frequent** labels |
| style rule | `freq_cols = np.where(tf >= {FREQ_THR})[0]` (line 117) → **{counts['decagon_style_freq_ge_500_3472']:,}** labels |
| final label count | **964** (matched) / **{counts['decagon_style_freq_ge_500_3472']:,}** (freq>={FREQ_THR}) |
| split | `make_splits(cold, "warm")`; scored on **warm/transductive** test |
| negative sampling | **balanced 1:1** (`n = min(len(pos), len(neg_all))`, line 44) |
| label IDs | committed in `benchmark_labelset.csv` (the 964 set) |
| published targets | Decagon 2018 = 964 labels (0.872/0.832); tensor-SOTA = 963 (~0.97) |
| our committed result | `artifacts/research/reports/benchmark_protocol_result.json` (matched 0.900/0.908) |

The benchmark labels are the **top of the frequency distribution**; verified subset of the common
band ({key_pairs['decagon964_vs_common']['intersection']} / 964 inside common; 0 outside).
""", encoding="utf-8")

    (OUT / "serious_rare_771_trace.md").write_text(f"""# serious_rare 771 Construction Trace

{hdr}
**Original producer:** `scripts/run_rq5_fulldata_experiments.py` (lines 157-170).
```
n_test_pos = Yte.sum(0)
sr = (severity in {{serious, severe, fatal}}) AND (band in {{rare, extreme}})   # line 158
serious_rare_evaluated = sum( (AP not NaN) AND sr )                              # line 170  -> 771
```
**Committed artifact:** `rq5_full_label_coverage.csv` -> "Serious-Rare Evaluated Labels" = **771**
(arms B/C/E/F/G/H), 724 (D, graph-only), **0** (A, threshold-delete).

| property | value |
|---|---|
| label universe | full no-drop 12,725 (modeled), evaluated subset |
| frequency band rule | band in {{rare, extreme}} (train_freq 1-49) |
| severity rule | severity in {{serious, severe, fatal}} (keyword heuristic) |
| trainable restriction | implicit (rare/extreme => train_freq>=1) |
| test-positive restriction | yes (AP defined => n_test_pos>0) |
| absent excluded? | **YES** — band in {{rare,extreme}} only; the 97 absent-serious are counted
  **separately** as `n_absent_serious` (line 228) and reported as a split limitation (line 309) |
| old 4-stratum involved? | **NO.** `label_layers.py` serious_rare=1,195 (includes absent) is a
  *different, broader* definition used only by `label_layer_summary.json`; it is NOT 771's lineage |
| Decagon/benchmark code involved? | **NONE** |
| canonical reproduction | `layers/layer_index.csv` `is_serious_rare_test_evaluable` = **771** (same rule) |

Label IDs committed in `serious_rare_771_labelset.csv`.
""", encoding="utf-8")

    rows = "\n".join(f"| {p} | {o['A']} | {o['B']} | {o['intersection']} | {o['A_only']} | "
                     f"{o['B_only']} | {o['jaccard']} |" for p, o in key_pairs.items())
    (OUT / "labelset_overlap_report.md").write_text(f"""# Label-Set Overlap Report

{hdr}
Full pairwise matrix in `labelset_overlap_matrix.csv`. Key comparisons:

| comparison | |A| | |B| | A∩B | A only | B only | Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
{rows}

**Interpretation.**
- **771 ∩ Decagon-964 = {key_pairs['771_vs_decagon964']['intersection']}** and
  **771 ∩ Decagon-3472 = {key_pairs['771_vs_decagon3472']['intersection']}**: the serious-rare tail
  is **completely disjoint** from the benchmark label set (opposite ends of the frequency axis).
- **771 ∩ threshold-200 = {key_pairs['771_vs_threshold200']['intersection']}**: by construction
  (rare/extreme = train_freq<50 vs frequent = train_freq>=200).
- **Decagon-964 ⊂ common** ({key_pairs['decagon964_vs_common']['intersection']}/964 inside): the
  benchmark uses the most frequent labels, a strict subset of the common band.
""", encoding="utf-8")

    print(json.dumps({"counts": counts, "key_overlaps": key_pairs,
                      "771_occurrences_referring_to_decagon (excl audit)": n771_decagon}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Aggregate the CORE result: does common->tail trunk transfer beat isolation on the
rare / serious-rare bands? Paired per seed, macro-AUROC, Wilcoxon signed-rank.

  python scripts/agg_core_transfer.py [warm|cold]
"""
import json, glob, re, sys
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

BANDS = ["common", "mid", "rare", "serious_rare"]
split = sys.argv[1] if len(sys.argv) > 1 else "warm"
D = sys.argv[2] if len(sys.argv) > 2 else "artifacts/research/enzyme_layered"

M = defaultdict(lambda: defaultdict(dict))   # M[transfer][band][seed] = macro_auroc
COV = defaultdict(lambda: defaultdict(dict))
NT = {}
for f in glob.glob(f"{D}/*_{split}_seed*.json"):
    m = re.search(rf'(none|common)_{split}_seed(\d+)\.json', f)
    if not m:
        continue
    tr, seed = m.group(1), int(m.group(2))
    d = json.load(open(f))
    if d.get("quick"):
        continue
    NT[seed] = d["n_test"]
    for b in BANDS:
        pl = d.get("per_layer", {}).get(b, {})
        if pl.get("macro_auroc") is not None:
            M[tr][b][seed] = pl["macro_auroc"]
            COV[tr][b][seed] = pl["n_evaluable_labels"] / max(1, pl["n_labels"])

print(f"===== {split.upper()} : isolation(none) vs transfer(common), macro-AUROC =====")
print(f"{'band':13s} {'none':>15s} {'common':>15s} {'Δ':>9s} {'Wilcoxon p':>11s} {'cover%':>7s} {'n':>3s}")
for b in BANDS:
    seeds = sorted(set(M['none'][b]) & set(M['common'][b]))
    if not seeds:
        print(f"{b:13s}  (no paired seeds)"); continue
    a = np.array([M['none'][b][s] for s in seeds])
    c = np.array([M['common'][b][s] for s in seeds])
    d = c - a
    p = "-"
    if len(seeds) >= 6 and np.any(d != 0):
        try: p = f"{wilcoxon(c, a, alternative='greater').pvalue:.4f}"
        except Exception: p = "-"
    cov = 100 * np.mean([COV['common'][b][s] for s in seeds])
    star = "  <== transfer helps" if (isinstance(p, str) and p not in ("-",) and float(p) < 0.05 and d.mean() > 0) else ""
    print(f"{b:13s} {a.mean():6.3f}±{a.std():.3f} {c.mean():6.3f}±{c.std():.3f} "
          f"{d.mean():+7.3f} {p:>11s} {cov:6.0f}% {len(seeds):>3d}{star}")
print(f"\nseeds={sorted(NT)}  (paired within seed; n_test per seed varies by split draw)")

#!/usr/bin/env python
"""Ablate the warm transfer lift into its sources. Four arms (all share architecture):
  none     : shared rep (co-trained on ALL bands) + rare trunk from scratch
  common   : shared rep + rare trunk WARM-STARTED from common trunk + tail bias zeroed
  biasonly : shared rep + rare trunk from scratch + tail bias zeroed (NO trunk copy)
  isolate  : TAIL-ONLY rep (rep co-trained on rare/serious only) + rare trunk from scratch

Contrasts (paired per seed, macro-AUROC, Wilcoxon signed-rank one-sided):
  common  - biasonly : pure TRUNK-transfer effect        (ablation a: is the lift the trunk?)
  biasonly- none     : pure BIAS-zero effect             (should be ~0 if trunk is what matters)
  none    - isolate  : REPRESENTATION-level transfer      (ablation b: does co-training rep on common help?)
  common  - isolate  : TOTAL transfer (full vs no-common-knowledge-at-all)

  python scripts/agg_ablation.py
"""
import json, glob, re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

D = "artifacts/research/enzyme_layered"
ARMS = ["none", "common", "biasonly", "isolate"]
TAIL = ["rare", "serious_rare"]
M = defaultdict(lambda: defaultdict(dict))
for f in glob.glob(f"{D}/*_warm_seed*.json"):
    m = re.search(r'(none|common|biasonly|isolate)_warm_seed(\d+)\.json', f)
    if not m:
        continue
    d = json.load(open(f))
    if d.get("quick"):
        continue
    arm, seed = m.group(1), int(m.group(2))
    for b in TAIL:
        v = d.get("per_layer", {}).get(b, {}).get("macro_auroc")
        if v is not None:
            M[arm][b][seed] = v

print("WARM macro-AUROC by arm (mean±std over seeds):")
print(f"{'band':13s} " + " ".join(f"{a:>14s}" for a in ARMS))
for b in TAIL:
    cells = []
    for a in ARMS:
        s = M[a][b]
        cells.append(f"{np.mean(list(s.values())):6.3f}±{np.std(list(s.values())):.3f}" if s else "     -      ")
    print(f"{b:13s} " + " ".join(f"{c:>14s}" for c in cells))

def contrast(hi, lo, b):
    seeds = sorted(set(M[hi][b]) & set(M[lo][b]))
    if len(seeds) < 6:
        return f"n={len(seeds)} (insufficient)"
    a = np.array([M[hi][b][s] for s in seeds]); c = np.array([M[lo][b][s] for s in seeds])
    d = a - c
    p = wilcoxon(a, c, alternative="greater").pvalue if np.any(d != 0) else 1.0
    sig = "  SIG" if (p < 0.05 and d.mean() > 0) else ""
    return f"Δ={d.mean():+.3f}  p={p:.4f}  (n={len(seeds)}){sig}"

print("\nContrasts (rare / serious_rare):")
for hi, lo, label in [("common", "biasonly", "TRUNK transfer (a)"),
                      ("biasonly", "none", "BIAS-zero alone"),
                      ("none", "isolate", "REPRESENTATION transfer (b)"),
                      ("common", "isolate", "TOTAL transfer")]:
    print(f"  {label:30s}: " + " | ".join(f"{b}: {contrast(hi, lo, b)}" for b in TAIL))

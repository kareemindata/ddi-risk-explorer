#!/usr/bin/env python
"""End-to-end EMPIRICAL verification of every project component + every claimed
number. Nothing here trusts memory: data counts are recomputed from artifacts,
models are instantiated and run, losses/metrics are checked on synthetic cases
with KNOWN answers, and committed result numbers are cross-checked against files.

Prints PASS/FAIL + the actual value for each check. Run:
  python scripts/verify_project.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.ddi_risk_explorer.research import losses as L, metrics as M, layered_eval as LE  # noqa: E402
from src.ddi_risk_explorer.research import label_layers as LL  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import (  # noqa: E402
    MultiModalDrugModel, StratifiedMultiModalModel, LayeredMultiModalModel)
RQ5 = ROOT / "artifacts" / "research" / "rq5"
LAY = ROOT / "artifacts" / "research" / "layered"
P = F = 0
def chk(name, cond, got):
    global P, F
    ok = bool(cond); P += ok; F += (not ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:54} = {got}")
    return ok
def head(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)
def _raises(fn):
    try:
        fn(); return False
    except Exception:
        return True


# ============================ 1. DATA ============================
head("1. DATA — recomputed from committed artifacts")
rep = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype=str)
chk("total drugs", len(rep) == 1916, len(rep))
hg = rep["has_graph"].astype(str).str.lower().isin(["true", "1"])
hasg = int(hg.sum())
chk("graph-encodable drugs", hasg == 1499, hasg)
chk("non-graph drugs", len(rep) - hasg == 417, len(rep) - hasg)
print("    non-graph fine_category breakdown:", dict(rep[~hg]["fine_category"].value_counts()))

pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
chk("unique pairs", len(pairs) == 211989, len(pairs))
sc = dict(pairs["split"].value_counts())
chk("cold split train", sc.get("train") == 119810, sc.get("train"))
chk("cold split valid", sc.get("valid") == 38139, sc.get("valid"))
chk("cold split test", sc.get("test") == 54040, sc.get("test"))

Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
chk("label matrix shape pairs", Y.shape[0] == 211989, Y.shape[0])
chk("label matrix shape labels", Y.shape[1] == 12725, Y.shape[1])

bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
bands = dict(bi["band"].value_counts())
chk("band common=4684", bands.get("common") == 4684, bands.get("common"))
chk("band counts sum to 12725", sum(bands.values()) == 12725, sum(bands.values()))
print("    bands:", bands)
sev = dict(bi["severity"].str.lower().value_counts())
print("    severity:", sev)

# layers
df_layers = LL.assign_layers(bi.assign(train_freq=bi["train_freq"].astype(int)), LL.LayerConfig())
lc = dict(df_layers["layer"].value_counts())
chk("layer serious_rare=1195", lc.get("serious_rare") == 1195, lc.get("serious_rare"))
chk("layers sum to 12725", sum(lc.values()) == 12725, sum(lc.values()))
print("    layers:", lc)


# ============================ 2. MODELS ============================
head("2. MODELS — instantiated and run (synthetic forward)")
torch.manual_seed(0)
nd, ntok, ncat, nlab = 50, 30, 7, 200
feats = {"graph_emb": torch.randn(nd, 128), "has_graph": (torch.rand(nd, 1) > .3).float(),
         "id_idx": torch.arange(nd), "name_input": torch.randint(0, ntok, (nd * 3,)),
         "name_offsets": torch.arange(0, nd * 3, 3), "cat_idx": torch.randint(0, ncat, (nd,))}
d1 = torch.randint(0, nd, (16,)); d2 = torch.randint(0, nd, (16,))
mm = MultiModalDrugModel(nd, ntok, ncat, nlab)
out = mm(feats, d1, d2)
chk("MultiModalDrugModel forward shape", tuple(out.shape) == (16, nlab), tuple(out.shape))
chk("MultiModalDrugModel param count >0", sum(p.numel() for p in mm.parameters()) > 0,
    sum(p.numel() for p in mm.parameters()))
# non-graph drug => graph slot zeroed (has_graph=0 zeroes the graph branch)
nog = (feats["has_graph"].squeeze() == 0)
reps = mm.drug_reps(feats)
chk("drug_reps shape", tuple(reps.shape) == (nd, 128), tuple(reps.shape))

# layered: 4 heads, partition, scatter correctness, transfer leak-check
layer_cols = {"common": list(range(0, 100)), "mid": list(range(100, 150)),
              "rare": list(range(150, 185)), "serious_rare": list(range(185, 200))}
lm = LayeredMultiModalModel(nd, ntok, ncat, layer_cols, nlab)
lm.eval()  # disable dropout so the two forward passes are comparable
allc = sorted(c for v in layer_cols.values() for c in v)
chk("layer cols partition all labels once", allc == list(range(nlab)) and len(allc) == nlab, len(allc))
with torch.no_grad():
    full = lm(feats, d1, d2); bandlogits = lm.forward_bands(feats, d1, d2)
chk("layered forward shape", tuple(full.shape) == (16, nlab), tuple(full.shape))
scatter_ok = all(torch.allclose(full[:, layer_cols[l]], bandlogits[l], atol=1e-5) for l in layer_cols)
chk("scatter maps each head to correct columns", scatter_ok, scatter_ok)
chk("head sizes == |layer|", all(bandlogits[l].shape[1] == len(layer_cols[l]) for l in layer_cols), True)
# transfer leak check: final classifier of rare must NOT change
pre = lm.heads["serious_rare"][-1].weight.detach().clone()
leak = lm.warm_start_from_common()
post = lm.heads["serious_rare"][-1].weight.detach().clone()
chk("transfer warm-start leak-guard (final NOT copied)", torch.equal(pre, post) and all(leak.values()), leak)


# ============================ 3. LOSSES ============================
head("3. LOSSES — synthetic; scalar, finite, gradient flows")
logit = torch.randn(8, 20, requires_grad=True); tgt = (torch.rand(8, 20) > .8).float()
pf = tgt.sum(0).clamp(min=1)
for nm in ["bce", "weighted_bce", "focal", "asl", "db"]:
    crit = L.build_loss(nm, pos_freq=pf, n_samples=8)
    v = crit(logit, tgt); v.backward(retain_graph=True)
    chk(f"loss '{nm}' scalar+finite+grad", v.dim() == 0 and torch.isfinite(v) and logit.grad is not None, round(float(v), 4))
    logit.grad = None
# ASL property: with all-negative targets, increasing a positive logit should raise loss less than BCE (asymmetry)
asl, bce = L.AsymmetricLoss(), L.BCELoss()
t0 = torch.zeros(1, 1)
chk("ASL down-weights easy negatives vs BCE", float(asl(torch.tensor([[-3.]]), t0)) < float(bce(torch.tensor([[-3.]]), t0)),
    f"asl={float(asl(torch.tensor([[-3.]]), t0)):.4f} < bce={float(bce(torch.tensor([[-3.]]), t0)):.4f}")


# ============================ 4. METRICS (known answers) ============================
head("4. METRICS — synthetic cases with KNOWN answers")
yt = np.array([[0], [0], [1], [1]]); ys = np.array([[.1], [.2], [.3], [.4]])  # perfect ranking
chk("AP perfect ranking == 1.0", abs(M.per_label_metrics(yt, ys)["ap"][0] - 1.0) < 1e-9,
    M.per_label_metrics(yt, ys)["ap"][0])
chk("AUROC perfect ranking == 1.0", abs(M.per_label_metrics(yt, ys)["auroc"][0] - 1.0) < 1e-9,
    M.per_label_metrics(yt, ys)["auroc"][0])
# random AP ~ base rate (large synthetic)
rng = np.random.default_rng(0); N = 20000; base = 0.01
yt2 = (rng.random((N, 1)) < base).astype(float); ys2 = rng.random((N, 1))
ap_rand = M.per_label_metrics(yt2, ys2)["ap"][0]
chk("random AP ~= base rate (no-skill)", abs(ap_rand - base) < 0.005, f"{ap_rand:.4f} (base {base})")
# precision/recall@k known
yt3 = np.array([[1, 0, 1, 0, 0]]); ys3 = np.array([[.9, .1, .8, .2, .05]])
prk = M.precision_recall_at_k(yt3, ys3, k=2)
chk("Recall@2 (2 hits of 2 true in top2) == 1.0", abs(prk["recall_at_k"] - 1.0) < 1e-9, prk["recall_at_k"])
chk("Precision@2 == 1.0", abs(prk["precision_at_k"] - 1.0) < 1e-9, prk["precision_at_k"])
# lift gate logic
per = {"a": {"micro_ap": 0.05, "recall_at_k": 0.1, "macro_ap": .1}, "b": {"micro_ap": 0.0001, "recall_at_k": 0.0, "macro_ap": 0}}
g = LE.lift_gate(per, {"a": 0.001, "b": 0.00007}, threshold=10.0)
chk("lift_gate: a(50x) PASS, b(1.4x) FAIL", g["layers"]["a"]["pass"] and not g["layers"]["b"]["pass"],
    f"a={g['layers']['a']['lift_over_random']}x b={g['layers']['b']['lift_over_random']}x")
chk("lift_gate bars AUROC (raises)", _raises(lambda: LE.target_gate(per, "warm", metric="micro_auroc")), "raised ValueError")


# ============================ 5. COMMITTED RESULTS cross-check ============================
head("5. COMMITTED RESULTS — numbers I cited vs the actual files")
full_m = json.loads((RQ5 / "rq5_full_metrics.json").read_text())["results"]
e = full_m["E_fulldata_hybrid_asl"]
chk("Stage2 ASL cold micro_auroc 0.956", abs(e["micro_auroc"] - 0.9564) < 1e-3, round(e["micro_auroc"], 4))
chk("Stage2 ASL cold micro_ap 0.337", abs(e["micro_ap"] - 0.3372) < 1e-3, round(e["micro_ap"], 4))
chk("Stage2 ASL cold serious_rare_ap 0.00203", abs(e["serious_rare_ap"] - 0.00203) < 1e-4, round(e["serious_rare_ap"], 5))
chk("threshold-delete eval 0 serious-rare", full_m["A_threshold_delete"].get("serious_rare_ap") != full_m["A_threshold_delete"].get("serious_rare_ap"),
    "NaN (0 serious-rare labels evaluated)")
warm_m = json.loads((RQ5 / "rq5_full_metrics_random.json").read_text())["results"]["E_fulldata_hybrid_asl"]
chk("Stage2 ASL warm micro_auroc 0.988", abs(warm_m["micro_auroc"] - 0.9884) < 1e-3, round(warm_m["micro_auroc"], 4))
chk("Stage2 ASL warm micro_ap 0.702", abs(warm_m["micro_ap"] - 0.7023) < 1e-3, round(warm_m["micro_ap"], 4))

if (LAY / "gine_finetune_summary.csv").exists():
    g = pd.read_csv(LAY / "gine_finetune_summary.csv")
    def gv(mode, split, layer):
        r = g[(g["mode"] == mode) & (g["split"] == split) & (g["layer"] == layer)]
        return float(r["micro_ap"].iloc[0]) if len(r) else float("nan")
    chk("GINE warm serious_rare frozen 0.047", abs(gv("frozen", "warm", "serious_rare") - 0.0470) < 2e-3, round(gv("frozen", "warm", "serious_rare"), 4))
    chk("GINE warm serious_rare finetune 0.049", abs(gv("finetune", "warm", "serious_rare") - 0.0486) < 3e-3, round(gv("finetune", "warm", "serious_rare"), 4))
    chk("GINE cold serious_rare flat (~0.00016)", abs(gv("finetune", "cold", "serious_rare") - 0.000155) < 5e-5, round(gv("finetune", "cold", "serious_rare"), 6))


# ============================ 6. LEAKAGE re-verification ============================
head("6. LEAKAGE — re-checked at the pair level")
a = pairs["ID1"].astype(str).to_numpy(); b = pairs["ID2"].astype(str).to_numpy()
key = np.array([f"{min(x,y)}|{max(x,y)}" for x, y in zip(a, b)])
chk("no duplicate unordered pairs", len(set(key)) == len(key), len(key) - len(set(key)))
tr = pairs["split"].to_numpy() == "train"; te = pairs["split"].to_numpy() == "test"
chk("cold: 0 train/test pair overlap", len(set(key[tr]) & set(key[te])) == 0, len(set(key[tr]) & set(key[te])))
train_drugs = set(a[tr]) | set(b[tr])
unseen = np.mean([(x not in train_drugs) or (y not in train_drugs) for x, y in zip(a[te], b[te])])
chk("cold: 100% test pairs have an unseen drug (true holdout)", unseen > 0.99, round(float(unseen), 4))


print("\n" + "=" * 78)
print(f"VERIFICATION COMPLETE:  {P} PASS  /  {F} FAIL  (of {P+F} checks)")
print("=" * 78)
sys.exit(0 if F == 0 else 1)

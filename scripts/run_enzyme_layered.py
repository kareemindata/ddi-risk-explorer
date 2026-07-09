#!/usr/bin/env python
"""Enzyme-layered DDI experiment: the frequency layers + a 5th ENZYME layer.

Extends the layered framework (scripts/run_layered_experiment.py) with a
mechanism-grounded enzyme head (see research/enzyme_layer.py). The scientific
question is the core claim, tested honestly:

    Does knowledge from the data-rich ENZYME layer transfer to help the
    data-poor RARE / SERIOUS_RARE layers detect their adverse-event signals?

We hold the architecture fixed (EnzymeAwareLayeredModel: shared no-drop
multi-modal rep -> parallel common/mid/rare/serious_rare heads + one enzyme head,
per-layer ASL) and vary ONLY the transfer SOURCE that seeds the rare/serious_rare
trunk after the phase-1 warm-up:

    * none    : no transfer                      (arm B baseline)
    * common  : common-head trunk -> rare tail   (arm C: the original invention)
    * enzyme  : enzyme-head trunk  -> rare tail   (the new mechanism-grounded layer)

Frequency layers are ALWAYS scored on the real (gold) TWOSIDES labels, so the
comparison is on gold signal regardless of the (weak, mechanism-derived) enzyme
target. Warm (seen-drug) + cold (unseen-drug) splits, multi-seed, AP-gated.

Examples
  python scripts/run_enzyme_layered.py --quick --transfers none,common,enzyme --splits warm
  python scripts/run_enzyme_layered.py --transfers none,common,enzyme --seeds 42,123,456 --splits cold,warm
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import run_layered_experiment as RLE                                         # noqa: E402
from src.ddi_risk_explorer.research import layered_eval as LE               # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig            # noqa: E402
from src.ddi_risk_explorer.research.enzyme_layer import (                    # noqa: E402
    build_enzyme_features, pair_mechanism_target)
from src.ddi_risk_explorer.research.multimodal import EnzymeAwareLayeredModel  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "enzyme_layered"
SC = ROOT / "artifacts" / "research" / "strict_cold_split"
TRANSFERS = ("none", "common", "enzyme", "biasonly", "isolate")
COLD_RATIOS = (0.70, 0.15)      # A_70_15_15 label_blind_random (the strict-cold reference)
WARM_SEED_BASE = 20240


def load_drug_universe():
    """Drug frame (rxnorm_id, product_type, has_valid_graph) for the strict-cold partition."""
    dp = pd.read_csv(SC / "strict_cold_drug_partitions.csv", dtype={"drug_id": str})
    return dp.rename(columns={"drug_id": "rxnorm_id"})[["rxnorm_id", "product_type", "has_valid_graph"]]


def load_benchmark_cols():
    """Y-column indices of the 964 Decagon-comparable common side-effect labels
    (artifacts/research/phase2_5_771_decagon/benchmark_labelset.csv), for the fair
    head-to-head vs Decagon (AUROC / AUPRC / AP@50)."""
    bl = pd.read_csv(ROOT / "artifacts/research/phase2_5_771_decagon/benchmark_labelset.csv",
                     dtype={"meddra_id": str})
    bi = pd.read_csv(ROOT / "artifacts/research/rq5/rq5_full_label_band_index.csv",
                     dtype={"meddra_id": str})
    cols = bi[bi.meddra_id.isin(set(bl.meddra_id))]["col"].astype(int).tolist()
    return sorted(cols)


def partition_drugs(drugs, mode, ratios, seed):
    """VERBATIM from scripts/phase3_5_build_strict_cold_split.py — drug-disjoint
    partition (reproduces the canonical strict-cold split exactly: seed 123 -> 100% match)."""
    ftr, fva = ratios
    rng = np.random.default_rng(seed)
    part = {}

    def assign(ids):
        ids = list(ids); rng.shuffle(ids)
        n = len(ids); ntr = int(round(n * ftr)); nva = int(round(n * fva))
        for k, d in enumerate(ids):
            part[d] = "train" if k < ntr else ("valid" if k < ntr + nva else "test")

    if mode == "label_blind_random":
        assign(drugs["rxnorm_id"].tolist())
    else:
        for _, g in drugs.groupby("product_type"):
            assign(g["rxnorm_id"].tolist())
    return part


def strict_cold_rows(pairs, drugs, seed):
    """Strict cold: a pair enters split s ONLY if BOTH its drugs are partitioned to s;
    cross-partition pairs are WITHHELD (never used). Guarantees both-drugs-unseen at test."""
    part = partition_drugs(drugs, "label_blind_random", COLD_RATIOS, seed)
    p1 = pairs["ID1"].map(part).to_numpy(); p2 = pairs["ID2"].map(part).to_numpy()
    same = p1 == p2
    psplit = np.where(same, p1, "cross_partition_withheld")
    return tuple(np.where(psplit == s)[0] for s in ("train", "valid", "test"))


def onecold_rows(pairs, drugs, seed):
    """One-drug-cold (S1): train on both-train pairs; TEST on pairs with EXACTLY ONE
    drug from the unseen (test) partition and the other from the seen (train) partition
    — the clinically central case: a brand-new drug meeting the known formulary.
    valid = both-valid pairs (same held-out early-stopping set as strict cold)."""
    part = partition_drugs(drugs, "label_blind_random", COLD_RATIOS, seed)
    p1 = pairs["ID1"].map(part).to_numpy(); p2 = pairs["ID2"].map(part).to_numpy()
    train = np.where((p1 == "train") & (p2 == "train"))[0]
    valid = np.where((p1 == "valid") & (p2 == "valid"))[0]
    one_new = ((p1 == "test") & (p2 == "train")) | ((p1 == "train") & (p2 == "test"))
    return train, valid, np.where(one_new)[0]


def warm_rows_full(n_total, seed, ftr=0.70, fva=0.15):
    """Warm (seen-drug) at FULL size: random 70/15/15 of ALL pairs (per-seed). Big test
    fold (~15% of 212k ≈ 32k pairs) so the sparse tail has enough positives to estimate
    AP well — the honest warm headline (comparable to the old full-size warm)."""
    rng = np.random.default_rng(WARM_SEED_BASE + seed)
    perm = rng.permutation(n_total)
    ntr = int(ftr * n_total); nva = int(fva * n_total)
    return perm[:ntr], perm[ntr:ntr + nva], perm[ntr + nva:]


def warm_rows_matched(n_total, sizes, seed):
    """Warm at the SAME (small) sizes as this seed's strict-cold split — only for a
    size-matched paired warm-vs-cold contrast (depresses the tail estimate)."""
    rng = np.random.default_rng(WARM_SEED_BASE + seed)
    perm = rng.permutation(n_total)
    ntr, nva, nte = sizes
    return perm[:ntr], perm[ntr:ntr + nva], perm[ntr + nva:ntr + nva + nte]


def get_rows(split, seed, data, drugs, cold_mode="strict", warm_mode="full"):
    if split == "warm":
        if warm_mode == "full":
            return warm_rows_full(len(data["pairs"]), seed)
        ctr, cva, cte = strict_cold_rows(data["pairs"], drugs, seed)
        return warm_rows_matched(len(data["pairs"]), (len(ctr), len(cva), len(cte)), seed)
    # cold
    if cold_mode == "semi":
        return RLE.make_splits(data["cold"], "cold")   # RQ5 predefined (>=1 unseen)
    if cold_mode == "onecold":
        return onecold_rows(data["pairs"], drugs, seed)  # S1: exactly ONE drug unseen
    return strict_cold_rows(data["pairs"], drugs, seed)  # STRICT: both drugs unseen


def build_enzyme_target(data, device):
    rq5 = ROOT / "artifacts" / "research" / "rq5"
    rep_map = pd.read_csv(rq5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    ez = build_enzyme_features(data["id_vocab"], rep_map, device, ROOT)
    d1 = data["d1"].cpu().numpy(); d2 = data["d2"].cpu().numpy()
    flag = pair_mechanism_target(ez["INH"], ez["SUB"], d1, d2)   # (N_pairs,)
    return ez["coverage"], torch.tensor(flag, device=device)


def train_one(transfer, layer_cols, data, enz_y, tr, va, seed, cfg, quick, device, id_dropout=0.0):
    torch.manual_seed(seed); np.random.seed(seed)
    Y, feats, d1, d2 = data["Y"], data["feats"], data["d1"], data["d2"]
    tf_train = np.asarray(Y[tr].sum(0)).ravel().astype(int)
    n_train = len(tr)
    tcfg = cfg["training"]; batch = tcfg["batch_size"]
    p1, p1pat = (2, 1) if quick else (tcfg["phase1_epochs"], tcfg["phase1_patience"])
    p2, p2pat = (2, 1) if quick else (tcfg["phase2_epochs"], tcfg["phase2_patience"])
    if quick:
        tr = tr[:min(len(tr), 20000)]

    model = EnzymeAwareLayeredModel(len(data["id_vocab"]), data["n_tokens"],
                                    len(RLE.CATEGORIES), layer_cols, Y.shape[1]).to(device)
    if id_dropout > 0:
        # id-dropout in TRAIN + zero id for drugs absent from training pairs at EVAL,
        # so a new drug leans on its structure instead of untrained id noise.
        model.id_dropout = float(id_dropout)
        seen = torch.zeros(model.id_emb.num_embeddings, device=device)
        trt = torch.as_tensor(tr, device=device)
        seen[data["d1"][trt]] = 1.0; seen[data["d2"][trt]] = 1.0
        model.id_seen_mask = seen
    # per-frequency-layer ASL (tuned weights) + enzyme BCE (pos-weighted)
    losses = RLE.make_layer_losses(layer_cols, tf_train, n_train, cfg["loss"], True, device)
    npos = float(enz_y[tr].sum().item()); nneg = len(tr) - npos
    enz_pw = torch.tensor([max(1.0, nneg / max(1.0, npos))], device=device)
    enz_crit = nn.BCEWithLogitsLoss(pos_weight=enz_pw)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])

    # ablation (b): 'isolate' trains ONLY the tail bands (no common/mid/enzyme co-training),
    # so the shared representation never sees common data -> tests representation-level transfer.
    if transfer == "isolate":
        train_bands = {b for b in ("rare", "serious_rare") if b in layer_cols}
        use_enzyme = False
    else:
        train_bands = set(layer_cols.keys())
        use_enzyme = True

    def run_epoch(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx
        tot = 0.0
        for i in range(0, len(order), batch):
            j = order[i:i + batch]; jt = torch.tensor(j, device=device)
            out = model.forward_layers(feats, d1[jt], d2[jt])
            loss = 0.0
            for layer, w_cols in layer_cols.items():
                if layer not in train_bands:
                    continue
                yb = torch.tensor(Y[j][:, w_cols].toarray(), dtype=torch.float32, device=device)
                lcrit, w = losses[layer]; loss = loss + w * lcrit(out[layer], yb)
            if use_enzyme:
                loss = loss + enz_crit(out["enzyme"], enz_y[jt])      # enzyme layer loss
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot

    def phase(maxep, patience):
        best, best_state, bad, ran = float("inf"), None, 0, 0
        for ep in range(maxep):
            run_epoch(tr, True)
            with torch.no_grad():
                vl = run_epoch(va, False)
            ran = ep + 1
            if vl < best - 1e-5:
                best, best_state, bad = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state:
            model.load_state_dict(best_state)
        return ran

    t0 = time.time()
    e1 = phase(p1, p1pat)
    leak = None
    if transfer == "common":
        leak = model.warm_start_from_common(targets=("rare", "serious_rare"))
    elif transfer == "enzyme":
        leak = model.warm_start_from_enzyme(targets=("rare", "serious_rare"))
    elif transfer == "biasonly":
        # ablation (a): zero ONLY the tail final-classifier bias, WITHOUT copying the common
        # trunk. If the lift needs the trunk, this arm should stay near 'none'.
        for t in ("rare", "serious_rare"):
            if t in model.heads and isinstance(model.heads[t][-1], nn.Linear):
                nn.init.zeros_(model.heads[t][-1].bias)
        leak = {"biasonly": True}
    e2 = phase(p2, p2pat)
    return model, {"epochs_p1": e1, "epochs_p2": e2, "transfer": transfer,
                   "transfer_leak_check": leak, "runtime_sec": round(time.time() - t0, 1),
                   "enzyme_pos_weight": round(float(enz_pw.item()), 2)}


def _balanced_bench(Yte, P, bench_cols, min_pos=10, seeds=(1, 2, 3, 4, 5)):
    """Decagon's EXACT protocol on the 964 labels: per label all positives + an equal
    #sampled negatives (balanced 1:1), macro/micro AUROC+AP over negative-sampling seeds.
    This is the ONLY like-for-like number vs the published Decagon (0.872/0.832)."""
    runs = []
    for s in seeds:
        rng = np.random.default_rng(s)
        per_au, per_ap, py, ps = [], [], [], []
        for c in bench_cols:
            yc = Yte[:, c]; pos = np.where(yc == 1)[0]; neg = np.where(yc == 0)[0]
            k = min(len(pos), len(neg))
            if k < min_pos:
                continue
            ps_i = rng.choice(pos, k, replace=False) if len(pos) > k else pos
            ng_i = rng.choice(neg, k, replace=False)
            idx = np.concatenate([ps_i, ng_i]); yb = np.concatenate([np.ones(k), np.zeros(k)])
            sb = P[idx, c]
            per_au.append(roc_auc_score(yb, sb)); per_ap.append(average_precision_score(yb, sb))
            py.append(yb); ps.append(sb)
        py = np.concatenate(py); ps = np.concatenate(ps)
        runs.append({"macro_auroc": float(np.mean(per_au)), "macro_ap": float(np.mean(per_ap)),
                     "micro_auroc": float(roc_auc_score(py, ps)), "micro_ap": float(average_precision_score(py, ps))})
    out = {"n_labels": len(bench_cols), "protocol": "balanced_1to1_decagon"}
    for k in ("macro_auroc", "macro_ap", "micro_auroc", "micro_ap"):
        v = [r[k] for r in runs]; out[k] = float(np.mean(v)); out[k + "_std"] = float(np.std(v))
    return out


def _benchmark_metrics(Yte, P, bench_cols):
    """Decagon-comparable metrics on the 964 common benchmark labels: BOTH the
    balanced-1:1 protocol (like-for-like vs Decagon) AND our harder full-imbalance
    numbers (micro/macro AUROC + AUPRC + AP@50)."""
    yb = Yte[:, bench_cols]; pb = P[:, bench_cols]
    bm = {"n_labels": int(len(bench_cols)), "n_positives": int(yb.sum()),
          "base_rate": float(yb.mean())}
    yf, pf = yb.ravel(), pb.ravel()
    if 0 < yf.sum() < len(yf):
        bm["micro_auroc"] = float(roc_auc_score(yf, pf))
        bm["micro_ap"] = float(average_precision_score(yf, pf))
    aps, aus, ap50 = [], [], []
    n = yb.shape[0]
    for jc in range(yb.shape[1]):
        yj = yb[:, jc]
        if 0 < yj.sum() < len(yj):
            pj = pb[:, jc]
            aps.append(average_precision_score(yj, pj)); aus.append(roc_auc_score(yj, pj))
            top = np.argsort(-pj)[:min(50, n)]
            ap50.append(float(yj[top].mean()))            # precision@50 per label
    if aps:
        bm["macro_ap"] = float(np.mean(aps)); bm["macro_auroc"] = float(np.mean(aus))
        bm["ap_at_50"] = float(np.mean(ap50)); bm["n_evaluable"] = len(aps)
    try:
        bm["balanced"] = _balanced_bench(Yte, P, bench_cols)   # like-for-like vs Decagon
    except Exception as e:
        bm["balanced"] = {"error": str(e)}
    return bm


@torch.no_grad()
def evaluate(model, data, enz_y, te, layer_cols, k, rp, quick, device, bench_cols=None):
    Y, feats, d1, d2 = data["Y"], data["feats"], data["d1"], data["d2"]
    if quick:
        te = te[:min(len(te), 8000)]
    model.eval(); freq_probs, enz_logits = [], []
    for i in range(0, len(te), 4096):
        j = te[i:i + 4096]; jt = torch.tensor(j, device=device)
        out = model.forward_layers(feats, d1[jt], d2[jt])
        full = torch.full((len(j), Y.shape[1]), -1e4, device=device)
        for band in layer_cols:
            full[:, getattr(model, f"idx_{band}")] = out[band]
        freq_probs.append(torch.sigmoid(full).cpu().numpy().astype(np.float32))
        enz_logits.append(out["enzyme"].cpu().numpy().astype(np.float32))
    P = np.concatenate(freq_probs); Yte = Y[te].toarray().astype(np.float32)
    per_layer = LE.per_layer_metrics(Yte, P, layer_cols, k=k, target_precision=rp)
    # enzyme head, scored on its own (weak, mechanism-derived) target
    ez_true = enz_y[te].cpu().numpy(); ez_score = np.concatenate(enz_logits)
    ez = {"n_positives": int(ez_true.sum()), "base_rate": float(ez_true.mean())}
    if 0 < ez_true.sum() < len(ez_true):
        ez["micro_ap"] = float(average_precision_score(ez_true, ez_score))
        ez["auroc"] = float(roc_auc_score(ez_true, ez_score))
        ez["lift"] = round(ez["micro_ap"] / max(ez["base_rate"], 1e-9), 1)
    per_layer["enzyme"] = ez
    # Decagon-comparable benchmark (964 common labels) — the fair head-to-head metric
    if bench_cols is not None and len(bench_cols):
        try:
            per_layer["benchmark_964"] = _benchmark_metrics(Yte, P, bench_cols)
        except Exception as e:                       # never let benchmark eval abort a run
            per_layer["benchmark_964"] = {"error": str(e)}
    return per_layer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "layered_ddi.yaml"))
    ap.add_argument("--transfers", default="none,common,enzyme")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cold-mode", default="strict", choices=["strict", "semi", "onecold"],
                    help="strict = both drugs unseen (strict_cold_split, per-seed); "
                         "semi = RQ5 predefined >=1-unseen split (compare with old arms A-F); "
                         "onecold = S1: exactly ONE drug unseen (new drug vs known formulary)")
    ap.add_argument("--warm-mode", default="full", choices=["full", "matched"],
                    help="full = 70/15/15 of all pairs (~32k test; honest warm headline); "
                         "matched = same small sizes as strict-cold (paired contrast only)")
    ap.add_argument("--id-dropout", type=float, default=0.0,
                    help="cold-fix: prob. of zeroing a drug's id-embedding in training; also zeros id "
                         "for drugs absent from training at eval (new drug leans on structure). 0 = off.")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    global OUT
    if args.cold_mode == "semi":
        OUT = OUT.parent / "enzyme_layered_semicold"
    elif args.cold_mode == "onecold":
        OUT = OUT.parent / "enzyme_layered_onecold"
    if args.id_dropout > 0:
        OUT = OUT.parent / (OUT.name + "_iddrop")
    transfers = [t for t in args.transfers.split(",") if t in TRANSFERS]
    seeds = [int(s) for s in (args.seeds.split(",") if args.seeds else cfg["seeds"])]
    splits = (args.splits.split(",") if args.splits else cfg["splits"])
    if args.quick:
        seeds = seeds[:1]
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(ResearchConfig().resolve_device())
    print(f"device={device} transfers={transfers} seeds={seeds} splits={splits} quick={args.quick}", flush=True)

    data = RLE.load_everything(device)
    layer_cols = RLE.build_layer_cols(data["band_index"], cfg["stratification"])
    print("frequency layers:", {k: len(v) for k, v in layer_cols.items()}, flush=True)
    cov, enz_y = build_enzyme_target(data, device)
    print("[enzyme coverage]", json.dumps(cov), flush=True)
    bench_cols = load_benchmark_cols()   # 964 Decagon-comparable labels -> Y columns
    print(f"[benchmark] {len(bench_cols)} Decagon-comparable labels for the fair head-to-head", flush=True)
    drugs = load_drug_universe()   # for the STRICT cold split (both drugs unseen), per-seed
    k = cfg["training"]["topk"]; rp = cfg["target"]["recall_at_precision"]
    cold_type = {"strict": "strict_both_unseen (label_blind_random A_70_15_15; cross-partition pairs withheld)",
                 "semi": "semi_cold (RQ5 predefined; >=1 drug unseen) — comparison with old arms A-F",
                 "onecold": "one_drug_cold S1 (exactly ONE drug unseen; new drug vs known formulary)"}[args.cold_mode]
    print(f"cold_mode={args.cold_mode} -> {cold_type}", flush=True)
    row_cache = {}

    for split in splits:
        for transfer in transfers:
            for seed in seeds:
                if (split, seed) not in row_cache:
                    row_cache[(split, seed)] = get_rows(split, seed, data, drugs, args.cold_mode, args.warm_mode)
                tr, va, te = row_cache[(split, seed)]
                tag = f"{transfer}_{split}_seed{seed}"
                if args.resume and (OUT / f"{tag}.json").exists():
                    print(f"=== {tag} (resume skip) ===", flush=True); continue
                print(f"=== {tag} === train {len(tr):,} valid {len(va):,} test {len(te):,} "
                      f"| enzyme test base-rate {100 * float(enz_y[te].float().mean()):.2f}%", flush=True)
                model, info = train_one(transfer, layer_cols, data, enz_y, tr, va, seed, cfg, args.quick,
                                        device, id_dropout=args.id_dropout)
                per_layer = evaluate(model, data, enz_y, te, layer_cols, k, rp, args.quick, device, bench_cols)
                run = {"transfer": transfer, "split": split, "seed": seed, "quick": args.quick,
                       "cold_type": cold_type if split == "cold" else "warm_seen_drug",
                       "n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te)),
                       "info": info, "per_layer": per_layer, "enzyme_coverage": cov}
                (OUT / f"{tag}.json").write_text(json.dumps(run, indent=2, default=str))
                for layer in list(layer_cols) + ["enzyme"]:
                    m = per_layer.get(layer, {})
                    print(f"    {layer:14s} micro_ap={m.get('micro_ap', float('nan')):.4f} "
                          f"base={m.get('base_rate', m.get('n_positives', 0) and 0):.2e} "
                          f"lift={m.get('lift', '-')}", flush=True)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # aggregate: mean micro-AP per (transfer, split, layer) across seeds, focused on the tail
    records = []
    for jf in sorted(OUT.glob("*_seed*.json")):
        try:
            d = json.loads(jf.read_text())
        except Exception:
            continue
        if d.get("quick"):
            continue
        for layer, m in d.get("per_layer", {}).items():
            records.append({"transfer": d["transfer"], "split": d["split"], "seed": d["seed"],
                            "layer": layer, "micro_ap": m.get("micro_ap"),
                            "base_rate": m.get("base_rate"), "lift": m.get("lift")})
    if records:
        df = pd.DataFrame(records)
        agg = (df.groupby(["split", "layer", "transfer"])
                 .agg(micro_ap_mean=("micro_ap", "mean"), micro_ap_std=("micro_ap", "std"),
                      n_seeds=("seed", "nunique")).reset_index())
        df.to_csv(OUT / "enzyme_layered_raw.csv", index=False)
        agg.to_csv(OUT / "enzyme_layered_agg.csv", index=False)
        (OUT / "enzyme_layered_summary.json").write_text(json.dumps({
            "transfers": transfers, "seeds": seeds, "splits": splits,
            "cold_type": cold_type,
            "warm_type": ("seen_drug random at matching sizes (ratio-comparable to cold)"
                          if args.cold_mode == "strict" else "RQ5 predefined warm (fixed)"),
            "layer_sizes": {k2: len(v) for k2, v in layer_cols.items()},
            "enzyme_coverage": cov}, indent=2))
        print("\n" + "=" * 80 + "\nENZYME-LAYERED (mean micro-AP over seeds)\n" + "=" * 80)
        print(agg.to_string(index=False))
        print("\n[artifacts] ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

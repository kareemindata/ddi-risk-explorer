#!/usr/bin/env python
"""Layered DDI / adverse-event experiment runner (honest, AP-gated).

Implements the 4-layer framework end-to-end:
  * label stratification (common / mid / rare / serious_rare)  [label_layers]
  * shared no-drop multi-modal pair encoder + parallel per-layer heads [multimodal]
  * optional common->rare transfer warm-start
  * per-LAYER loss (type + weight) from configs/layered_ddi.yaml
  * per-LAYER, imbalance-aware evaluation on BOTH the cold (unseen-drug) and warm
    (random) splits, multi-seed (mean +/- std)
  * the >=0.80 cold / >=0.96 warm target gate, AP-based (AUROC can never pass)

Ablation arms A..F (see the yaml). Reports every run, including weak/failed ones.

Examples
  # fast end-to-end smoke (1 seed, tiny epochs, subsampled)
  python scripts/run_layered_experiment.py --quick --arms B,C --splits cold
  # the real multi-seed run
  python scripts/run_layered_experiment.py --arms A,B,C,D,E,F --seeds 42,123,456 --splits cold,warm
"""
from __future__ import annotations
import argparse, json, logging, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research import losses as L  # noqa: E402
from src.ddi_risk_explorer.research import layered_eval as LE  # noqa: E402
from src.ddi_risk_explorer.research import label_layers as LL  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import (  # noqa: E402
    MultiModalDrugModel, LayeredMultiModalModel, build_drug_feature_tensors)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("layered")
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "layered"
CATEGORIES = ["small_molecule", "small_molecule_unmapped", "inorganic",
              "biologic", "vaccine", "combination", "other_nongraph"]
WARM_SPLIT_SEED = 2024  # fixed so every arm/seed shares the same warm partition


def load_everything(device):
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"pair_id": str, "ID1": str, "ID2": str})
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    idv = pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str})
    id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep_map = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    feats, row_of, n_tokens, _ = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json", RQ5 / "rq5_drug_graph_emb.npz", CATEGORIES, device)
    cold = pairs["split"].to_numpy()
    tf = np.asarray(Y[np.where(cold == "train")[0]].sum(0)).ravel().astype(int)
    band_index = band_index.sort_values("col").reset_index(drop=True)
    band_index["train_freq"] = tf[band_index["col"].to_numpy()]
    band_index["band"] = [band_of(int(x)) for x in band_index["train_freq"]]
    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)
    return dict(pairs=pairs, band_index=band_index, Y=Y, id_vocab=id_vocab, feats=feats,
                n_tokens=n_tokens, d1=d1, d2=d2, cold=cold)


def make_splits(cold, split_name):
    n = len(cold)
    if split_name == "cold":
        return (np.where(cold == "train")[0], np.where(cold == "valid")[0], np.where(cold == "test")[0])
    rng = np.random.default_rng(WARM_SPLIT_SEED)
    perm = rng.permutation(n)
    n_tr = int((cold == "train").sum()); n_va = int((cold == "valid").sum())
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def build_layer_cols(band_index, strat_cfg):
    df = LL.assign_layers(band_index.rename(columns={}), LL.LayerConfig(**strat_cfg))
    return {layer: sorted(df.loc[df.layer == layer, "col"].astype(int).tolist())
            for layer in LL.LAYER_ORDER if (df.layer == layer).any()}


def make_layer_losses(layer_cols, tf, n_train, loss_cfg, tuned, device):
    """Return {layer: (loss_module, weight)}. If not tuned, uniform ASL weight 1."""
    out = {}
    for layer, cols in layer_cols.items():
        if tuned and layer in loss_cfg:
            spec = loss_cfg[layer]; ltype, w = spec["type"], float(spec["weight"])
        else:
            ltype, w = "asl", 1.0
        pf = torch.tensor(tf[cols], dtype=torch.float32, device=device)
        out[layer] = (L.build_loss(ltype, pos_freq=pf, n_samples=n_train).to(device), w)
    return out


def train_one(arm, layer_cols, data, tr, va, seed, cfg, quick, device):
    torch.manual_seed(seed); np.random.seed(seed)
    Y, feats, d1, d2 = data["Y"], data["feats"], data["d1"], data["d2"]
    tf_train = np.asarray(Y[tr].sum(0)).ravel().astype(int)  # split-specific train freq
    n_train = len(tr)
    tcfg = cfg["training"]
    batch = tcfg["batch_size"]
    p1, p1pat = (2, 1) if quick else (tcfg["phase1_epochs"], tcfg["phase1_patience"])
    p2, p2pat = (2, 1) if quick else (tcfg["phase2_epochs"], tcfg["phase2_patience"])
    if quick:
        tr = tr[:min(len(tr), 20000)]

    # per-run feats (graph adaptation = unfrozen-GINE PROXY: make graph emb trainable)
    run_feats = dict(feats); extra = []
    if arm["adapt_graph"]:
        g = feats["graph_emb"].clone().detach().requires_grad_(True)
        run_feats["graph_emb"] = g; extra = [g]

    if arm["layered"]:
        model = LayeredMultiModalModel(len(data["id_vocab"]), data["n_tokens"], len(CATEGORIES),
                                       layer_cols, Y.shape[1]).to(device)
        losses = make_layer_losses(layer_cols, tf_train, n_train, cfg["loss"], arm["tuned_loss"], device)
    else:  # single-head baseline (arm A)
        model = MultiModalDrugModel(len(data["id_vocab"]), data["n_tokens"], len(CATEGORIES), Y.shape[1]).to(device)
        crit = L.AsymmetricLoss().to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + extra, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])

    def run_epoch(idx, train):
        model.train() if train else model.eval()
        order = np.random.permutation(idx) if train else idx
        tot = 0.0
        for i in range(0, len(order), batch):
            j = order[i:i + batch]; jt = torch.tensor(j, device=device)
            if arm["layered"]:
                bl = model.forward_bands(run_feats, d1[jt], d2[jt]); loss = 0.0
                for layer, logit in bl.items():
                    yb = torch.tensor(Y[j][:, layer_cols[layer]].toarray(), dtype=torch.float32, device=device)
                    lcrit, w = losses[layer]; loss = loss + w * lcrit(logit, yb)
            else:
                logit = model(run_feats, d1[jt], d2[jt])
                yb = torch.tensor(Y[j].toarray(), dtype=torch.float32, device=device)
                loss = crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot

    def phase(maxep, patience, tag):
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
    e1 = phase(p1, p1pat, "P1")
    leak = None
    if arm["layered"] and arm["transfer"]:
        leak = model.warm_start_from_common()
    e2 = phase(p2, p2pat, "P2")
    return model, run_feats, dict(epochs_p1=e1, epochs_p2=e2, runtime_sec=round(time.time() - t0, 1),
                                  transfer_leak_check=leak)


def evaluate(model, run_feats, data, te, layer_cols, k, target_precision, quick, device):
    Y, d1, d2 = data["Y"], data["d1"], data["d2"]
    if quick:
        te = te[:min(len(te), 8000)]
    model.eval(); probs = []
    with torch.no_grad():
        for i in range(0, len(te), 4096):
            j = te[i:i + 4096]; jt = torch.tensor(j, device=device)
            probs.append(torch.sigmoid(model(run_feats, d1[jt], d2[jt])).cpu().numpy().astype(np.float32))
    P = np.concatenate(probs); Yte = Y[te].toarray().astype(np.float32)
    return LE.per_layer_metrics(Yte, P, layer_cols, k=k, target_precision=target_precision)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "layered_ddi.yaml"))
    ap.add_argument("--arms", default=None, help="comma list e.g. A,B,C,D,E,F")
    ap.add_argument("--seeds", default=None, help="comma list e.g. 42,123,456")
    ap.add_argument("--splits", default=None, help="cold,warm")
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--resume", action="store_true", help="skip runs whose per-run json already exists")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    arms = (args.arms.split(",") if args.arms else list(cfg["arms"].keys()))
    seeds = [int(s) for s in (args.seeds.split(",") if args.seeds else cfg["seeds"])]
    splits = (args.splits.split(",") if args.splits else cfg["splits"])
    if args.quick:
        seeds = seeds[:1]
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(ResearchConfig().resolve_device())
    log.info("device=%s arms=%s seeds=%s splits=%s quick=%s", device, arms, seeds, splits, args.quick)

    data = load_everything(device)
    layer_cols = build_layer_cols(data["band_index"], cfg["stratification"])
    LL.build_and_save(RQ5 / "rq5_full_label_band_index.csv", RQ5, LL.LayerConfig(**cfg["stratification"]))
    log.info("layers: %s", {k: len(v) for k, v in layer_cols.items()})
    k = cfg["training"]["topk"]; rp = cfg["target"]["recall_at_precision"]
    gate_metric = cfg["target"]["gate_metric"]
    cold_t, warm_t = cfg["target"]["cold"], cfg["target"]["warm"]

    for split in splits:
        tr, va, te = make_splits(data["cold"], split)
        for arm_name in arms:
            arm = cfg["arms"][arm_name]
            for seed in seeds:
                tag = f"{arm_name}_{split}_seed{seed}"
                if args.resume and (OUT / f"{tag}.json").exists():
                    log.info("=== %s (resume: skip, json exists) ===", tag); continue
                log.info("=== %s ===", tag)
                model, run_feats, info = train_one(arm, layer_cols, data, tr, va, seed, cfg, args.quick, device)
                per_layer = evaluate(model, run_feats, data, te, layer_cols, k, rp, args.quick, device)
                gate = LE.target_gate(per_layer, split, cold_t, warm_t, gate_metric)
                run = {"arm": arm_name, "arm_cfg": arm, "split": split, "seed": seed,
                       "quick": args.quick, "info": info, "per_layer": per_layer, "gate": gate}
                (OUT / f"{tag}.json").write_text(json.dumps(run, indent=2, default=str))
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # aggregate from ALL per-run jsons on disk (resumable: includes prior runs)
    metric_keys = ("micro_ap", "macro_ap", "recall_at_k", "precision_at_k",
                   "layer_success_score", "micro_auroc", "n_labels", "n_positives", "coverage")
    records = []
    for jf in sorted(OUT.glob("*_seed*.json")):
        try:
            d = json.loads(jf.read_text())
        except Exception:
            continue
        if d.get("quick"):
            continue  # never mix smoke runs into the real aggregate
        for layer, m in d.get("per_layer", {}).items():
            records.append({"arm": d["arm"], "split": d["split"], "seed": d["seed"], "layer": layer,
                            **{kk: m.get(kk) for kk in metric_keys}})
    df = pd.DataFrame(records)
    df.to_csv(OUT / "layered_results_raw.csv", index=False)
    # aggregate mean +/- std across seeds
    agg = (df.groupby(["arm", "split", "layer"])
             .agg(micro_ap_mean=("micro_ap", "mean"), micro_ap_std=("micro_ap", "std"),
                  macro_ap_mean=("macro_ap", "mean"), recall_at_k_mean=("recall_at_k", "mean"),
                  success_mean=("layer_success_score", "mean"),
                  auroc_mean=("micro_auroc", "mean"),
                  n_labels=("n_labels", "first"), n_positives=("n_positives", "first"),
                  n_seeds=("seed", "nunique")).reset_index())
    agg.to_csv(OUT / "layered_results.csv", index=False)

    # target gate table (mean over seeds) + warnings
    glines = ["# Layered framework — target gate (mean over seeds)\n",
              f"Cold target >= {cold_t:.2f} per layer · Warm target >= {warm_t:.2f} per layer · "
              f"gate metric = **{gate_metric}** (AUROC is context only and can never pass).\n",
              "| arm | split | layer | mean " + gate_metric + " | target | PASS? | raw micro-AP | mean AUROC (ctx) |",
              "|---|---|---|---:|---:|:--:|---:|---:|"]
    for _, r in agg.iterrows():
        target = cold_t if r["split"] == "cold" else warm_t
        val = r["micro_ap_mean"] if gate_metric == "micro_ap" else r["success_mean"]
        passed = "PASS" if (pd.notna(val) and val >= target) else "FAIL"
        glines.append(f"| {r['arm']} | {r['split']} | {r['layer']} | {val:.4f} | {target:.2f} | "
                      f"{passed} | {r['micro_ap_mean']:.4f} | {r['auroc_mean']:.4f} |")
    (OUT / "target_gate.md").write_text("\n".join(glines), encoding="utf-8")

    (OUT / "layered_summary.json").write_text(json.dumps({
        "arms": arms, "seeds": seeds, "splits": splits, "quick": args.quick,
        "layer_sizes": {k2: len(v) for k2, v in layer_cols.items()},
        "gate_metric": gate_metric, "targets": {"cold": cold_t, "warm": warm_t},
        "n_runs": len(records) // max(len(layer_cols), 1)}, indent=2))

    print("\n" + "=" * 90 + "\nLAYERED RESULTS (mean over seeds)\n" + "=" * 90)
    print(agg.to_string(index=False))
    print("\n[artifacts] ->", OUT)
    print("  layered_results.csv, layered_results_raw.csv, target_gate.md, layered_summary.json,")
    print("  <arm>_<split>_seed<seed>.json (per run)")

    # auto-build the human-readable summary from the final aggregated outputs
    try:
        import build_layered_summary as BLS
        BLS.main()
        print("  layered_results.md (auto-generated summary)")
    except Exception as e:  # never fail the sweep over the summary step
        print(f"  [summary] could not auto-build layered_results.md: {e}; "
              "run `python scripts/build_layered_summary.py` manually.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

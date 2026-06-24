#!/usr/bin/env python
"""True end-to-end GINE encoder fine-tuning for the layered framework.

The biggest untested lever. Arm E only made the FROZEN graph vectors trainable;
this unfreezes the GINE encoder itself and back-props into it: the 1,499 drug
molecular graphs are re-encoded LIVE every training step (encoder weights update),
instead of read from the precomputed rq5_drug_graph_emb.npz.

Honest expectation (stated up front): this can lift the WARM (seen-drug) numbers;
it CANNOT close the cold-split serious-rare gap (hundreds of zero-positive labels —
a data ceiling, not a representation gap). We measure exactly how far it goes.

Config = the layered F arm (per-layer ASL + transfer). Compares `frozen` vs
`finetune` for the graph encoder, on both splits, multi-seed; writes per-layer AP.

Run: python scripts/run_gine_finetune.py [--quick] [--seeds 42,123] [--modes frozen,finetune]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
import run_layered_experiment as R  # noqa: E402
from src.ddi_risk_explorer.research import losses as Lz, layered_eval as LE  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import LayeredMultiModalModel  # noqa: E402
from src.ddi_risk_explorer.features.graphs import smiles_to_graph  # noqa: E402
from src.ddi_risk_explorer.models.se_head import TwoSidesModel  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "layered"
LAYERS = ("common", "mid", "rare", "serious_rare")


def build_graph_batch(id_vocab, device):
    """One PyG Batch of every drug that has a validated molecular graph, plus the
    drug-row index of each (in id_vocab order). has_graph derived from success."""
    vmap = pd.read_csv(ROOT / "data" / "drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smi_of = dict(zip(vmap["rxnorm_id"], vmap["canonical_smiles"]))
    graphs, rows = [], []
    for rid, i in id_vocab.items():
        smi = smi_of.get(rid)
        if not smi:
            continue
        g = smiles_to_graph(smi)
        if g is not None:
            graphs.append(g); rows.append(i)
    batch = Batch.from_data_list(graphs).to(device)
    has_graph = torch.zeros(len(id_vocab), 1, device=device)
    rows_t = torch.tensor(rows, dtype=torch.long, device=device)
    has_graph[rows_t] = 1.0
    return batch, rows_t, has_graph


def load_encoder(device, trainable: bool):
    model = TwoSidesModel.from_drugbank_checkpoint(
        ROOT / "artifacts" / "checkpoints" / "model.pt", num_labels=1, device=device,
        freeze_encoder=not trainable)
    enc = model.encoder
    for p in enc.parameters():
        p.requires_grad_(trainable)
    return enc.to(device)


def run(mode, split, seed, data, layer_cols, gbatch, grows, has_graph, cfg, quick, device):
    torch.manual_seed(seed); np.random.seed(seed)
    Y, d1, d2 = data["Y"], data["d1"], data["d2"]
    base_feats = data["feats"]
    n_drugs = len(data["id_vocab"])
    tr, va, te = R.make_splits(data["cold"], split)
    tf_train = np.asarray(Y[tr].sum(0)).ravel().astype(int)
    tcfg = cfg["training"]; batch = tcfg["batch_size"]
    p1, p1pat = (2, 1) if quick else (tcfg["phase1_epochs"], tcfg["phase1_patience"])
    p2, p2pat = (2, 1) if quick else (tcfg["phase2_epochs"], tcfg["phase2_patience"])
    if quick:
        tr = tr[:20000]

    enc = load_encoder(device, trainable=(mode == "finetune"))
    model = LayeredMultiModalModel(n_drugs, data["n_tokens"], 7, layer_cols, Y.shape[1]).to(device)
    losses = {}
    for layer, cols in layer_cols.items():
        spec = cfg["loss"][layer]
        pf = torch.tensor(tf_train[cols], dtype=torch.float32, device=device)
        losses[layer] = (Lz.build_loss(spec["type"], pos_freq=pf, n_samples=len(tr)).to(device), float(spec["weight"]))

    params = [{"params": model.parameters(), "lr": tcfg["lr"]}]
    if mode == "finetune":
        params.append({"params": enc.parameters(), "lr": 2e-4})  # lower LR for the pretrained encoder
    opt = torch.optim.AdamW(params, weight_decay=tcfg["weight_decay"])

    static = {k: base_feats[k] for k in ("id_idx", "name_input", "name_offsets", "cat_idx")}

    def live_graph_emb():
        if mode == "finetune":
            node = enc(gbatch.x, gbatch.edge_index, gbatch.edge_attr)
            pooled = enc.pool(node, gbatch.batch)
        else:
            with torch.no_grad():
                node = enc(gbatch.x, gbatch.edge_index, gbatch.edge_attr)
                pooled = enc.pool(node, gbatch.batch)
        g = torch.zeros(len(data["id_vocab"]), pooled.shape[1], device=device)
        g[grows] = pooled
        return g

    def feats_now():
        return {**static, "has_graph": has_graph, "graph_emb": live_graph_emb()}

    def epoch(idx, train):
        model.train() if train else model.eval()
        if mode == "finetune":
            enc.train() if train else enc.eval()
        order = np.random.permutation(idx) if train else idx
        tot = 0.0
        for i in range(0, len(order), batch):
            j = order[i:i + batch]; jt = torch.tensor(j, device=device)
            f = feats_now()  # re-encode graphs each step so encoder grads flow
            bl = model.forward_bands(f, d1[jt], d2[jt]); loss = 0.0
            for layer, logit in bl.items():
                yb = torch.tensor(Y[j][:, layer_cols[layer]].toarray(), dtype=torch.float32, device=device)
                crit, w = losses[layer]; loss = loss + w * crit(logit, yb)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot

    def phase(maxep, patience):
        best, best_state, bad, ran = float("inf"), None, 0, 0
        for ep in range(maxep):
            epoch(tr, True)
            with torch.no_grad():
                vl = epoch(va, False)
            ran = ep + 1
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = ({k: v.cpu().clone() for k, v in model.state_dict().items()},
                              {k: v.cpu().clone() for k, v in enc.state_dict().items()})
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state:
            model.load_state_dict(best_state[0]); enc.load_state_dict(best_state[1])
        return ran

    t0 = time.time()
    e1 = phase(p1, p1pat)
    if cfg["arms"]["F"]["transfer"]:
        model.warm_start_from_common()
    e2 = phase(p2, p2pat)

    # eval
    model.eval(); enc.eval()
    if quick:
        te = te[:8000]
    with torch.no_grad():
        f = feats_now()
        probs = []
        for i in range(0, len(te), 4096):
            j = te[i:i + 4096]; jt = torch.tensor(j, device=device)
            probs.append(torch.sigmoid(model(f, d1[jt], d2[jt])).cpu().numpy().astype(np.float32))
    P = np.concatenate(probs); Yte = Y[te].toarray().astype(np.float32)
    per_layer = LE.per_layer_metrics(Yte, P, layer_cols, k=cfg["training"]["topk"])
    return per_layer, {"epochs_p1": e1, "epochs_p2": e2, "runtime_sec": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--splits", default="cold,warm")
    ap.add_argument("--modes", default="frozen,finetune")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "layered_ddi.yaml").read_text())
    seeds = [int(s) for s in args.seeds.split(",")][:1 if args.quick else None]
    device = torch.device(ResearchConfig().resolve_device())
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"device={device} modes={args.modes} seeds={seeds} splits={args.splits} quick={args.quick}")

    data = R.load_everything(device)
    layer_cols = R.build_layer_cols(data["band_index"], cfg["stratification"])
    gbatch, grows, has_graph = build_graph_batch(data["id_vocab"], device)
    print(f"graph batch: {len(grows)} drugs with molecular graphs, {gbatch.x.shape[0]} atoms")

    records = []
    for mode in args.modes.split(","):
        for split in args.splits.split(","):
            for seed in seeds:
                tag = f"gine_{mode}_{split}_seed{seed}"
                jf = OUT / f"{tag}.json"
                if args.resume and jf.exists():
                    print(f"=== {tag} (resume skip) ===");
                    d = json.loads(jf.read_text())
                    for layer, m in d["per_layer"].items():
                        records.append({"mode": mode, "split": split, "seed": seed, "layer": layer, **m})
                    continue
                print(f"=== {tag} ===", flush=True)
                per_layer, info = run(mode, split, seed, data, layer_cols, gbatch, grows,
                                      has_graph, cfg, args.quick, device)
                jf.write_text(json.dumps({"mode": mode, "split": split, "seed": seed,
                                          "quick": args.quick, "info": info, "per_layer": per_layer},
                                         indent=2, default=str))
                for layer, m in per_layer.items():
                    records.append({"mode": mode, "split": split, "seed": seed, "layer": layer, **m})
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    if len(df):
        df.to_csv(OUT / "gine_finetune_raw.csv", index=False)
        agg = (df.groupby(["mode", "split", "layer"])
                 .agg(micro_ap=("micro_ap", "mean"), micro_ap_std=("micro_ap", "std"),
                      macro_ap=("macro_ap", "mean"), recall_at_k=("recall_at_k", "mean"),
                      micro_auroc=("micro_auroc", "mean")).reset_index())
        agg.to_csv(OUT / "gine_finetune_summary.csv", index=False)
        print("\n" + "=" * 70 + "\nGINE FINE-TUNE vs FROZEN (mean over seeds)\n" + "=" * 70)
        print(agg.to_string(index=False))
    print("\n[artifacts] gine_finetune_raw.csv, gine_finetune_summary.csv, gine_*_seed*.json ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

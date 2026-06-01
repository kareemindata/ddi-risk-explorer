#!/usr/bin/env python
"""Serving-materialization of the ACCEPTED Stage-2 ASL full-data no-drop model.

NOT a new experiment. Runs the EXACT committed Stage-2 ASL single-head configuration
(architecture, ASL loss, AdamW lr=1e-3/wd=1e-5, batch 4096, 40 epochs/patience 5,
val-loss early stop, fixed cold-drug split, fixed label bands, identical feature tensors,
identical eval protocol — all imported verbatim from run_rq5_multiseed) and adds ONLY
checkpoint persistence so the product API can serve it. Default seed 42.

Outputs:
  artifacts/checkpoints/rq5_asl_fulldata.pt            weights + model_config + label/feature refs
  artifacts/checkpoints/rq5_asl_fulldata_manifest.json provenance + this-run sanity metrics

Run: python scripts/materialize_rq5_asl_fulldata.py
"""
from __future__ import annotations
import hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.research import losses as L  # noqa: E402
from src.ddi_risk_explorer.research.multimodal import (MultiModalDrugModel,  # noqa: E402
                                                       build_drug_feature_tensors)
import run_rq5_multiseed as MS  # noqa: E402  (verbatim config: CATS, BATCH, make_batches, evaluate)

RQ5 = ROOT / "artifacts" / "research" / "rq5"
CKPT_DIR = ROOT / "artifacts" / "checkpoints"
OUT = CKPT_DIR / "rq5_asl_fulldata.pt"
MANIFEST = CKPT_DIR / "rq5_asl_fulldata_manifest.json"
SEED = 42


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())

    # ---- identical data loading to run_rq5_multiseed.main ----
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str, "pair_id": str})
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    idv = pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str})
    id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep_map = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    feats, row_of, n_tokens, n_cats = build_drug_feature_tensors(
        rep_map, id_vocab, RQ5 / "rq5_drug_name_tokens.json", RQ5 / "rq5_drug_graph_emb.npz", MS.CATS, device)
    split = pairs["split"].to_numpy()
    tfreq = np.asarray(Y[np.where(split == "train")[0]].sum(0)).ravel()
    band_index = band_index.sort_values("col").reset_index(drop=True)
    band_index["train_freq"] = tfreq[band_index["col"].to_numpy()].astype(int)
    band_index["band"] = [band_of(int(x)) for x in band_index["train_freq"]]
    d1 = torch.tensor(pairs["ID1"].map(row_of).to_numpy(), device=device)
    d2 = torch.tensor(pairs["ID2"].map(row_of).to_numpy(), device=device)
    tr = np.where(split == "train")[0]; va = np.where(split == "valid")[0]; te = np.where(split == "test")[0]
    n_drugs = len(id_vocab); n_labels = Y.shape[1]

    # ---- EXACT Stage-2 ASL training loop (verbatim from run_rq5_multiseed.train_eval_asl) ----
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = MultiModalDrugModel(n_drugs, n_tokens, len(MS.CATS), n_labels,
                                use_graph=True, use_id=True, use_name=True, use_cat=True).to(device)
    crit = L.AsymmetricLoss(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    def run(idx, train):
        model.train() if train else model.eval()
        for j in MS.make_batches(idx, train):
            jt = torch.tensor(j, device=device)
            logit = model(feats, d1[jt], d2[jt])
            if train:
                yb = torch.tensor(Y[j].toarray(), dtype=torch.float32, device=device)
                loss = crit(logit, yb); opt.zero_grad(); loss.backward(); opt.step()

    t0 = time.time(); best, bs, bad, vbest, epochs = float("inf"), None, 0, float("inf"), 0
    for ep in range(40):
        run(tr, True); epochs = ep + 1
        with torch.no_grad():
            vl, nb = 0.0, 0
            for j in MS.make_batches(va, False):
                jt = torch.tensor(j, device=device)
                yb = torch.tensor(Y[j].toarray(), dtype=torch.float32, device=device)
                vl += float(crit(model(feats, d1[jt], d2[jt]), yb)); nb += 1
            vl /= max(nb, 1)
        if vl < best - 1e-5:
            best, bs, bad, vbest = vl, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0, vl
        else:
            bad += 1
            if bad >= 5:
                break
    if bs:
        model.load_state_dict(bs)

    # ---- sanity eval (identical protocol) ----
    model.eval(); probs = []
    with torch.no_grad():
        for j in MS.make_batches(te, False):
            jt = torch.tensor(j, device=device)
            probs.append(torch.sigmoid(model(feats, d1[jt], d2[jt])).cpu().numpy())
    metrics, _, _ = MS.evaluate(np.concatenate(probs), Y[te].toarray().astype(np.float32), band_index)
    runtime = time.time() - t0

    # ---- persist checkpoint (weights + everything needed to serve) ----
    model_config = {"class": "MultiModalDrugModel", "n_drugs": int(n_drugs), "n_tokens": int(n_tokens),
                    "n_categories": int(len(MS.CATS)), "n_labels": int(n_labels),
                    "use_graph": True, "use_id": True, "use_name": True, "use_cat": True,
                    "graph_dim": 128, "id_dim": 64, "name_dim": 64, "cat_dim": 16,
                    "rep_dim": 128, "hidden": 512, "dropout": 0.2}
    feature_files = {
        "graph_emb_npz": "artifacts/research/rq5/rq5_drug_graph_emb.npz",
        "id_vocab": "artifacts/research/rq5/rq5_drug_id_vocab.csv",
        "name_tokens": "artifacts/research/rq5/rq5_drug_name_tokens.json",
        "representation_map": "artifacts/research/rq5/rq5_drug_representation_map.csv",
        "label_band_index": "artifacts/research/rq5/rq5_full_label_band_index.csv",
        "label_index": "artifacts/research/tables/label_index.csv",
        "categories": MS.CATS}
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "model_config": model_config,
                "feature_files": feature_files, "seed": SEED, "label_count": int(n_labels),
                "loss": "AsymmetricLoss(gamma_neg=4.0,gamma_pos=1.0,clip=0.05)",
                "kind": "serving_checkpoint_materialization"}, OUT)

    # ---- manifest ----
    label_band = RQ5 / "rq5_full_label_band_index.csv"
    pairs_file = RQ5 / "rq5_full_pairs_dataset.csv"
    split_hash = hashlib.sha256(pairs["split"].to_csv(index=False).encode()).hexdigest()
    manifest = {
        "statement": ("SERVING CHECKPOINT MATERIALIZATION, NOT A NEW RESEARCH RESULT. Reproduces the "
                      "already-accepted Stage-2 ASL full-data no-drop model under its exact committed "
                      "configuration (seed 42) and persists the weights for product serving. No "
                      "architecture/loss/optimizer/batch/split/band/feature/eval change."),
        "git_commit": _git_hash(), "script": "scripts/materialize_rq5_asl_fulldata.py", "seed": SEED,
        "model_family": "RQ5 full-data no-drop", "default_model": "Stage 2 ASL (single-head)",
        "architecture": "MultiModalDrugModel (frozen GINE graph + id + name-bag + category + flags; single head)",
        "loss": "AsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05)",
        "optimizer": "AdamW lr=1e-3 weight_decay=1e-5", "batch_size": MS.BATCH,
        "schedule": "max 40 epochs, patience 5, val-loss early stop", "epochs_run": int(epochs),
        "label_space": "full reachable label set (no threshold deletion, not graph-only)",
        "tail_preservation": True, "label_count": int(n_labels),
        "n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te)),
        "split_column_sha256": split_hash,
        "split_sizes": {"train": int(len(tr)), "valid": int(len(va)), "test": int(len(te))},
        "label_band_file_sha256": _sha(label_band), "pairs_file_sha256": _sha(pairs_file),
        "feature_files": feature_files,
        "feature_file_sha256": {k: _sha(ROOT / v) for k, v in feature_files.items() if isinstance(v, str) and (ROOT / v).exists()},
        "checkpoint": str(OUT.relative_to(ROOT)), "checkpoint_sha256": _sha(OUT),
        "this_run_sanity_metrics": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()},
        "runtime_min": round(runtime / 60, 2),
        "comparison_note": ("sanity metrics should match the committed multi-seed seed-42 ASL arm "
                            "(A1/current) within nondeterminism; see rq5_multiseed_summary.csv / stage4_exp_summary.csv."),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=str))

    print("=" * 80)
    print(" MATERIALIZED Stage-2 ASL full-data no-drop serving checkpoint")
    print("=" * 80)
    print(f"  -> {OUT.relative_to(ROOT)}  ({OUT.stat().st_size/1e6:.1f} MB)")
    print(f"  labels={n_labels}  epochs={epochs}  runtime={runtime/60:.1f} min")
    print(f"  sanity: serious_rare={metrics['serious_rare_ap']:.4f} rare={metrics['rare']:.4f} "
          f"common={metrics['common']:.4f} macro={metrics['macro_ap']:.4f} micro={metrics['micro_ap']:.4f}")
    print(f"  manifest -> {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

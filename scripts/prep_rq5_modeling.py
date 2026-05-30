#!/usr/bin/env python
"""Prepare the RQ5 modeling stage: split + artifacts + features (no training).

Produces the persisted artifacts the experiment requires, with no silent drops:
  rq5_modeling_dataset_manifest.json   everything needed to reproduce the run
  rq5_train_val_test_split.csv         pair_id -> split (cold-drug primary)
  rq5_label_band_index.csv             label -> band/severity/signal/train_freq/col
  rq5_reachable_labels.csv             labels present in >=1 usable pair
  rq5_unreachable_labels.csv           labels lost to structure filtering (+reason)
  rq5_excluded_pairs_ledger.csv        every excluded pair + which drug(s) failed

Plus the model-ready tensors (frozen-encoder features; only the head trains):
  rq5_drug_embeddings.npz   {rxnorm_id -> 128-d pooled GINE embedding}
  rq5_labels.npz            scipy CSR multi-hot (n_pairs x n_reachable_labels)
  rq5_pair_order.csv        pair_id row order for the CSR + split + drug ids

Split strategy: PRIMARY cold-drug (hold out a fraction of DRUGS; any pair
touching a held-out drug -> that split) to test generalization to unseen drugs;
SECONDARY random pair split (sanity benchmark). "Cold" is cold to the trainable
HEAD; the encoder is a fixed pretrained feature extractor.

Run:
    python scripts/prep_rq5_modeling.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.features.graphs import smiles_to_graph  # noqa: E402
from src.ddi_risk_explorer.models.se_head import TwoSidesModel  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("prep_rq5")

RQ5 = ROOT / "artifacts" / "research" / "rq5"
PAIRS = RQ5 / "rq5_pairs.csv"
ASSOC = RQ5 / "rq5_associations.csv"
SEED = 42
TEST_DRUG_FRAC = 0.15
VAL_DRUG_FRAC = 0.10


def cold_drug_split(pairs: pd.DataFrame, seed=SEED) -> pd.Series:
    """Assign each pair to train/valid/test by holding out a fraction of DRUGS.
    Any pair touching a test drug -> test; else touching a valid drug -> valid."""
    drugs = pd.unique(pairs[["ID1", "ID2"]].values.ravel())
    rng = np.random.default_rng(seed)
    rng.shuffle(drugs)
    n_test = int(round(len(drugs) * TEST_DRUG_FRAC))
    n_val = int(round(len(drugs) * VAL_DRUG_FRAC))
    test_d = set(drugs[:n_test])
    val_d = set(drugs[n_test:n_test + n_val])

    a, b = pairs["ID1"], pairs["ID2"]
    is_test = a.isin(test_d) | b.isin(test_d)
    is_val = (~is_test) & (a.isin(val_d) | b.isin(val_d))
    split = np.where(is_test, "test", np.where(is_val, "valid", "train"))
    return pd.Series(split, index=pairs.index, name="split")


def random_split(pairs: pd.DataFrame, seed=SEED) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_test = int(round(len(idx) * 0.15))
    n_val = int(round(len(idx) * 0.10))
    s = np.array(["train"] * len(pairs), dtype=object)
    s[idx[:n_test]] = "test"
    s[idx[n_test:n_test + n_val]] = "valid"
    return pd.Series(s, index=pairs.index, name="split_random")


def precompute_embeddings(pairs: pd.DataFrame, device) -> dict[str, np.ndarray]:
    """Run each unique drug's SMILES through the FROZEN DrugBank encoder once."""
    sm = {}
    for _, r in pairs.iterrows():
        sm[str(r["ID1"])] = r["SMILES1"]
        sm[str(r["ID2"])] = r["SMILES2"]
    log.info("precomputing embeddings for %d unique drugs ...", len(sm))

    model = TwoSidesModel.from_drugbank_checkpoint(
        ROOT / "artifacts" / "checkpoints" / "model.pt",
        num_labels=1, device=device, freeze_encoder=True)
    enc = model.encoder
    enc.eval()

    ids = list(sm)
    emb = {}
    B = 256
    with torch.no_grad():
        for i in range(0, len(ids), B):
            chunk = ids[i:i + B]
            graphs, ok = [], []
            for rid in chunk:
                g = smiles_to_graph(sm[rid])
                if g is not None:
                    graphs.append(g)
                    ok.append(rid)
            if not graphs:
                continue
            batch = Batch.from_data_list(graphs).to(device)
            node = enc(batch.x, batch.edge_index, batch.edge_attr)
            pooled = enc.pool(node, batch.batch).cpu().numpy()
            for rid, v in zip(ok, pooled):
                emb[rid] = v.astype(np.float32)
    log.info("embedded %d/%d drugs", len(emb), len(ids))
    return emb


def main() -> int:
    cfg = ResearchConfig()
    device = torch.device(cfg.resolve_device())
    RQ5.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(PAIRS, dtype={"ID1": str, "ID2": str})
    log.info("usable pairs: %d", len(pairs))

    # ---- splits ----
    pairs["split"] = cold_drug_split(pairs)
    pairs["split_random"] = random_split(pairs)
    pairs[["pair_id", "ID1", "ID2", "split", "split_random"]].to_csv(
        RQ5 / "rq5_train_val_test_split.csv", index=False)
    split_counts = pairs["split"].value_counts().to_dict()
    rnd_counts = pairs["split_random"].value_counts().to_dict()
    log.info("cold-drug split: %s | random: %s", split_counts, rnd_counts)

    # ---- label vocab (reachable) + band index ----
    label_index = pd.read_csv(cfg.tables_dir / "label_index.csv",
                              dtype={"meddra_id": str})
    signals = pd.read_csv(cfg.tables_dir / "rq6_label_signals.csv",
                          dtype={"meddra_id": str})
    is_signal = dict(zip(signals["meddra_id"], signals["n_signal_pairs"] > 0))

    # reachable labels: appear in >=1 usable pair. Stream associations for the
    # per-label count WITHIN the usable subset (and within TRAIN for train_freq).
    train_pairs = set(pairs.loc[pairs["split"] == "train", "pair_id"])
    reach_count: dict[str, int] = {}
    train_count: dict[str, int] = {}
    for ch in pd.read_csv(ASSOC, chunksize=4_000_000,
                          usecols=["pair_id", "label_meddra_id"],
                          dtype={"pair_id": str, "label_meddra_id": str}):
        vc = ch["label_meddra_id"].value_counts()
        for k, v in vc.items():
            reach_count[k] = reach_count.get(k, 0) + int(v)
        tr = ch[ch["pair_id"].isin(train_pairs)]["label_meddra_id"].value_counts()
        for k, v in tr.items():
            train_count[k] = train_count.get(k, 0) + int(v)
    log.info("reachable labels: %d", len(reach_count))

    reachable = sorted(reach_count)                 # stable column order
    col_of = {lbl: i for i, lbl in enumerate(reachable)}
    name_of = dict(zip(label_index["meddra_id"], label_index["name"]))
    sev_of = dict(zip(label_index["meddra_id"], label_index["severity"]))

    band_rows = []
    for lbl in reachable:
        tf = train_count.get(lbl, 0)
        band_rows.append({
            "meddra_id": lbl, "name": name_of.get(lbl, ""), "col": col_of[lbl],
            "reachable_freq": reach_count[lbl], "train_freq": tf,
            "band": band_of(tf),                    # band by TRAIN frequency (honest)
            "severity": sev_of.get(lbl, "moderate"),
            "is_signal": bool(is_signal.get(lbl, False)),
        })
    band_df = pd.DataFrame(band_rows)
    band_df.to_csv(RQ5 / "rq5_label_band_index.csv", index=False)
    band_df[["meddra_id", "name", "reachable_freq"]].to_csv(
        RQ5 / "rq5_reachable_labels.csv", index=False)

    # unreachable = in full label_index but not reachable here
    unreachable = label_index[~label_index["meddra_id"].isin(set(reachable))].copy()
    unreachable["reason"] = "no usable (structure-covered) pair flags this label"
    unreachable[["meddra_id", "name", "frequency", "band", "severity", "reason"]].to_csv(
        RQ5 / "rq5_unreachable_labels.csv", index=False)
    log.info("unreachable labels: %d", len(unreachable))

    # ---- excluded-pairs ledger (every excluded pair + failing drug[s]) ----
    valid_ids = set(pd.unique(pairs[["ID1", "ID2"]].values.ravel()))
    failures = pd.read_csv(ROOT / "data" / "drug_resolution_failures.csv",
                           dtype={"rxnorm_id": str}) \
        if (ROOT / "data" / "drug_resolution_failures.csv").exists() else pd.DataFrame()
    enc_df = pd.read_csv(ROOT / "data" / "drug_encodability.csv",
                         dtype={"rxnorm_id": str})
    cls_of = dict(zip(enc_df["rxnorm_id"], enc_df["class"]))
    seen = set()
    excl_rows = []
    for ch in pd.read_csv(cfg.twosides_csv, chunksize=6_000_000, dtype=str,
                          usecols=["ID1", "ID2"]):
        ch = ch[ch["ID1"] != "drug_1_rxnorn_id"]
        for a, b in zip(ch["ID1"], ch["ID2"]):
            if a in valid_ids and b in valid_ids:
                continue
            key = (a, b)
            if key in seen:
                continue
            seen.add(key)
            excl_rows.append({
                "ID1": a, "ID2": b,
                "drug1_ok": a in valid_ids, "drug2_ok": b in valid_ids,
                "drug1_class": cls_of.get(a, "unknown"),
                "drug2_class": cls_of.get(b, "unknown"),
            })
    pd.DataFrame(excl_rows).to_csv(RQ5 / "rq5_excluded_pairs_ledger.csv", index=False)
    log.info("excluded-pairs ledger: %d rows", len(excl_rows))

    # ---- precompute frozen-encoder drug embeddings ----
    emb = precompute_embeddings(pairs, device)
    np.savez_compressed(RQ5 / "rq5_drug_embeddings.npz",
                        ids=np.array(list(emb)), emb=np.stack(list(emb.values())))

    # ---- build sparse multi-hot label matrix (pairs x reachable labels) ----
    pair_order = pairs["pair_id"].tolist()
    row_of = {p: i for i, p in enumerate(pair_order)}
    rows_i, cols_i = [], []
    for ch in pd.read_csv(ASSOC, chunksize=4_000_000,
                          usecols=["pair_id", "label_meddra_id"],
                          dtype={"pair_id": str, "label_meddra_id": str}):
        ri = ch["pair_id"].map(row_of)
        ci = ch["label_meddra_id"].map(col_of)
        m = ri.notna() & ci.notna()
        rows_i.append(ri[m].to_numpy(dtype=np.int32))
        cols_i.append(ci[m].to_numpy(dtype=np.int32))
    rows_i = np.concatenate(rows_i)
    cols_i = np.concatenate(cols_i)
    data = np.ones(len(rows_i), dtype=np.float32)
    Y = sp.csr_matrix((data, (rows_i, cols_i)),
                      shape=(len(pair_order), len(reachable)))
    sp.save_npz(RQ5 / "rq5_labels.npz", Y)
    pairs[["pair_id", "ID1", "ID2", "split", "split_random"]].to_csv(
        RQ5 / "rq5_pair_order.csv", index=False)
    log.info("label matrix: %s, nnz=%d", Y.shape, Y.nnz)

    # ---- manifest ----
    manifest = {
        "n_pairs": len(pairs),
        "n_reachable_labels": len(reachable),
        "n_unreachable_labels": int(len(unreachable)),
        "label_reachability": round(len(reachable) /
                                    max(len(label_index), 1), 4),
        "splits": {"cold_drug": split_counts, "random": rnd_counts},
        "split_config": {"strategy": "cold_drug_primary",
                         "test_drug_frac": TEST_DRUG_FRAC,
                         "val_drug_frac": VAL_DRUG_FRAC, "seed": SEED},
        "feature": "frozen GINE pooled emb per drug; pair=[e1,e2,|e1-e2|,e1*e2]=512d",
        "encoder_checkpoint": "artifacts/checkpoints/model.pt",
        "label_matrix": {"file": "rq5_labels.npz", "shape": list(Y.shape),
                         "nnz": int(Y.nnz)},
        "bands_by": "train frequency",
        "artifacts": {
            "split": "rq5_train_val_test_split.csv",
            "band_index": "rq5_label_band_index.csv",
            "reachable": "rq5_reachable_labels.csv",
            "unreachable": "rq5_unreachable_labels.csv",
            "excluded_pairs": "rq5_excluded_pairs_ledger.csv",
            "embeddings": "rq5_drug_embeddings.npz",
            "labels": "rq5_labels.npz",
            "pair_order": "rq5_pair_order.csv",
        },
    }
    (RQ5 / "rq5_modeling_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2))

    print("\n" + "=" * 70)
    print(" RQ5 MODELING PREP COMPLETE")
    print("=" * 70)
    print(f"  pairs                 : {len(pairs):,}")
    print(f"  reachable labels      : {len(reachable):,}")
    print(f"  cold-drug split       : {split_counts}")
    print(f"  label matrix nnz      : {Y.nnz:,}")
    print(f"  band distribution     : "
          f"{band_df['band'].value_counts().to_dict()}")
    print(f"  artifacts -> {RQ5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

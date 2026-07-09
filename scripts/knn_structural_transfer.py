#!/usr/bin/env python
"""A DIFFERENT cold-start method than the neural model: structural k-NN transfer.

For an S1 test pair (A known, B novel), the neural model must LEARN structure->interaction
and fails on the tail. Instead, borrow directly: find B's k nearest KNOWN drugs by ECFP
Tanimoto, and score each tail label by the (similarity-weighted) presence of that label in
A's ACTUAL training interactions with those neighbours:

    score(A,B,label) = sum_j  sim(B, B'_j) * Y_train[(A, B'_j), label]

This uses the known drug A's real interaction profile (which the neural net underuses) and
similarity as the only inductive bridge to the novel drug. If tail interactions carry ANY
local structural signal, this should beat the neural chance-level (~0.52). If it too is at
chance, the tail limit for novel drugs is fundamental, confirmed by a second method.

  python scripts/knn_structural_transfer.py [K] [seed1,seed2,...]
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import load_npz
from sklearn.metrics import roc_auc_score
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_layered_experiment as RLE
from run_enzyme_layered import partition_drugs, load_drug_universe, COLD_RATIOS
RDLogger.DisableLog("rdApp.*")
RQ5 = ROOT / "artifacts/research/rq5"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 15
SEEDS = [int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else "42,123,456")]
SIM = sys.argv[3] if len(sys.argv) > 3 else "ecfp"   # ecfp | target | combined


def main() -> int:
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    Y = load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); Y.data = np.ones_like(Y.data)
    band_index = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    cold = pairs["split"].to_numpy()
    tf = np.asarray(Y[np.where(cold == "train")[0]].sum(0)).ravel().astype(int)
    band_index = band_index.sort_values("col").reset_index(drop=True)
    band_index["train_freq"] = tf[band_index["col"].to_numpy()]
    cfg = yaml.safe_load((ROOT / "configs/layered_ddi.yaml").read_text())
    layer_cols = RLE.build_layer_cols(band_index, cfg["stratification"])
    tail = {b: np.array(layer_cols[b], int) for b in ("rare", "serious_rare")}
    print(f"K={K} seeds={SEEDS} | tail sizes: rare={len(tail['rare'])} serious_rare={len(tail['serious_rare'])}", flush=True)

    # ECFP per drug
    sm = pd.read_csv(ROOT / "data/drug_smiles_map.csv", dtype={"rxnorm_id": str})
    fp = {}
    for rx, s in zip(sm["rxnorm_id"], sm["smiles"]):
        if isinstance(s, str):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                fp[rx] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
    A_id = pairs["ID1"].to_numpy(); B_id = pairs["ID2"].to_numpy()
    # target/mechanism vectors (drug x top-60 target genes), aligned to rxnorm_id
    tgt = np.load(ROOT / "data/external/dgidb/drug_target_top.npz", allow_pickle=True)
    tvec = {}
    for i, rx in enumerate(tgt["ids"]):
        v = tgt["matrix"][i]
        if tgt["mask"][i] > 0 and v.sum() > 0:
            tvec[str(rx)] = v / (np.linalg.norm(v) + 1e-9)
    print(f"sim={SIM} | drugs with target vector: {len(tvec)}", flush=True)
    # training-pair row lookup (unordered), only pairs with both SMILES
    drugs = load_drug_universe()

    def key(a, b): return (a, b) if a < b else (b, a)

    results = {b: [] for b in ("rare", "serious_rare")}
    cover = {b: [] for b in ("rare", "serious_rare")}
    for seed in SEEDS:
        part = partition_drugs(drugs, "label_blind_random", COLD_RATIOS, seed)
        sp1 = np.array([part.get(x, "?") for x in A_id]); sp2 = np.array([part.get(x, "?") for x in B_id])
        both_smiles = np.array([a in fp and b in fp for a, b in zip(A_id, B_id)])
        # S1 test: exactly one drug in test partition
        s1 = (((sp1 == "test") & (sp2 == "train")) | ((sp1 == "train") & (sp2 == "test"))) & both_smiles
        tr = (sp1 == "train") & (sp2 == "train") & both_smiles
        test_rows = np.where(s1)[0]
        known_fp = [d for d in fp if part.get(d) == "train"]
        kfps = [fp[d] for d in known_fp]
        known_tg = [d for d in tvec if part.get(d) == "train"]
        ktm = np.stack([tvec[d] for d in known_tg]) if known_tg else np.zeros((0, 60), np.float32)
        train_row = {}
        for r in np.where(tr)[0]:
            train_row[key(A_id[r], B_id[r])] = r
        # neighbours for each novel drug appearing in test, by the chosen similarity
        novel = set()
        for r in test_rows:
            novel.add(B_id[r] if sp2[r] == "test" else A_id[r])

        def neighbors(d):
            sc = {}
            if SIM in ("ecfp", "combined") and d in fp:
                s = np.array(DataStructs.BulkTanimotoSimilarity(fp[d], kfps))
                wgt = 0.5 if SIM == "combined" else 1.0
                for i, b in enumerate(known_fp):
                    if s[i] > 0:
                        sc[b] = sc.get(b, 0.0) + wgt * float(s[i])
            if SIM in ("target", "combined") and d in tvec and len(known_tg):
                cs = ktm @ tvec[d]
                wgt = 0.5 if SIM == "combined" else 1.0
                for i, b in enumerate(known_tg):
                    if cs[i] > 0:
                        sc[b] = sc.get(b, 0.0) + wgt * float(cs[i])
            return sorted(sc.items(), key=lambda x: -x[1])[:K]
        nbr = {d: neighbors(d) for d in novel}
        # build M (n_test x n_pairs): weighted training-pair rows
        rows, cols, vals = [], [], []
        for t, r in enumerate(test_rows):
            if sp2[r] == "test":
                anchor, nov = A_id[r], B_id[r]
            else:
                anchor, nov = B_id[r], A_id[r]
            for bp, w in nbr[nov]:
                tr_r = train_row.get(key(anchor, bp))
                if tr_r is not None:
                    rows.append(t); cols.append(tr_r); vals.append(w)
        M = sp.csr_matrix((vals, (rows, cols)), shape=(len(test_rows), Y.shape[0]))
        for b in ("rare", "serious_rare"):
            cols_b = tail[b]
            Ytail = Y[:, cols_b]
            S = (M @ Ytail).tocsc()
            Ytest = Y[test_rows][:, cols_b].tocsc()
            aucs = []
            for j in range(len(cols_b)):
                yt = Ytest[:, j].toarray().ravel()
                if 0 < yt.sum() < len(yt):
                    aucs.append(roc_auc_score(yt, S[:, j].toarray().ravel()))
            results[b].append(np.mean(aucs)); cover[b].append(len(aucs) / len(cols_b))
        print(f"  seed {seed}: rare={results['rare'][-1]:.3f} (cov {cover['rare'][-1]:.0%})  "
              f"serious_rare={results['serious_rare'][-1]:.3f} (cov {cover['serious_rare'][-1]:.0%})  "
              f"n_test={len(test_rows):,}", flush=True)

    print("\n=== structural k-NN transfer, S1 (one drug novel), macro-AUROC ===")
    for b in ("rare", "serious_rare"):
        print(f"  {b:13s}: {np.mean(results[b]):.3f} ± {np.std(results[b]):.3f}   "
              f"(neural S1 was {'0.519' if b=='rare' else '0.526'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

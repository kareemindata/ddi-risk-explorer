#!/usr/bin/env python
"""Full-data, no-silent-drop RQ5 dataset prep (multi-modal, modality-aware).

Core principle: in healthcare the rare/inconvenient tail is NOT discarded. The
full RQ5 system keeps ALL 211,989 TWOSIDES pairs and ALL 42.92M associations.
Drugs without a molecular graph (inorganic electrolytes, biologics, peptides,
vaccines, fixed-dose combinations, unresolved small molecules) are NOT removed —
they are routed through non-graph representations (RxNorm id, name text,
encodability category) and flagged with missing-modality indicators.

The molecular-graph branch covers only graph-encodable drugs; that restriction
is recorded for the graph-only ABLATION, never used to shrink the main dataset.

Artifacts:
  rq5_full_pairs_dataset.csv         all pairs: ID1,ID2,names,modality,classes,split
  rq5_pair_modality_map.csv          per pair: n_graphs (two/one/no graph)
  rq5_drug_representation_map.csv     per drug: graph/name/id/category availability
  rq5_full_labels.npz                 sparse multi-hot (all_pairs x all reachable)
  rq5_full_pair_order.csv             CSR row order + split
  rq5_drug_graph_emb.npz              frozen GINE emb for graph-encodable drugs
  rq5_drug_id_vocab.csv               id -> integer index (ALL drugs)
  rq5_drug_name_tokens.json           name -> token-id list (ALL drugs)
  rq5_full_data_manifest.json         the full-data system manifest
  rq5_graph_subset_ablation_manifest.json   the graph-only ablation scope

Run:
    python scripts/prep_rq5_fulldata.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

from src.ddi_risk_explorer.research.config import ResearchConfig, band_of  # noqa: E402
from src.ddi_risk_explorer.features.graphs import smiles_to_graph  # noqa: E402
from src.ddi_risk_explorer.models.se_head import TwoSidesModel  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("prep_rq5_full")

RQ5 = ROOT / "artifacts" / "research" / "rq5"
SEED = 42
TEST_DRUG_FRAC = 0.15
VAL_DRUG_FRAC = 0.10

# encodability reason -> fine modality category (for the category embedding)
FINE_CATEGORY = {
    "resolved": "small_molecule",
    "encodable_unmapped": "small_molecule_unmapped",
    "biologic_macromolecule": "biologic",
    "biologic_vaccine": "vaccine",
    "mixture_or_combination": "combination",
    "combination": "combination",
    "trivial_fragment": "inorganic",
}


def build_drug_representation_map() -> pd.DataFrame:
    """Per drug: name, encodability class, fine category, and which modalities
    are available (graph / id / name). EVERY drug gets id + name; graph only for
    resolved small molecules."""
    inv = pd.read_csv(ROOT / "data" / "drug_inventory.csv", dtype={"rxnorm_id": str})
    enc = pd.read_csv(ROOT / "data" / "drug_encodability.csv", dtype={"rxnorm_id": str})
    cls_of = dict(zip(enc["rxnorm_id"], enc["class"]))

    # fine category from failure / invalid reasons
    reason_of: dict[str, str] = {}
    for f, col in [(ROOT / "data" / "drug_resolution_failures.csv", "failure_reason"),
                   (ROOT / "data" / "invalid_smiles.csv", "reason")]:
        if f.exists():
            d = pd.read_csv(f, dtype={"rxnorm_id": str})
            if col in d.columns:
                for rid, rs in zip(d["rxnorm_id"], d[col]):
                    reason_of.setdefault(str(rid), rs)

    resolved = set(pd.read_csv(ROOT / "data" / "drug_smiles_map_validated.csv",
                               dtype={"rxnorm_id": str})["rxnorm_id"])

    rows = []
    for _, r in inv.iterrows():
        rid = r["rxnorm_id"]
        cls = cls_of.get(rid, "unknown")
        if cls == "resolved":
            fine = "small_molecule"
        elif cls == "encodable_unmapped":
            fine = "small_molecule_unmapped"
        else:
            fine = FINE_CATEGORY.get(reason_of.get(rid, ""), "other_nongraph")
        rows.append({
            "rxnorm_id": rid, "name": r["name"], "n_pair_rows": r["n_pair_rows"],
            "encodability_class": cls, "fine_category": fine,
            "has_graph": rid in resolved, "has_id": True, "has_name": isinstance(r["name"], str),
        })
    return pd.DataFrame(rows)


_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize_name(name: str) -> list[str]:
    if not isinstance(name, str):
        return []
    return _TOKEN.findall(name.lower())


def precompute_graph_embeddings(device) -> dict[str, np.ndarray]:
    """Frozen GINE embedding for EVERY graph-encodable (validated) drug."""
    vmap = pd.read_csv(ROOT / "data" / "drug_smiles_map_validated.csv",
                       dtype={"rxnorm_id": str})
    model = TwoSidesModel.from_drugbank_checkpoint(
        ROOT / "artifacts" / "checkpoints" / "model.pt",
        num_labels=1, device=device, freeze_encoder=True)
    enc = model.encoder.eval()
    ids = vmap["rxnorm_id"].tolist()
    smis = vmap["canonical_smiles"].tolist()
    emb = {}
    B = 256
    with torch.no_grad():
        for i in range(0, len(ids), B):
            graphs, ok = [], []
            for rid, smi in zip(ids[i:i + B], smis[i:i + B]):
                g = smiles_to_graph(smi)
                if g is not None:
                    graphs.append(g); ok.append(rid)
            if not graphs:
                continue
            batch = Batch.from_data_list(graphs).to(device)
            node = enc(batch.x, batch.edge_index, batch.edge_attr)
            pooled = enc.pool(node, batch.batch).cpu().numpy()
            for rid, v in zip(ok, pooled):
                emb[rid] = v.astype(np.float32)
    log.info("graph embeddings: %d/%d validated drugs", len(emb), len(ids))
    return emb


def cold_drug_split(all_drugs, seed=SEED):
    rng = np.random.default_rng(seed)
    drugs = np.array(sorted(all_drugs)); rng.shuffle(drugs)
    n_test = int(round(len(drugs) * TEST_DRUG_FRAC))
    n_val = int(round(len(drugs) * VAL_DRUG_FRAC))
    return set(drugs[:n_test]), set(drugs[n_test:n_test + n_val])


def main() -> int:
    cfg = ResearchConfig()
    device = torch.device(cfg.resolve_device())
    RQ5.mkdir(parents=True, exist_ok=True)

    # ---- drug representation map (ALL drugs) ----
    rep = build_drug_representation_map()
    rep.to_csv(RQ5 / "rq5_drug_representation_map.csv", index=False)
    log.info("drugs: %d (has_graph=%d)", len(rep), int(rep["has_graph"].sum()))
    name_of = dict(zip(rep["rxnorm_id"], rep["name"]))
    cls_of = dict(zip(rep["rxnorm_id"], rep["encodability_class"]))
    fine_of = dict(zip(rep["rxnorm_id"], rep["fine_category"]))
    hasg_of = dict(zip(rep["rxnorm_id"], rep["has_graph"]))

    # ---- id vocab + name tokens (ALL drugs) ----
    all_ids = rep["rxnorm_id"].tolist()
    id_vocab = {rid: i for i, rid in enumerate(all_ids)}
    pd.DataFrame({"rxnorm_id": all_ids, "id_index": range(len(all_ids))}).to_csv(
        RQ5 / "rq5_drug_id_vocab.csv", index=False)
    tok_vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    name_tokens = {}
    for rid in all_ids:
        toks = tokenize_name(name_of.get(rid, ""))
        ids_ = []
        for t in toks:
            if t not in tok_vocab:
                tok_vocab[t] = len(tok_vocab)
            ids_.append(tok_vocab[t])
        name_tokens[rid] = ids_ or [tok_vocab["<unk>"]]
    (RQ5 / "rq5_drug_name_tokens.json").write_text(
        json.dumps({"token_vocab": tok_vocab, "drug_tokens": name_tokens}))
    log.info("name token vocab: %d", len(tok_vocab))

    # ---- graph embeddings (graph-encodable drugs only) ----
    gemb = precompute_graph_embeddings(device)
    if gemb:
        np.savez_compressed(RQ5 / "rq5_drug_graph_emb.npz",
                            ids=np.array(list(gemb)), emb=np.stack(list(gemb.values())))

    # ---- stream FULL clean CSV: all unique pairs + label matrix ----
    label_index = pd.read_csv(cfg.tables_dir / "label_index.csv",
                              dtype={"meddra_id": str})
    sev_of = dict(zip(label_index["meddra_id"], label_index["severity"]))
    lname_of = dict(zip(label_index["meddra_id"], label_index["name"]))
    reachable = sorted(label_index["meddra_id"])     # ALL labels reachable over full data
    col_of = {l: i for i, l in enumerate(reachable)}

    pair_index: dict[str, int] = {}
    pair_drugs: list[tuple] = []
    rows_i, cols_i = [], []
    n = 0
    for ch in pd.read_csv(cfg.twosides_csv, chunksize=4_000_000, dtype=str,
                          usecols=["ID1", "ID2", "Y"]):
        ch = ch[ch["ID1"] != "drug_1_rxnorn_id"]
        for a, b, y in zip(ch["ID1"], ch["ID2"], ch["Y"]):
            pid = a + "_" + b
            ri = pair_index.get(pid)
            if ri is None:
                ri = len(pair_index)
                pair_index[pid] = ri
                pair_drugs.append((a, b))
            ci = col_of.get(y)
            if ci is not None:
                rows_i.append(ri); cols_i.append(ci)
        n += len(ch)
        log.info("  streamed %d rows | pairs %d", n, len(pair_index))

    n_pairs = len(pair_index)
    Y = sp.csr_matrix((np.ones(len(rows_i), np.float32),
                       (np.array(rows_i, np.int32), np.array(cols_i, np.int32))),
                      shape=(n_pairs, len(reachable)))
    sp.save_npz(RQ5 / "rq5_full_labels.npz", Y)
    log.info("FULL label matrix: %s nnz=%d", Y.shape, Y.nnz)

    # ---- cold-drug split over ALL drugs ----
    all_drugs = set(a for a, _ in pair_drugs) | set(b for _, b in pair_drugs)
    test_d, val_d = cold_drug_split(all_drugs)

    def split_of(a, b):
        if a in test_d or b in test_d:
            return "test"
        if a in val_d or b in val_d:
            return "valid"
        return "train"

    # ---- full pairs dataset + modality map ----
    pair_rows, mod_rows = [], []
    for pid, ri in pair_index.items():
        a, b = pair_drugs[ri]
        g1, g2 = bool(hasg_of.get(a, False)), bool(hasg_of.get(b, False))
        ng = int(g1) + int(g2)
        modality = {2: "two_graph", 1: "one_graph", 0: "no_graph"}[ng]
        sp_ = split_of(a, b)
        pair_rows.append({
            "pair_id": pid, "row": ri, "ID1": a, "ID2": b,
            "name1": name_of.get(a, ""), "name2": name_of.get(b, ""),
            "has_graph1": g1, "has_graph2": g2,
            "class1": cls_of.get(a, "unknown"), "class2": cls_of.get(b, "unknown"),
            "fine1": fine_of.get(a, ""), "fine2": fine_of.get(b, ""),
            "modality": modality, "split": sp_,
        })
        mod_rows.append({"pair_id": pid, "n_graphs": ng, "modality": modality})
    pairs_df = pd.DataFrame(pair_rows).sort_values("row").reset_index(drop=True)
    pairs_df.to_csv(RQ5 / "rq5_full_pairs_dataset.csv", index=False)
    pd.DataFrame(mod_rows).to_csv(RQ5 / "rq5_pair_modality_map.csv", index=False)
    pairs_df[["pair_id", "ID1", "ID2", "split"]].to_csv(
        RQ5 / "rq5_full_pair_order.csv", index=False)

    mod_counts = pairs_df["modality"].value_counts().to_dict()
    split_counts = pairs_df["split"].value_counts().to_dict()

    # ---- label band index over FULL data (train frequency) ----
    train_rows = set(pairs_df.loc[pairs_df["split"] == "train", "row"])
    Ytr = Y[sorted(train_rows)]
    train_freq = np.asarray(Ytr.sum(0)).ravel().astype(int)
    band_rows = []
    from src.ddi_risk_explorer.research.config import SEVERITY_WEIGHTS
    for lbl, col in col_of.items():
        tf = int(train_freq[col])
        band_rows.append({
            "meddra_id": lbl, "name": lname_of.get(lbl, ""), "col": col,
            "train_freq": tf, "band": band_of(tf),
            "severity": sev_of.get(lbl, "moderate"),
        })
    pd.DataFrame(band_rows).to_csv(RQ5 / "rq5_full_label_band_index.csv", index=False)

    # ---- manifests ----
    full_manifest = {
        "principle": "no pair removed; non-graph drugs routed via id/name/category",
        "n_pairs": n_pairs, "n_associations": int(Y.nnz),
        "n_drugs": len(all_drugs), "n_drugs_with_graph": int(rep["has_graph"].sum()),
        "n_reachable_labels": len(reachable),
        "modality_counts": mod_counts,
        "split": {"strategy": "cold_drug", **split_counts,
                  "test_drug_frac": TEST_DRUG_FRAC, "val_drug_frac": VAL_DRUG_FRAC},
        "fine_category_counts": rep["fine_category"].value_counts().to_dict(),
        "representations": ["graph(if available)", "rxnorm_id", "name_tokens",
                            "fine_category", "has_graph_flags"],
        "artifacts": {
            "pairs": "rq5_full_pairs_dataset.csv",
            "modality_map": "rq5_pair_modality_map.csv",
            "drug_representation_map": "rq5_drug_representation_map.csv",
            "labels": "rq5_full_labels.npz",
            "pair_order": "rq5_full_pair_order.csv",
            "graph_emb": "rq5_drug_graph_emb.npz",
            "id_vocab": "rq5_drug_id_vocab.csv",
            "name_tokens": "rq5_drug_name_tokens.json",
            "band_index": "rq5_full_label_band_index.csv",
        },
    }
    (RQ5 / "rq5_full_data_manifest.json").write_text(json.dumps(full_manifest, indent=2))

    graph_pairs = int((pairs_df["modality"] == "two_graph").sum())
    ablation_manifest = {
        "role": "ABLATION ONLY — not the main RQ5 claim",
        "scope": "pairs where BOTH drugs are graph-encodable (modality=two_graph)",
        "n_pairs_graph_only": graph_pairs,
        "n_pairs_full": n_pairs,
        "fraction_of_full": round(graph_pairs / n_pairs, 4),
        "purpose": "quantify what is gained/lost by restricting to molecular graphs",
    }
    (RQ5 / "rq5_graph_subset_ablation_manifest.json").write_text(
        json.dumps(ablation_manifest, indent=2))

    print("\n" + "=" * 72)
    print(" RQ5 FULL-DATA PREP COMPLETE (no pair removed)")
    print("=" * 72)
    print(f"  pairs (ALL)            : {n_pairs:,}")
    print(f"  associations           : {Y.nnz:,}")
    print(f"  drugs                  : {len(all_drugs):,} "
          f"(with graph: {int(rep['has_graph'].sum()):,})")
    print(f"  reachable labels       : {len(reachable):,}")
    print(f"  modality counts        : {mod_counts}")
    print(f"  fine-category counts   : {rep['fine_category'].value_counts().to_dict()}")
    print(f"  cold-drug split        : {split_counts}")
    print(f"  graph-only ablation    : {graph_pairs:,} pairs "
          f"({100*graph_pairs/n_pairs:.1f}% of full)")
    print(f"  artifacts -> {RQ5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

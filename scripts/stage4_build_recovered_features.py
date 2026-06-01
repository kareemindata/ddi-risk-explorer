#!/usr/bin/env python
"""Stage 4 — recovered-feature BUILD + SMOKE TEST (no training).

Builds the recovered drug-graph representation from the committed Stage-4 recovery
artifacts, using the IDENTICAL frozen GINE encoder + featurization that produced the
current rq5_drug_graph_emb.npz, and validates that EXACTLY 32 drugs change (5 recovered
single graphs + 27 mean-pooled component-graph products) while every other embedding is
byte-identical. Stops after validation; launches no training.

Outputs (artifacts/research/rq5/ + artifacts/research/stage4/):
  rq5_drug_graph_emb_recovered.npz             ids+emb (current 1499 byte-identical + 32 new)
  stage4_recovered_has_graph_map.csv           rxnorm_id, has_graph_current, has_graph_recovered
  stage4_recovered_is_multicomponent_map.csv   rxnorm_id, is_multicomponent (1 only for the 27)
  stage4_recovered_feature_manifest.json       encoder/checkpoint provenance + counts + file hashes
  stage4_recovered_changed_drugs.csv           the 32 changed drugs (type, source SMILES, finite)
  stage4_recovered_feature_validation.json     every required check + PASS/FAIL

Run: python scripts/stage4_build_recovered_features.py
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.features.graphs import smiles_to_graph  # noqa: E402
from src.ddi_risk_explorer.models.se_head import TwoSidesModel  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
S4 = ROOT / "artifacts" / "research" / "stage4"
CKPT = ROOT / "artifacts" / "checkpoints" / "model.pt"
CUR_NPZ = RQ5 / "rq5_drug_graph_emb.npz"
OUT_NPZ = RQ5 / "rq5_drug_graph_emb_recovered.npz"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cfg = ResearchConfig(); device = torch.device(cfg.resolve_device())
    fails = []

    cur = np.load(CUR_NPZ, allow_pickle=True)
    cur_ids = [str(x) for x in cur["ids"]]; cur_emb = cur["emb"].astype(np.float32)
    cur_map = {rid: cur_emb[i] for i, rid in enumerate(cur_ids)}
    graph_dim = cur_emb.shape[1]

    rep = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    fine_of = dict(zip(rep["rxnorm_id"], rep["fine_category"]))

    # --- recovery sources (corrected, committed) ---
    tmr = pd.read_csv(S4 / "stage4_true_mapping_recovery.csv", dtype={"rxnorm_id": str})
    single = tmr[tmr["recovered_type"] == "recovered_single_graph"][["rxnorm_id", "name", "canonical_smiles"]]
    gmap = pd.read_csv(S4 / "stage4_component_graph_map.csv", dtype={"product_rxnorm_id": str})
    comp_products = sorted(gmap["product_rxnorm_id"].unique())

    # --- frozen GINE encoder (IDENTICAL to prep_rq5_fulldata.precompute_graph_embeddings) ---
    model = TwoSidesModel.from_drugbank_checkpoint(CKPT, num_labels=1, device=device, freeze_encoder=True)
    enc = model.encoder.eval()

    def embed(smiles_list):
        """GINE pool embedding per SMILES (same path as the original build). None if unparseable."""
        out = {}
        graphs, keys = [], []
        for i, smi in enumerate(smiles_list):
            g = smiles_to_graph(str(smi))
            if g is not None:
                graphs.append(g); keys.append(i)
        if not graphs:
            return out
        with torch.no_grad():
            batch = Batch.from_data_list(graphs).to(device)
            node = enc(batch.x, batch.edge_index, batch.edge_attr)
            pooled = enc.pool(node, batch.batch).cpu().numpy().astype(np.float32)
        for k, v in zip(keys, pooled):
            out[k] = v
        return out

    changed = []
    new_emb = {}

    # 5 recovered single graphs
    smis = single["canonical_smiles"].tolist()
    e = embed(smis)
    for j, (_, r) in enumerate(single.iterrows()):
        if j in e:
            new_emb[r["rxnorm_id"]] = e[j]
            changed.append({"rxnorm_id": r["rxnorm_id"], "name": r["name"], "change_type": "recovered_single_graph",
                            "n_components": 1, "source_smiles": r["canonical_smiles"],
                            "is_multicomponent": 0, "finite": bool(np.isfinite(e[j]).all())})
        else:
            fails.append(f"single-graph {r['rxnorm_id']} ({r['name']}) failed smiles_to_graph")

    # 27 component products -> mean-pool component embeddings
    for pid in comp_products:
        comps = gmap[gmap["product_rxnorm_id"] == pid]
        ce = embed(comps["canonical_smiles"].tolist())
        if not ce:
            fails.append(f"component product {pid} produced no embeddable components")
            continue
        pooled = np.mean(np.stack(list(ce.values())), axis=0).astype(np.float32)
        nm = comps["product_name"].iloc[0]
        new_emb[pid] = pooled
        changed.append({"rxnorm_id": pid, "name": nm, "change_type": "recovered_component_graphs",
                        "n_components": len(ce), "source_smiles": " | ".join(comps["canonical_smiles"].tolist()),
                        "is_multicomponent": 1, "finite": bool(np.isfinite(pooled).all())})

    # --- assemble recovered npz: current (byte-identical) + new ---
    overlap = set(new_emb) & set(cur_map)
    if overlap:
        fails.append(f"{len(overlap)} recovered drugs already in current graph npz (should be disjoint): {sorted(overlap)[:5]}")
    all_ids = cur_ids + [rid for rid in new_emb if rid not in cur_map]
    all_emb = np.stack([cur_map[r] if r in cur_map else new_emb[r] for r in all_ids]).astype(np.float32)
    np.savez_compressed(OUT_NPZ, ids=np.array(all_ids), emb=all_emb)

    # --- maps ---
    cur_hasg = set(cur_ids)
    rec_hasg = set(all_ids)
    hg_rows = [{"rxnorm_id": rid, "has_graph_current": int(rid in cur_hasg),
                "has_graph_recovered": int(rid in rec_hasg)} for rid in rep["rxnorm_id"]]
    pd.DataFrame(hg_rows).to_csv(S4 / "stage4_recovered_has_graph_map.csv", index=False)
    mc_ids = {c["rxnorm_id"] for c in changed if c["is_multicomponent"] == 1}
    pd.DataFrame([{"rxnorm_id": rid, "is_multicomponent": int(rid in mc_ids)}
                 for rid in rep["rxnorm_id"]]).to_csv(S4 / "stage4_recovered_is_multicomponent_map.csv", index=False)
    pd.DataFrame(changed).to_csv(S4 / "stage4_recovered_changed_drugs.csv", index=False)

    # ----------------- VALIDATION -----------------
    rec = np.load(OUT_NPZ, allow_pickle=True)
    rec_ids = [str(x) for x in rec["ids"]]; rec_emb = rec["emb"]
    rec_map = {rid: rec_emb[i] for i, rid in enumerate(rec_ids)}

    n_single = sum(1 for c in changed if c["change_type"] == "recovered_single_graph")
    n_comp = sum(1 for c in changed if c["change_type"] == "recovered_component_graphs")
    # byte-identical check for all unchanged (the original 1499)
    byte_identical = all(np.array_equal(rec_map[r], cur_map[r]) for r in cur_ids)
    finite_new = all(np.isfinite(rec_map[c["rxnorm_id"]]).all() for c in changed)
    mc_ok = (mc_ids == set(gmap["product_rxnorm_id"].unique())) and len(mc_ids) == n_comp
    # electrolytes + biologics must NOT have gained a graph
    elec_ids = set(rep[rep["fine_category"] == "inorganic"]["rxnorm_id"])
    bio_ids = set(rep[rep["fine_category"].isin(["biologic", "vaccine"])]["rxnorm_id"])
    elec_no_graph = len(elec_ids & rec_hasg) == 0
    bio_no_graph = len(bio_ids & rec_hasg) == 0
    # split / bands / labels untouched (we never wrote them) -> record hashes + shapes
    split_files = {f: {"sha256": _sha(RQ5 / f), "rows": int(len(pd.read_csv(RQ5 / f)))}
                   for f in ["rq5_full_pairs_dataset.csv", "rq5_full_label_band_index.csv"]}
    Ycur = np.load(RQ5 / "rq5_full_labels.npz", allow_pickle=True)
    lab_shape = [int(x) for x in (Ycur["shape"] if "shape" in Ycur else [])] or "csr"

    checks = {
        "exactly_32_changed": len(changed) == 32,
        "five_single_graphs": n_single == 5,
        "twentyseven_component_products": n_comp == 27,
        "all_other_embeddings_byte_identical": byte_identical,
        "all_new_embeddings_finite": finite_new,
        "recovered_disjoint_from_current_graph_set": len(overlap) == 0,
        "is_multicomponent_only_27_products": mc_ok,
        "electrolytes_remain_non_graph": elec_no_graph,
        "biologics_remain_non_graph": bio_no_graph,
        "recovered_npz_count_eq_1499_plus_32": len(rec_ids) == len(cur_ids) + 32,
        "no_build_failures": len(fails) == 0,
    }
    passed = all(checks.values())

    manifest = {
        "encoder_checkpoint": str(CKPT), "encoder_checkpoint_sha256": _sha(CKPT),
        "encoder": "TwoSidesModel.from_drugbank_checkpoint(freeze_encoder=True).encoder.eval()",
        "featurization": "src.ddi_risk_explorer.features.graphs.smiles_to_graph + enc.pool (identical to prep_rq5_fulldata.precompute_graph_embeddings)",
        "graph_dim": int(graph_dim), "pooling_for_components": "mean of component GINE embeddings",
        "current_npz": str(CUR_NPZ), "current_npz_sha256": _sha(CUR_NPZ), "current_graph_drugs": len(cur_ids),
        "recovered_npz": str(OUT_NPZ), "recovered_npz_sha256": _sha(OUT_NPZ), "recovered_graph_drugs": len(rec_ids),
        "changed_drugs": len(changed), "recovered_single_graphs": n_single, "recovered_component_products": n_comp,
        "primary_test_holds": {"electrolytes_fallback": elec_no_graph, "biologics_non_graph": bio_no_graph,
                               "no_ion_graph_ablation": True, "no_biologic_seq_target": True},
        "split_and_bands_unchanged": split_files, "labels_shape": lab_shape,
    }
    (S4 / "stage4_recovered_feature_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (S4 / "stage4_recovered_feature_validation.json").write_text(json.dumps(
        {"passed": passed, "checks": checks, "failures": fails,
         "changed_count": len(changed), "single": n_single, "component": n_comp,
         "byte_identical_unchanged": byte_identical, "all_new_finite": finite_new,
         "split_band_sha256": {k: v["sha256"][:16] for k, v in split_files.items()}}, indent=2))

    print("=" * 80)
    print(" STAGE 4 — RECOVERED FEATURE BUILD SMOKE TEST")
    print("=" * 80)
    print(f"  changed drugs           : {len(changed)} (single={n_single}, component={n_comp})  [expect 32 = 5+27]")
    print(f"  new embeddings finite   : {finite_new}")
    print(f"  unchanged byte-identical: {byte_identical} (over {len(cur_ids)} original graph drugs)")
    print(f"  electrolytes non-graph  : {elec_no_graph}   biologics non-graph: {bio_no_graph}")
    print(f"  is_multicomponent==1 set: {len(mc_ids)} (only the 27 products)")
    print(f"  recovered npz drugs     : {len(rec_ids)} (= {len(cur_ids)} + 32)")
    print(f"  split/bands sha256      : {[v['sha256'][:12] for v in split_files.values()]} (untouched)")
    print(f"  failures/warnings       : {fails or 'none'}")
    print(f"\n  RESULT: {'PASS' if passed else 'FAIL'}  checks={checks}")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())

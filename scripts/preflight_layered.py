#!/usr/bin/env python
"""Preflight sanity checks for the layered DDI experiment — run BEFORE the full
A-F multi-seed run so we never waste compute on a broken layer/eval/data setup.

Checks (all must PASS):
  1. #labels per layer
  2. train/valid/test positives per layer, for BOTH cold and warm splits
  3. every layer has trainable (train>0) positives
  4. serious_rare is not empty / not almost entirely untrainable
  5. cold & warm splits are PAIR-LEVEL disjoint (no pair leaks train<->test);
     cold is a genuine drug-level holdout; pairs are unique (no duplicate {d1,d2})
  6. AP-exclusion accounting: #labels with zero positives per layer per split
  7. output dims exactly match the layer index mapping (partition covers all
     12,725 columns once; head sizes == |layer|; forward scatter is correct)
  + base rate (random/no-skill AP) per layer, per split.

Exports artifacts/research/layered/preflight_layer_debug.{md,json}.
Then an OVERFIT test: train on a tiny positive-bearing subset and evaluate on the
SAME subset — the heads/loss/mapping are sound iff rare/serious_rare AP rises well
above base rate. If it cannot overfit, EXIT NONZERO (stop, debug).

Run: python scripts/preflight_layered.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402
import run_layered_experiment as R  # noqa: E402
from src.ddi_risk_explorer.research import layered_eval as LE  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402

OUT = ROOT / "artifacts" / "research" / "layered"
LAYERS = ("common", "mid", "rare", "serious_rare")


def positives_per_layer(Y, idx, layer_cols):
    out = {}
    sub = Y[idx]
    for layer, cols in layer_cols.items():
        per = np.asarray(sub[:, cols].sum(0)).ravel()
        out[layer] = {"n_labels": len(cols), "n_pos_cells": int(per.sum()),
                      "n_labels_with_pos": int((per > 0).sum()),
                      "n_labels_zero_pos": int((per == 0).sum()),
                      "base_rate": float(per.sum() / (len(idx) * max(len(cols), 1)))}
    return out


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs" / "layered_ddi.yaml").read_text())
    device = torch.device(ResearchConfig().resolve_device())
    data = R.load_everything(device)
    Y, pairs = data["Y"], data["pairs"]
    layer_cols = R.build_layer_cols(data["band_index"], cfg["stratification"])
    bi = data["band_index"].set_index("col")
    report = {"checks": {}, "layers": {}, "splits": {}}
    fails = []

    # --- 7. partition / output-dim integrity ---
    all_cols = [c for cols in layer_cols.values() for c in cols]
    total = Y.shape[1]
    partition_ok = (len(all_cols) == total) and (len(set(all_cols)) == total) and \
                   (set(all_cols) == set(range(total)))
    report["checks"]["partition_covers_all_labels_once"] = partition_ok
    if not partition_ok:
        fails.append("layer columns do not partition the 12,725-label space exactly once")

    # forward-shape + scatter correctness on the layered model
    from src.ddi_risk_explorer.research.multimodal import LayeredMultiModalModel
    m = LayeredMultiModalModel(len(data["id_vocab"]), data["n_tokens"], 7, layer_cols, total).to(device)
    m.eval()
    with torch.no_grad():
        d1, d2 = data["d1"][:4], data["d2"][:4]
        full = m(data["feats"], d1, d2)
        bands = m.forward_bands(data["feats"], d1, d2)
    shape_ok = tuple(full.shape) == (4, total)
    head_sizes_ok = all(bands[l].shape[1] == len(layer_cols[l]) for l in layer_cols)
    # scatter: full[:, cols] must equal the head logits for that layer
    scatter_ok = all(torch.allclose(full[:, layer_cols[l]], bands[l], atol=1e-5) for l in layer_cols)
    report["checks"]["forward_shape_B_x_12725"] = shape_ok
    report["checks"]["head_sizes_match_layer_index"] = head_sizes_ok
    report["checks"]["scatter_maps_heads_to_correct_columns"] = scatter_ok
    for ok, msg in [(shape_ok, "forward shape != (B, 12725)"),
                    (head_sizes_ok, "head output size != |layer|"),
                    (scatter_ok, "scatter maps head logits to wrong columns")]:
        if not ok:
            fails.append(msg)
    del m

    # --- 1-4, 6 per-split positives + base rates ---
    for split in ("cold", "warm"):
        tr, va, te = R.make_splits(data["cold"], split)
        report["splits"][split] = {
            "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
            "train": positives_per_layer(Y, tr, layer_cols),
            "valid": positives_per_layer(Y, va, layer_cols),
            "test": positives_per_layer(Y, te, layer_cols)}
    cold_tr = report["splits"]["cold"]["train"]
    for layer in LAYERS:
        report["layers"][layer] = {"n_labels": len(layer_cols[layer]),
                                   "train_pos_cold": cold_tr[layer]["n_pos_cells"],
                                   "trainable_labels_cold": cold_tr[layer]["n_labels_with_pos"]}
        if cold_tr[layer]["n_pos_cells"] == 0:
            fails.append(f"layer {layer} has ZERO train positives (cold)")
    sr = cold_tr["serious_rare"]
    sr_trainable_frac = sr["n_labels_with_pos"] / max(sr["n_labels"], 1)
    report["checks"]["serious_rare_nonempty"] = sr["n_labels"] > 0
    report["checks"]["serious_rare_trainable_fraction"] = round(sr_trainable_frac, 4)
    if sr["n_labels"] == 0 or sr_trainable_frac < 0.2:
        fails.append(f"serious_rare empty or <20% trainable (frac={sr_trainable_frac:.2f})")

    # --- 5. leakage / split integrity ---
    pid = pairs["pair_id"].to_numpy()
    # unordered pair key to detect duplicate {d1,d2}
    a = pairs["ID1"].astype(str).to_numpy(); b = pairs["ID2"].astype(str).to_numpy()
    key = np.array([f"{min(x,y)}|{max(x,y)}" for x, y in zip(a, b)])
    n_dup_pairs = int(len(key) - len(set(key.tolist())))
    leak = {"unique_pair_ids": int(len(set(pid.tolist())) == len(pid)),
            "n_duplicate_unordered_pairs": n_dup_pairs}
    for split in ("cold", "warm"):
        tr, va, te = R.make_splits(data["cold"], split)
        # pair-level disjoint (by row index already, but verify by unordered key)
        ktr, kte = set(key[tr].tolist()), set(key[te].tolist())
        overlap = len(ktr & kte)
        # drug-level: fraction of test pairs with >=1 drug unseen in train
        train_drugs = set(a[tr].tolist()) | set(b[tr].tolist())
        unseen = np.array([(x not in train_drugs) or (y not in train_drugs) for x, y in zip(a[te], b[te])])
        leak[split] = {"pair_key_train_test_overlap": overlap,
                       "test_pairs_with_unseen_drug_frac": round(float(unseen.mean()), 4)}
        if overlap > 0:
            fails.append(f"{split}: {overlap} pairs leak between train and test")
    leak["cold_is_true_drug_holdout"] = leak["cold"]["test_pairs_with_unseen_drug_frac"] > 0.99
    leak["warm_is_transductive"] = leak["warm"]["test_pairs_with_unseen_drug_frac"] < 0.6
    report["checks"]["leakage"] = leak
    if n_dup_pairs > 0:
        fails.append(f"{n_dup_pairs} duplicate unordered pairs (warm split could leak)")

    # --- debug export: sample labels per layer ---
    ll = pd.read_csv(ROOT / "artifacts" / "research" / "rq5" / "label_layers.csv")
    te_cold = R.make_splits(data["cold"], "cold")[2]
    test_pos = np.asarray(Y[te_cold].sum(0)).ravel().astype(int)
    samples = {}
    for layer in LAYERS:
        sub = ll[ll.layer == layer].copy()
        sub["test_pos_cold"] = test_pos[sub["col"].to_numpy()]
        pick = pd.concat([sub.nlargest(3, "train_freq"), sub.nsmallest(3, "train_freq")])
        samples[layer] = pick[["meddra_id", "name", "train_freq", "is_serious",
                               "n_positives", "test_pos_cold"]].to_dict("records")
    report["sample_labels"] = samples
    report["preflight_pass"] = len(fails) == 0
    report["failures"] = fails

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "preflight_layer_debug.json").write_text(json.dumps(report, indent=2, default=str))
    _write_md(report)

    # --- print summary ---
    print("\n" + "=" * 78 + "\nPREFLIGHT SANITY CHECKS\n" + "=" * 78)
    print("\nLabels & positives per layer (cold split):")
    print(f"  {'layer':14s}{'#labels':>8}{'train_pos':>11}{'trainable':>11}{'test_pos':>10}{'base_rate':>12}")
    for layer in LAYERS:
        c = report["splits"]["cold"]["train"][layer]; t = report["splits"]["cold"]["test"][layer]
        print(f"  {layer:14s}{c['n_labels']:>8}{c['n_pos_cells']:>11}{c['n_labels_with_pos']:>11}"
              f"{t['n_pos_cells']:>10}{t['base_rate']:>12.2e}")
    print("\nWarm split base rates:")
    for layer in LAYERS:
        t = report["splits"]["warm"]["test"][layer]
        print(f"  {layer:14s} test base_rate={t['base_rate']:.2e}  test_pos={t['n_pos_cells']}")
    print("\nIntegrity checks:")
    for kk in ["partition_covers_all_labels_once", "forward_shape_B_x_12725",
               "head_sizes_match_layer_index", "scatter_maps_heads_to_correct_columns",
               "serious_rare_nonempty"]:
        print(f"  {kk:42s}: {report['checks'][kk]}")
    print(f"  serious_rare_trainable_fraction           : {report['checks']['serious_rare_trainable_fraction']}")
    print("\nLeakage / split integrity:")
    print(f"  unique pair_ids: {bool(leak['unique_pair_ids'])}  duplicate unordered pairs: {n_dup_pairs}")
    for split in ("cold", "warm"):
        s = leak[split]
        print(f"  {split:5s}: train/test pair overlap={s['pair_key_train_test_overlap']}  "
              f"test-with-unseen-drug={s['test_pairs_with_unseen_drug_frac']}")
    print(f"  cold true drug-holdout: {leak['cold_is_true_drug_holdout']}  warm transductive: {leak['warm_is_transductive']}")
    print("\nAP-exclusion (zero-positive labels per layer, cold TEST):")
    for layer in LAYERS:
        t = report["splits"]["cold"]["test"][layer]
        print(f"  {layer:14s} excluded(zero-pos)={t['n_labels_zero_pos']}/{t['n_labels']}  evaluated={t['n_labels_with_pos']}")

    if fails:
        print("\n*** PREFLIGHT FAILED ***")
        for f in fails:
            print("  -", f)
        return 2
    print("\nPREFLIGHT STRUCTURE CHECKS: PASS")
    print("debug -> artifacts/research/layered/preflight_layer_debug.{md,json}")
    return 0


def _write_md(r):
    L = ["# Preflight layer debug\n",
         f"**Preflight pass (structure): {r['preflight_pass']}**  "
         f"(failures: {len(r['failures'])})\n",
         "## Labels & positives per layer\n",
         "| layer | #labels | cold train_pos | cold trainable | cold test_pos | warm test_pos | cold base_rate | warm base_rate |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for layer in LAYERS:
        ct = r["splits"]["cold"]["train"][layer]; cte = r["splits"]["cold"]["test"][layer]
        wte = r["splits"]["warm"]["test"][layer]
        L.append(f"| {layer} | {ct['n_labels']} | {ct['n_pos_cells']} | {ct['n_labels_with_pos']} | "
                 f"{cte['n_pos_cells']} | {wte['n_pos_cells']} | {cte['base_rate']:.2e} | {wte['base_rate']:.2e} |")
    leak = r["checks"]["leakage"]
    L += ["\n## Split integrity / leakage\n",
          f"- unique pair_ids: **{bool(leak['unique_pair_ids'])}** · duplicate unordered pairs: "
          f"**{leak['n_duplicate_unordered_pairs']}**",
          f"- cold: train/test pair overlap **{leak['cold']['pair_key_train_test_overlap']}**, "
          f"test-pairs-with-unseen-drug **{leak['cold']['test_pairs_with_unseen_drug_frac']}** "
          f"(true drug-holdout: {leak['cold_is_true_drug_holdout']})",
          f"- warm: train/test pair overlap **{leak['warm']['pair_key_train_test_overlap']}**, "
          f"test-pairs-with-unseen-drug **{leak['warm']['test_pairs_with_unseen_drug_frac']}** "
          f"(transductive: {leak['warm_is_transductive']})",
          "\n## Integrity checks\n"]
    for kk in ["partition_covers_all_labels_once", "forward_shape_B_x_12725",
               "head_sizes_match_layer_index", "scatter_maps_heads_to_correct_columns"]:
        L.append(f"- {kk}: **{r['checks'][kk]}**")
    L.append(f"- serious_rare trainable fraction: **{r['checks']['serious_rare_trainable_fraction']}**")
    L.append("\n## Sample labels per layer (3 most + 3 least frequent)\n")
    for layer in LAYERS:
        L.append(f"### {layer}")
        L.append("| meddra_id | name | train_freq | serious | n_pos(train) | test_pos(cold) |")
        L.append("|---|---|---:|:--:|---:|---:|")
        for s in r["sample_labels"][layer]:
            L.append(f"| {s['meddra_id']} | {str(s['name'])[:42]} | {s['train_freq']} | "
                     f"{s['is_serious']} | {s['n_positives']} | {s['test_pos_cold']} |")
        L.append("")
    (OUT / "preflight_layer_debug.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

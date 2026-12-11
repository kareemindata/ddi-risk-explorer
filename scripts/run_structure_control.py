"""Does the enzyme head's cold-split score mean mechanism, or only structure?

The enzyme layer scores about 0.80 on unseen drugs, and that has been read as
mechanism transferring where reported-outcome signal does not. But the enzyme
channels are QSAR-derived, so the label is itself a function of molecular
structure, and the model's input is molecular structure. The reading only holds
if a structure-derived label WITHOUT mechanism does measurably worse.

This runs that test. Everything is held fixed: the same model, the same encoder,
the same strict cold split, the same seeds, the same loss, the same evaluation.
The only thing that changes is which label the head is asked to predict.

    enzyme       the existing directional CYP target (the claim under test)
    descriptor   five physicochemical descriptors, same functional form
    fingerprint  five Morgan bits, same functional form
    hash         five channels hashed from the SMILES, same functional form

Every control is calibrated to the enzyme target's pair-level positive rate, so
base rate cannot explain a difference.

How to read the outcome:
    controls land near the enzyme   the mechanism reading does not survive; the
                                    honest claim is structure-derived versus
                                    reporting-derived
    controls land well below it     the mechanism reading survives a test that
                                    could have killed it

Usage:
  python scripts/run_structure_control.py --quick --targets enzyme,descriptor
  python scripts/run_structure_control.py --targets enzyme,descriptor,fingerprint,hash \\
         --seeds 42,123,456 --splits cold
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_enzyme_layered as REL                                      # noqa: E402
import run_layered_experiment as RLE                                  # noqa: E402
from src.ddi_risk_explorer.research.config import ResearchConfig      # noqa: E402
from src.ddi_risk_explorer.research.enzyme_layer import (             # noqa: E402
    build_enzyme_features, pair_mechanism_target)
from src.ddi_risk_explorer.research.structure_control import (        # noqa: E402
    KINDS, build_control_target)

OUT = ROOT / "artifacts" / "research" / "structure_control"
TARGETS = ("enzyme",) + KINDS


def enzyme_target(data, device):
    """The existing target, rebuilt here so every arm goes through one code path."""
    rep_map = pd.read_csv(ROOT / "artifacts/research/rq5/rq5_drug_representation_map.csv",
                          dtype={"rxnorm_id": str})
    ez = build_enzyme_features(data["id_vocab"], rep_map, device, ROOT)
    d1 = data["d1"].cpu().numpy()
    d2 = data["d2"].cpu().numpy()
    flag = pair_mechanism_target(ez["INH"], ez["SUB"], d1, d2)
    cov = dict(ez["coverage"])
    cov["control_kind"] = "enzyme"
    cov["pair_positive_rate"] = round(float(flag.mean()), 5)
    return cov, torch.tensor(flag, device=device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "layered_ddi.yaml"))
    ap.add_argument("--targets", default="enzyme,descriptor,fingerprint,hash")
    ap.add_argument("--transfer", default="none",
                    help="which arm to train; the head is trained in every arm but 'isolate'")
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--splits", default="cold")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cold-mode", default="strict", choices=["strict", "semi", "onecold"])
    ap.add_argument("--warm-mode", default="full", choices=["full", "matched"])
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    targets = [t for t in args.targets.split(",") if t in TARGETS]
    seeds = [int(s) for s in args.seeds.split(",")]
    splits = args.splits.split(",")
    if args.quick:
        seeds = seeds[:1]

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(ResearchConfig().resolve_device())
    print(f"device={device} targets={targets} seeds={seeds} splits={splits} "
          f"transfer={args.transfer} quick={args.quick}", flush=True)

    data = RLE.load_everything(device)
    layer_cols = RLE.build_layer_cols(data["band_index"], cfg["stratification"])
    bench_cols = REL.load_benchmark_cols()
    drugs = REL.load_drug_universe()
    k = cfg["training"]["topk"]
    rp = cfg["target"]["recall_at_precision"]
    d1 = data["d1"].cpu().numpy()
    d2 = data["d2"].cpu().numpy()

    # the enzyme rate every control is calibrated against
    enz_cov, enz_y = enzyme_target(data, device)
    enz_rate = float(enz_y.float().mean().item())
    print(f"[enzyme] pair positive rate {enz_rate:.4f} -> every control matches this", flush=True)

    built = {"enzyme": (enz_cov, enz_y)}
    for kind in [t for t in targets if t != "enzyme"]:
        cov, y = build_control_target(data["id_vocab"], d1, d2, kind, enz_rate, device, ROOT)
        built[kind] = (cov, y)
        print(f"[{kind:11}] density={cov['per_channel_density']:.4f} "
              f"rate={cov['pair_positive_rate']:.4f} "
              f"gap={cov['rate_gap']:.4f} drugs={cov['with_values']}", flush=True)

    row_cache: dict = {}
    for split in splits:
        for target in targets:
            cov, y = built[target]
            for seed in seeds:
                if (split, seed) not in row_cache:
                    row_cache[(split, seed)] = REL.get_rows(
                        split, seed, data, drugs, args.cold_mode, args.warm_mode)
                tr, va, te = row_cache[(split, seed)]
                tag = f"{target}_{args.transfer}_{split}_seed{seed}"
                path = OUT / f"{tag}.json"
                if args.resume and path.exists():
                    print(f"=== {tag} (resume skip) ===", flush=True)
                    continue

                base = 100 * float(y[te].float().mean())
                print(f"=== {tag} === train {len(tr):,} valid {len(va):,} test {len(te):,} "
                      f"| head test base-rate {base:.2f}%", flush=True)
                t0 = time.time()
                model, info = REL.train_one(args.transfer, layer_cols, data, y, tr, va,
                                            seed, cfg, args.quick, device)
                per_layer = REL.evaluate(model, data, y, te, layer_cols, k, rp,
                                         args.quick, device, bench_cols)
                mins = (time.time() - t0) / 60.0

                run = {"target": target, "transfer": args.transfer, "split": split,
                       "seed": seed, "quick": args.quick, "minutes": round(mins, 2),
                       "n_train": int(len(tr)), "n_valid": int(len(va)), "n_test": int(len(te)),
                       "target_coverage": cov, "info": info, "per_layer": per_layer}
                path.write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")

                h = per_layer.get("enzyme", {})
                print(f"    head  auroc={h.get('auroc', float('nan')):.4f} "
                      f"micro_ap={h.get('micro_ap', float('nan')):.4f} "
                      f"base={h.get('base_rate', float('nan')):.4f}  [{mins:.1f} min]", flush=True)
                del model

    rows = []
    for p in sorted(OUT.glob(f"*_{args.transfer}_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        h = r.get("per_layer", {}).get("enzyme", {})
        rows.append({"target": r["target"], "split": r["split"], "seed": r["seed"],
                     "auroc": h.get("auroc"), "micro_ap": h.get("micro_ap"),
                     "base_rate": h.get("base_rate"),
                     "pair_rate": r["target_coverage"].get("pair_positive_rate")})
    if rows:
        df = pd.DataFrame(rows)
        agg = (df.groupby(["target", "split"])
                 .agg(n=("seed", "count"), auroc_mean=("auroc", "mean"),
                      auroc_std=("auroc", "std"), ap_mean=("micro_ap", "mean"),
                      pair_rate=("pair_rate", "first"))
                 .reset_index().sort_values("auroc_mean", ascending=False))
        df.to_csv(OUT / "structure_control_raw.csv", index=False)
        agg.to_csv(OUT / "structure_control_agg.csv", index=False)
        print("\n" + agg.to_string(index=False))
        # Relative to the repo, not absolute: this log is committed, and an
        # absolute path would publish the layout of whichever machine ran it.
        print(f"\nwrote {(OUT / 'structure_control_agg.csv').relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

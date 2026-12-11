"""Probe the structure-derived control targets before spending a training run.

Checks three things:
  1. the enzyme target's pair-level positive rate, which the controls must match
  2. that each control builds, calibrates to that rate, and covers enough drugs
  3. how far each control's label overlaps the enzyme label, since a control that
     happens to reproduce the enzyme label is not a control at all

Writes artifacts/research/structure_control/probe.json and prints a summary.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_layered_experiment as RLE                                  # noqa: E402
from src.ddi_risk_explorer.research.enzyme_layer import (             # noqa: E402
    build_enzyme_features, pair_mechanism_target)
from src.ddi_risk_explorer.research.structure_control import (        # noqa: E402
    KINDS, build_control_target)

OUT = ROOT / "artifacts" / "research" / "structure_control"


def main() -> int:
    device = torch.device("cpu")
    print("[load] reading the RQ5 dataset ...", flush=True)
    data = RLE.load_everything(device)
    d1 = data["d1"].cpu().numpy()
    d2 = data["d2"].cpu().numpy()
    n_pairs = len(d1)
    print(f"[load] {n_pairs:,} pairs over {len(data['id_vocab']):,} drugs", flush=True)

    rep_map = pd.read_csv(ROOT / "artifacts/research/rq5/rq5_drug_representation_map.csv",
                          dtype={"rxnorm_id": str})
    ez = build_enzyme_features(data["id_vocab"], rep_map, device, ROOT)
    enz_flag = pair_mechanism_target(ez["INH"], ez["SUB"], d1, d2)
    enz_rate = float(enz_flag.mean())
    print(f"\n[enzyme] pair positive rate {enz_rate:.4f} "
          f"({int(enz_flag.sum()):,} of {n_pairs:,} pairs)")
    print(f"[enzyme] drugs with any CYP evidence: {ez['coverage']['with_any_cyp']:,}"
          f" of {ez['coverage']['n_drugs']:,}")

    report = {
        "n_pairs": int(n_pairs),
        "n_drugs": int(len(data["id_vocab"])),
        "enzyme": {
            "pair_positive_rate": round(enz_rate, 5),
            "n_positive": int(enz_flag.sum()),
            "drugs_with_evidence": int(ez["coverage"]["with_any_cyp"]),
        },
        "controls": {},
    }

    print(f"\n{'control':<14}{'density':>9}{'rate':>9}{'gap':>8}{'drugs':>8}"
          f"{'agree%':>9}{'jaccard':>9}")
    for kind in KINDS:
        cov, tgt = build_control_target(data["id_vocab"], d1, d2, kind, enz_rate, device, ROOT)
        flag = tgt.cpu().numpy()
        agree = float((flag == enz_flag).mean())
        inter = float(((flag > 0) & (enz_flag > 0)).sum())
        union = float(((flag > 0) | (enz_flag > 0)).sum())
        jac = inter / union if union else 0.0
        cov["agreement_with_enzyme"] = round(agree, 4)
        cov["jaccard_with_enzyme"] = round(jac, 4)
        report["controls"][kind] = cov
        print(f"{kind:<14}{cov['per_channel_density']:>9.4f}{cov['pair_positive_rate']:>9.4f}"
              f"{cov['rate_gap']:>8.4f}{cov['with_values']:>8}{100 * agree:>8.1f}%{jac:>9.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {(OUT / 'probe.json').relative_to(ROOT).as_posix()}")

    print("\nHow to read this:")
    print("  rate     must sit on the enzyme rate, or the comparison is not fair")
    print("  jaccard  must be LOW. A control that overlaps the enzyme label is")
    print("           measuring the enzyme label, not controlling for it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

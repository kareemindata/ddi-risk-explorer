"""Enzyme layer: a mechanism-grounded modality + target for the layered DDI model.

This is the fifth LAYER of the framework (alongside the frequency layers
common / mid / rare / serious_rare). Where those layers stratify the 12,725
TWOSIDES adverse-event labels by frequency, the ENZYME layer is grounded in the
pharmacokinetic mechanism of a drug-drug interaction: a directional CYP450
inhibitor -> substrate relationship (drug A inhibits an enzyme that drug B is
cleared by -> B's exposure rises -> interaction).

Honesty notes (kept explicit, never hidden):
  * The per-drug CYP profile is QSAR-sourced (TDC CYP inhibitor/substrate models,
    ~12k molecules) -> BROAD coverage but a WEAK (predicted) signal.
  * It is overlaid with the FDA clinical CYP table (name-joined, curated) -> a
    small GOLD subset used to validate directionality, not to inflate coverage.
  * The enzyme-layer TARGET (a pair's directional-mechanism flag) is therefore a
    mechanism-derived weak label, NOT clinical ground truth. It is only ever used
    to train/score the enzyme head; the frequency layers are still scored on the
    real TWOSIDES labels, so the transfer test (does an enzyme-grounded trunk lift
    rare / serious_rare AP?) is judged on gold labels regardless of this noise.

No drug is dropped: a drug with no enzyme evidence gets a zero profile and
has_enzyme=0 (an explicit missing-modality flag), exactly like the graph modality.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]
ROOT = Path(__file__).resolve().parents[3]


def _inchikey14(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return None
    try:
        return Chem.inchi.MolToInchiKey(m)[:14]
    except Exception:
        return None


def _load_smiles_map(root: Path) -> dict:
    """rxnorm_id -> SMILES (prefer the validated map, fall back to the raw one)."""
    out = {}
    for fn in ("drug_smiles_map_validated.csv", "drug_smiles_map.csv"):
        p = root / "data" / fn
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype={"rxnorm_id": str})
        for rid, smi in zip(df["rxnorm_id"], df["smiles"]):
            if isinstance(smi, str) and smi and rid not in out:
                out[rid] = smi
    return out


def build_enzyme_features(id_vocab: dict, rep_map: pd.DataFrame, device,
                          root: Path = ROOT) -> dict:
    """Assemble per-drug CYP inhibitor/substrate profiles in id_vocab order.

    Returns dict:
      enz_profile  : (n_drugs, 2*len(CYPS)) float tensor  [INH(5) | SUB(5)]  (modality input)
      has_enzyme   : (n_drugs, 1) float tensor            (missing-modality flag)
      INH, SUB     : (n_drugs, 5) numpy arrays             (for the pair target + validation)
      enz_dim      : int
      coverage     : dict of provenance/coverage counts
    """
    ids = list(id_vocab.keys())
    n = len(ids)
    smi = _load_smiles_map(root)
    tdc_inh = json.load(open(root / "data/external/tdc_cyp/inhib_by_ikey.json"))
    tdc_sub = json.load(open(root / "data/external/tdc_cyp/subs_by_ikey.json"))
    fda = json.load(open(root / "data/external/fda/fda_drug_enzyme.json"))
    fda_by_name = {k.strip().lower(): v for k, v in fda.items()}
    name_of = dict(zip(rep_map["rxnorm_id"].astype(str), rep_map["name"].astype(str)))

    INH = np.zeros((n, len(CYPS)), np.float32)
    SUB = np.zeros((n, len(CYPS)), np.float32)
    has = np.zeros((n, 1), np.float32)
    n_tdc, n_fda = 0, 0
    for i, rid in enumerate(ids):
        got = False
        ik = _inchikey14(smi[rid]) if rid in smi else None
        if ik is not None:
            for j, c in enumerate(CYPS):
                INH[i, j] = tdc_inh[c].get(ik, 0)
                SUB[i, j] = tdc_sub[c].get(ik, 0)
            if INH[i].any() or SUB[i].any():
                got = True; n_tdc += 1
        # FDA clinical overlay (curated) -> forces the gold CYP roles to 1
        rec = fda_by_name.get(name_of.get(rid, "").strip().lower())
        if rec:
            for c in rec.get("inhibits", []):
                if c in CYPS:
                    INH[i, CYPS.index(c)] = 1.0
            for c in rec.get("substrate_of", []):
                if c in CYPS:
                    SUB[i, CYPS.index(c)] = 1.0
            if any(c in CYPS for c in rec.get("inhibits", []) + rec.get("substrate_of", [])):
                got = True; n_fda += 1
        has[i, 0] = 1.0 if got else 0.0

    enz_profile = np.concatenate([INH, SUB], axis=1).astype(np.float32)
    return {
        "enz_profile": torch.tensor(enz_profile, device=device),
        "has_enzyme": torch.tensor(has, device=device),
        "INH": INH, "SUB": SUB, "enz_dim": enz_profile.shape[1],
        "coverage": {"n_drugs": n, "with_any_cyp": int(has.sum()),
                     "from_tdc_qsar": n_tdc, "from_fda_clinical": n_fda,
                     "cyps": CYPS},
    }


def pair_mechanism_target(INH: np.ndarray, SUB: np.ndarray,
                          d1_rows: np.ndarray, d2_rows: np.ndarray) -> np.ndarray:
    """Directional CYP mechanism flag per pair (symmetric over direction):
      1 if (A inhibits CYP-c AND B is a substrate of CYP-c) for any c, or the
      reverse (B inhibits, A substrate); else 0.
    """
    a, b = np.asarray(d1_rows), np.asarray(d2_rows)
    ab = (INH[a] * SUB[b]).sum(1)   # A inhibits an enzyme B is cleared by
    ba = (INH[b] * SUB[a]).sum(1)   # B inhibits an enzyme A is cleared by
    return ((np.maximum(ab, ba) > 0).astype(np.float32))


def pair_mechanism_target_per_cyp(INH: np.ndarray, SUB: np.ndarray,
                                  d1_rows: np.ndarray, d2_rows: np.ndarray) -> np.ndarray:
    """Per-CYP directional mechanism flags: (N_pairs, len(CYPS)). Column c is 1 if
    (A inhibits CYP-c AND B substrate CYP-c) OR the reverse; else 0. Lets each CYP
    mechanism be modelled and scored as its own enzyme layer."""
    a, b = np.asarray(d1_rows), np.asarray(d2_rows)
    ab = INH[a] * SUB[b]            # (N, 5)  A inhibits c, B substrate c
    ba = INH[b] * SUB[a]            # (N, 5)  B inhibits c, A substrate c
    return (np.maximum(ab, ba) > 0).astype(np.float32)


def _probe():
    """Coverage probe: how many RQ5 pairs are directional-mechanism positive?"""
    import sys
    sys.path.insert(0, str(ROOT))
    dev = torch.device("cpu")
    rq5 = ROOT / "artifacts" / "research" / "rq5"
    idv = pd.read_csv(rq5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str})
    id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
    rep_map = pd.read_csv(rq5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
    row_of = {rid: i for i, rid in enumerate(id_vocab)}
    ez = build_enzyme_features(id_vocab, rep_map, dev)
    print("[enzyme coverage]", json.dumps(ez["coverage"], indent=2))
    pairs = pd.read_csv(rq5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
    d1 = pairs["ID1"].map(row_of).to_numpy()
    d2 = pairs["ID2"].map(row_of).to_numpy()
    ok = ~(pd.isna(d1) | pd.isna(d2))
    d1, d2 = d1[ok].astype(int), d2[ok].astype(int)
    tgt = pair_mechanism_target(ez["INH"], ez["SUB"], d1, d2)
    print(f"[enzyme target] RQ5 pairs={len(tgt):,}  mechanism-positive={int(tgt.sum()):,} "
          f"({100 * tgt.mean():.3f}%)")
    # split-wise if a split column exists
    if "split" in pairs.columns:
        sp = pairs["split"].to_numpy()[ok]
        for s in ["train", "valid", "test"]:
            m = sp == s
            if m.any():
                print(f"    {s:6s}: pairs={int(m.sum()):,} positive={int(tgt[m].sum()):,} "
                      f"({100 * tgt[m].mean():.3f}%)")


if __name__ == "__main__":
    _probe()

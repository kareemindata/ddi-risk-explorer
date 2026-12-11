"""Structure-derived control targets for the mechanism-transfer claim.

Why this exists
---------------
The enzyme layer reports a cold-split AUROC around 0.80 and that has been read
as evidence that *mechanism* transfers to unseen drugs where reported-outcome
signal does not. The reading is open to a flat objection:

    The per-drug CYP channels come from QSAR models, so they are themselves a
    function of molecular structure. The model's input is molecular structure.
    Predicting one from the other is close to circular, and any label computable
    from structure would behave the same way. The result would then say nothing
    about mechanism at all.

The objection is testable. Build targets with the SAME functional form as the
enzyme target and no pharmacological content, hold everything else fixed, and
see whether they transfer just as well:

    enzyme   1 if (A inhibits CYP-c AND B is a substrate of CYP-c) for some c,
               or the reverse
    control  1 if (A is high on channel-c AND B is low on channel-c) for some c,
               or the reverse

If the controls reach the enzyme's score, "mechanism transfers" collapses to
"structure-derived labels are predictable from structure", and the honest claim
is the narrower one: structure-derived targets transfer, reporting-derived ones
do not. If the controls fall well short, the mechanism reading survives a test
that could have killed it.

The three controls
------------------
descriptor   Five ordinary physicochemical descriptors: molecular weight, logP,
             topological polar surface area, rotatable bonds, ring count.
             Structure-derived, smooth, and meaningless as an interaction
             mechanism. This is the fair control.
fingerprint  Five Morgan fingerprint bits chosen for having a usable prevalence.
             Structure-derived and arbitrary, with none of the smoothness a
             descriptor has.
hash         Five channels drawn from a hash of the canonical SMILES. Fully
             determined by structure and carrying no chemistry whatsoever. This
             is the adversarial floor: a model can only fit it by memorising,
             so it says what the architecture does with a structure-determined
             label that holds no learnable regularity.

Each control is calibrated so its pair-level positive rate matches the enzyme
target's, because a target that fires far more or far less often is not
comparable and base rate alone could explain any gap.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[3]

KINDS = ("descriptor", "fingerprint", "hash")

DESCRIPTORS = ("MolWt", "MolLogP", "TPSA", "NumRotatableBonds", "RingCount")
N_CHANNELS = 5


def _load_smiles_map(root: Path = ROOT) -> dict:
    """rxnorm_id -> SMILES, preferring the validated map. Mirrors enzyme_layer."""
    out: dict[str, str] = {}
    for fn in ("drug_smiles_map_validated.csv", "drug_smiles_map.csv"):
        p = root / "data" / fn
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype={"rxnorm_id": str})
        col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles"
        for rid, smi in zip(df["rxnorm_id"], df[col].fillna(df["smiles"])):
            if isinstance(smi, str) and smi and rid not in out:
                out[rid] = smi
    return out


def _descriptor_values(mol) -> list[float]:
    return [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        float(rdMolDescriptors.CalcNumRings(mol)),
    ]


def _hash_values(smiles: str) -> list[float]:
    """Five deterministic pseudo-random numbers in [0, 1) from the SMILES.

    Same molecule always gives the same numbers, different molecules give
    unrelated ones. Structure determines the label completely, and nothing about
    chemistry is recoverable from it.
    """
    out = []
    for c in range(N_CHANNELS):
        h = hashlib.sha256(f"{c}|{smiles}".encode("utf-8")).digest()
        out.append(int.from_bytes(h[:8], "big") / float(1 << 64))
    return out


def _fingerprint_values(mol, bits: tuple[int, ...]) -> list[float]:
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    return [float(fp.GetBit(b)) for b in bits]


def build_channel_matrix(id_vocab: dict, kind: str, root: Path = ROOT,
                         fp_bits: tuple[int, ...] = (33, 314, 807, 1057, 1750)):
    """Raw per-drug channel values in id_vocab order.

    Returns (values, present) where values is (n_drugs, 5) float and present is
    (n_drugs,) bool marking the drugs a value could be computed for. A drug with
    no usable SMILES is left out of every channel, exactly as a drug with no CYP
    evidence is left out of the enzyme profile.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown control kind {kind!r}; expected one of {KINDS}")

    ids = list(id_vocab.keys())
    smi_map = _load_smiles_map(root)
    values = np.zeros((len(ids), N_CHANNELS), dtype=np.float64)
    present = np.zeros(len(ids), dtype=bool)

    for i, rid in enumerate(ids):
        smi = smi_map.get(rid)
        if not smi:
            continue
        if kind == "hash":
            values[i] = _hash_values(smi)
            present[i] = True
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            values[i] = (_descriptor_values(mol) if kind == "descriptor"
                         else _fingerprint_values(mol, fp_bits))
        except Exception:
            continue
        present[i] = True

    return values, present


def binarize(values: np.ndarray, present: np.ndarray, density: float):
    """Split each channel into a HIGH and a LOW set at the given density.

    density is the fraction of covered drugs placed in each set, so the two sets
    are disjoint whenever density <= 0.5. For the fingerprint kind a channel is
    already binary, so HIGH is the bit set and LOW is the bit clear, thinned to
    the requested density by the deterministic order of the drugs.
    """
    n, c = values.shape
    HI = np.zeros((n, c), dtype=np.float32)
    LO = np.zeros((n, c), dtype=np.float32)
    idx = np.flatnonzero(present)
    if idx.size == 0:
        return HI, LO

    k = max(1, int(round(density * idx.size)))
    for j in range(c):
        col = values[idx, j]
        order = np.argsort(col, kind="stable")
        HI[idx[order[-k:]], j] = 1.0
        LO[idx[order[:k]], j] = 1.0
    return HI, LO


def pair_control_target(HI: np.ndarray, LO: np.ndarray,
                        d1_rows: np.ndarray, d2_rows: np.ndarray) -> np.ndarray:
    """Directional channel flag per pair, the same form as the enzyme target.

    1 if (A is HIGH on channel c AND B is LOW on channel c) for some c, or the
    reverse; else 0.
    """
    a, b = np.asarray(d1_rows), np.asarray(d2_rows)
    ab = (HI[a] * LO[b]).sum(1)
    ba = (HI[b] * LO[a]).sum(1)
    return (np.maximum(ab, ba) > 0).astype(np.float32)


def calibrate_density(values: np.ndarray, present: np.ndarray,
                      d1_rows: np.ndarray, d2_rows: np.ndarray,
                      target_rate: float, tol: float = 0.002,
                      lo: float = 0.001, hi: float = 0.5, iters: int = 40):
    """Find the per-channel density whose pair-level positive rate matches the
    enzyme target's, by bisection. Returns (density, achieved_rate).

    Matching the base rate is what makes the comparison fair: a control that
    fires on 2% of pairs against an enzyme target that fires on 30% would differ
    in score for a reason that has nothing to do with what either label means.
    """
    def rate_at(d: float) -> float:
        HI, LO = binarize(values, present, d)
        return float(pair_control_target(HI, LO, d1_rows, d2_rows).mean())

    best = (hi, rate_at(hi))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = rate_at(mid)
        if abs(r - target_rate) < abs(best[1] - target_rate):
            best = (mid, r)
        if abs(r - target_rate) <= tol:
            return mid, r
        if r < target_rate:
            lo = mid
        else:
            hi = mid
    return best


def build_control_target(id_vocab: dict, d1_rows: np.ndarray, d2_rows: np.ndarray,
                         kind: str, target_rate: float, device,
                         root: Path = ROOT):
    """Drop-in replacement for build_enzyme_target: returns (coverage, target).

    The signature matches the enzyme builder so the training and evaluation path
    is byte-for-byte the same and only the label changes.
    """
    values, present = build_channel_matrix(id_vocab, kind, root)
    density, achieved = calibrate_density(values, present, d1_rows, d2_rows, target_rate)
    HI, LO = binarize(values, present, density)
    flag = pair_control_target(HI, LO, d1_rows, d2_rows)

    coverage = {
        "control_kind": kind,
        "channels": list(DESCRIPTORS) if kind == "descriptor" else f"{kind} x{N_CHANNELS}",
        "n_drugs": int(len(id_vocab)),
        "with_values": int(present.sum()),
        "per_channel_density": round(float(density), 5),
        "pair_positive_rate": round(float(flag.mean()), 5),
        "enzyme_pair_positive_rate": round(float(target_rate), 5),
        "rate_gap": round(float(abs(flag.mean() - target_rate)), 5),
    }
    return coverage, torch.tensor(flag, device=device)

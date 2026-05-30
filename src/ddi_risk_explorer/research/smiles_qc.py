"""SMILES quality-control gate (RQ5 precondition, AFTER the mapping gate).

A name->SMILES mapping can resolve a name to a string that is invalid, a salt,
a fixed-dose combination, or a biologic too large to encode as a small-molecule
graph. Training on those silently corrupts the model. This gate validates every
resolved SMILES with RDKit and produces a *validated* mapping plus an audit
trail — nothing is dropped without a reason and a count.

Pipeline (per resolved drug):
  1. RDKit parse  -> invalid SMILES are recorded + excluded
  2. fragment analysis:
       - single fragment            -> keep, canonicalize
       - salt (1 big organic + small counter-ions) -> keep PARENT fragment
       - fixed-dose combination (>=2 comparable organic fragments) -> EXCLUDE
  3. MW check -> biologics / macromolecules above a cutoff -> EXCLUDE
  4. canonicalize the kept structure (parent)
  5. duplicate detection: different RxNorm ids -> same canonical SMILES
  6. coverage recomputation happens in the driver (drug / usage-weighted / pair)

Every exclusion lands in invalid_smiles.csv or ambiguous_mappings.csv with a
category, so the validated coverage is fully auditable against the raw coverage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

log = logging.getLogger("research.smiles_qc")

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    _RDKIT = True
except ImportError:  # pragma: no cover
    _RDKIT = False


@dataclass
class QCConfig:
    # 1500 Da, not 1200: large-but-graph-encodable small molecules (Vancomycin
    # ~1449, Vitamin B12 ~1355, Cyclosporine ~1202, micafungin ~1270) are real
    # GNN-encodable structures, NOT proteins. The cutoff separates "small
    # molecule a GINE encoder can represent" from "macromolecule/peptide it
    # cannot" on pharmacological grounds, independent of any coverage target.
    biologic_mw_cutoff: float = 1500.0
    min_combo_heavy_atoms: int = 7         # 2nd-largest frag >= this -> combination, not salt
    min_heavy_atoms: int = 3               # parent must have >= this (drop inorganic ions)


@dataclass
class QCResult:
    validated: pd.DataFrame                # rxnorm_id,name,n_pair_rows,smiles,canonical_smiles,source,flags
    invalid: pd.DataFrame                  # rxnorm_id,name,smiles,reason
    ambiguous: pd.DataFrame                # canonical_smiles,rxnorm_ids,names (duplicate structures)
    stats: dict = field(default_factory=dict)


def _fragments_by_size(mol):
    """Return mol fragments sorted by heavy-atom count desc."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    return sorted(frags, key=lambda m: m.GetNumHeavyAtoms(), reverse=True)


def classify_and_canonicalize(smiles: str, cfg: QCConfig):
    """Return (canonical_smiles | None, reason, flags).

    reason is None on success; otherwise one of: invalid_smiles, combination,
    biologic_macromolecule, trivial_fragment. flags is a list of advisory tags
    (e.g. 'salt_stripped', 'mixture').
    """
    flags: list[str] = []
    if not isinstance(smiles, str) or not smiles.strip():
        return None, "invalid_smiles", flags
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "invalid_smiles", flags

    frags = _fragments_by_size(mol)
    if len(frags) > 1:
        flags.append("mixture")
        big = frags[0]
        second = frags[1]
        if second.GetNumHeavyAtoms() >= cfg.min_combo_heavy_atoms:
            return None, "combination", flags          # fixed-dose combo -> exclude
        flags.append("salt_stripped")
        parent = big                                   # salt: keep the organic parent
    else:
        parent = frags[0]

    if parent.GetNumHeavyAtoms() < cfg.min_heavy_atoms:
        return None, "trivial_fragment", flags

    mw = Descriptors.MolWt(parent)
    if mw > cfg.biologic_mw_cutoff:
        flags.append(f"mw={mw:.0f}")
        return None, "biologic_macromolecule", flags

    try:
        canonical = Chem.MolToSmiles(parent)
    except Exception:  # noqa: BLE001
        return None, "invalid_smiles", flags
    return canonical, None, flags


def run_qc(mapped: pd.DataFrame, cfg: Optional[QCConfig] = None) -> QCResult:
    """Validate a raw drug->SMILES mapping. `mapped` must have columns
    rxnorm_id, name, n_pair_rows, smiles, source."""
    if not _RDKIT:
        raise RuntimeError("RDKit is required for the SMILES QC gate.")
    cfg = cfg or QCConfig()

    valid_rows, invalid_rows = [], []
    for _, r in mapped.iterrows():
        canon, reason, flags = classify_and_canonicalize(r["smiles"], cfg)
        if canon is None:
            invalid_rows.append({
                "rxnorm_id": r["rxnorm_id"], "name": r["name"],
                "smiles": r["smiles"], "reason": reason,
                "n_pair_rows": r.get("n_pair_rows", 0),
            })
        else:
            valid_rows.append({
                "rxnorm_id": r["rxnorm_id"], "name": r["name"],
                "n_pair_rows": r.get("n_pair_rows", 0),
                "smiles": r["smiles"], "canonical_smiles": canon,
                "source": r.get("source"), "flags": "|".join(flags),
            })

    validated = pd.DataFrame(valid_rows)
    invalid = pd.DataFrame(invalid_rows)

    # duplicate structures: same canonical SMILES from >1 distinct RxNorm id
    ambiguous_rows = []
    if len(validated):
        for canon, grp in validated.groupby("canonical_smiles"):
            ids = grp["rxnorm_id"].astype(str).unique().tolist()
            if len(ids) > 1:
                ambiguous_rows.append({
                    "canonical_smiles": canon,
                    "n_rxnorm_ids": len(ids),
                    "rxnorm_ids": ";".join(ids),
                    "names": ";".join(grp["name"].astype(str).unique().tolist()),
                    "total_pair_rows": int(grp["n_pair_rows"].sum()),
                })
    ambiguous = pd.DataFrame(ambiguous_rows)

    stats = {
        "n_input": int(len(mapped)),
        "n_valid": int(len(validated)),
        "n_invalid": int(len(invalid)),
        "invalid_by_reason": (invalid["reason"].value_counts().to_dict()
                              if len(invalid) else {}),
        "n_duplicate_structures": int(len(ambiguous)),
        "n_mixtures_kept_as_salt": int(
            validated["flags"].str.contains("salt_stripped").sum()
        ) if len(validated) else 0,
    }
    return QCResult(validated=validated, invalid=invalid,
                    ambiguous=ambiguous, stats=stats)


@dataclass
class ValidatedGateConfig:
    # Pair coverage is measured against the GRAPH-ENCODABLE pair universe, not
    # all pairs: a structure-based GNN cannot represent inorganic electrolytes,
    # biologics, vaccines, or fixed-dose combinations (they have no molecular
    # graph). Those drugs are an explicit, documented scope boundary (counted in
    # drug_encodability.csv), so penalizing coverage for them would be measuring
    # the wrong population. (Operator decision: encodable denominator.)
    min_validated_drug_coverage: float = 0.65
    min_validated_pairweighted_coverage: float = 0.80
    min_validated_pair_coverage: float = 0.75   # vs encodable pairs


class SmilesQCGateError(RuntimeError):
    """Raised when validated structure coverage is insufficient for modeling."""

#!/usr/bin/env python
"""Phase 5.5M-C/D — molecular feature matrix for graph-valid small molecules.

Computes (from canonical SMILES, RDKit): Morgan/ECFP4 + MACCS fingerprints, physic-
ochemical descriptors, bond-type counts, and SMARTS functional-group flags. NON-graph
products (biologics/vaccines/electrolytes/unresolved) get NO molecular features (no fake
graphs). Scope is explicitly recorded per drug.

Out -> artifacts/research/phase5_5m/molecular_features/ and molecular_knowledge/
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
PU = ROOT / "artifacts" / "research" / "product_universe"
OUT = ROOT / "artifacts" / "research" / "phase5_5m" / "molecular_features"
MK = ROOT / "artifacts" / "research" / "phase5_5m" / "molecular_knowledge"

FG = {  # SMARTS functional-group / reactive-moiety flags (metabolic/reactive relevance)
    "carboxylic_acid": "[CX3](=O)[OX2H1]", "ester": "[CX3](=O)[OX2H0][#6]",
    "amide": "[NX3][CX3](=[OX1])", "amine": "[NX3;!$(NC=O);!$(N=O)]",
    "hydroxyl": "[OX2H]", "phenol": "[OX2H][cX3]", "ketone": "[#6][CX3](=O)[#6]",
    "ether": "[OD2]([#6])[#6]", "halogen": "[F,Cl,Br,I]", "nitro": "[$([NX3](=O)=O)]",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]", "sulfonyl": "[SX4](=[OX1])(=[OX1])",
    "nitrile": "[NX1]#[CX2]", "guanidine": "[NX3][CX3](=[NX2])[NX3]",
    "phosphate": "[PX4](=O)([OX2])[OX2]", "imidazole": "c1cnc[nH]1",
    "aromatic_N_heterocycle": "[nX2,nX3]", "thiophene": "c1ccsc1",
    "michael_acceptor": "[CX3]=[CX3][CX3]=[OX1]", "epoxide": "[OX2r3]",
}
FG_C = {k: Chem.MolFromSmarts(v) for k, v in FG.items()}


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def featurize(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    bonds = m.GetBonds()
    bt = [b.GetBondType() for b in bonds]
    d = {
        "mol_wt": Descriptors.MolWt(m), "tpsa": Descriptors.TPSA(m), "logp": Descriptors.MolLogP(m),
        "h_donors": Descriptors.NumHDonors(m), "h_acceptors": Descriptors.NumHAcceptors(m),
        "rotatable_bonds": Descriptors.NumRotatableBonds(m), "ring_count": rdMolDescriptors.CalcNumRings(m),
        "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(m),
        "heteroatoms": rdMolDescriptors.CalcNumHeteroatoms(m), "fraction_csp3": Descriptors.FractionCSP3(m),
        "formal_charge": Chem.GetFormalCharge(m), "n_atoms": m.GetNumAtoms(),
        "n_bonds": m.GetNumBonds(),
        "single_bonds": sum(t == Chem.BondType.SINGLE for t in bt),
        "double_bonds": sum(t == Chem.BondType.DOUBLE for t in bt),
        "triple_bonds": sum(t == Chem.BondType.TRIPLE for t in bt),
        "aromatic_bonds": sum(t == Chem.BondType.AROMATIC for t in bt),
    }
    for k, patt in FG_C.items():
        d[f"fg_{k}"] = int(m.HasSubstructMatch(patt)) if patt is not None else 0
    morgan = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
    maccs = MACCSkeys.GenMACCSKeys(m)
    return d, np.array(morgan, dtype=np.uint8), np.array(maccs, dtype=np.uint8)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True); MK.mkdir(parents=True, exist_ok=True)
    drugs = pd.read_csv(PU / "product_universe_table.csv", dtype={"rxnorm_id": str})
    smi = pd.read_csv(ROOT / "data" / "drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
    smap = dict(zip(smi.rxnorm_id, smi.canonical_smiles.fillna(smi.smiles)))

    rows, morgan, maccs, ids = [], [], [], []
    n_fail = 0
    for r in drugs.itertuples():
        s = smap.get(r.rxnorm_id)
        if not r.has_valid_graph or not isinstance(s, str) or not s:
            continue                                   # non-graph product: NO molecular features (no fake)
        out = featurize(s)
        if out is None:
            n_fail += 1; continue
        d, mo, ma = out
        d["drug_id"] = r.rxnorm_id; d["name"] = r.name; d["product_type"] = r.product_type
        rows.append(d); morgan.append(mo); maccs.append(ma); ids.append(r.rxnorm_id)

    desc = pd.DataFrame(rows)
    cols = ["drug_id", "name", "product_type"] + [c for c in desc.columns
                                                  if c not in ("drug_id", "name", "product_type")]
    desc[cols].to_csv(MK / "drug_molecular_descriptors.csv", index=False)
    np.savez_compressed(OUT / "molecular_fingerprints.npz",
                        ids=np.array(ids), morgan=np.vstack(morgan), maccs=np.vstack(maccs))

    # coverage by product type
    cov = drugs.groupby("product_type").agg(
        n_drugs=("rxnorm_id", "count"), has_graph=("has_valid_graph", "sum")).reset_index()
    cov["molecular_features_computed"] = cov.product_type.map(
        desc.product_type.value_counts()).fillna(0).astype(int)
    cov["scope"] = cov.product_type.map(lambda t: "graph_valid_small_molecule" if t == "small_molecule_graph_valid"
                                        else "non_graph_no_molecular_features")
    cov.to_csv(OUT / "molecular_coverage_report.csv", index=False)

    manifest = {"_provenance": {"date": "2026-06-28", "commit": commit(),
                                "script": "scripts/phase5_5m_molecular_features.py"},
                "source": "data/drug_smiles_map_validated.csv (canonical SMILES) + RDKit",
                "n_drugs_total": len(drugs), "n_molecular": len(desc), "n_smiles_parse_fail": n_fail,
                "n_descriptors": len([c for c in desc.columns if c not in ("drug_id", "name", "product_type")]),
                "fingerprints": {"morgan_ecfp4_bits": 1024, "maccs_bits": 167},
                "functional_groups": list(FG),
                "scope": "molecular features ONLY for graph-valid small molecules; non-graph products "
                         "(biologics/vaccines/electrolytes/unresolved) have NONE (no fake graphs)",
                "outputs": ["molecular_knowledge/drug_molecular_descriptors.csv",
                            "molecular_features/molecular_fingerprints.npz",
                            "molecular_features/molecular_coverage_report.csv"]}
    (OUT / "molecular_feature_matrix_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"molecular features: {len(desc)} drugs (of {len(drugs)}); parse-fail {n_fail}; "
          f"{manifest['n_descriptors']} descriptors + 1024 Morgan + 167 MACCS")
    print(cov.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

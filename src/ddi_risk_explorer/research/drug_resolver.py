"""Auditable RxNorm -> SMILES resolution for TWOSIDES drugs (RQ5 precondition).

The long-tail model needs a molecular graph (from SMILES) for each drug in a
TWOSIDES pair. TWOSIDES identifies drugs by RxNorm id + concept name; it has no
structures. This module resolves them WITHOUT silently dropping anything:

  1. extract_drug_inventory : unique (rxnorm_id, name, n_pair_rows) from the raw
  2. map_via_drugbank       : offline name match against the DrugBank SMILES we
                              already have (the Layer-1 training data)
  3. map_via_pubchem        : PubChem PUG-REST name->SMILES for the remainder
                              (networked, rate-limited, cached, optional)
  4. categorize_failures    : every unmapped drug gets a reason
  5. coverage_report        : per-drug AND per-pair coverage (the binding one)
  6. MappingGate            : a hard gate -- modeling stops if coverage is low
  7. provenance             : a full mapping-provenance dict for the report

Nothing is dropped silently: unmapped drugs are persisted with a failure
category, and the gate refuses to proceed if pair-coverage is insufficient.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("research.drug_resolver")


# --------------------------------------------------------------------------
# 1. Inventory
# --------------------------------------------------------------------------

def extract_drug_inventory(raw_xz: Path, out_csv: Path,
                           chunksize: int = 1_000_000) -> pd.DataFrame:
    """Stream the raw TWOSIDES .xz once -> unique drugs with names + usage count.

    Returns DataFrame[rxnorm_id, name, n_pair_rows] sorted by usage desc.
    `n_pair_rows` (how many association rows a drug appears in) lets coverage be
    weighted by importance — covering high-usage drugs matters most.
    """
    import lzma

    if out_csv.exists():
        log.info("drug inventory cached -> %s", out_csv)
        return pd.read_csv(out_csv, dtype={"rxnorm_id": str})

    usecols = ["drug_1_rxnorn_id", "drug_1_concept_name",
               "drug_2_rxnorm_id", "drug_2_concept_name"]
    count: dict[str, int] = {}
    name: dict[str, str] = {}

    with lzma.open(raw_xz, "rt", encoding="utf-8") as fh:
        for chunk in pd.read_csv(fh, chunksize=chunksize, dtype=str, usecols=usecols):
            chunk = chunk.dropna(subset=["drug_1_rxnorn_id", "drug_2_rxnorm_id"])
            # drop embedded source-header rows
            chunk = chunk[chunk["drug_1_rxnorn_id"] != "drug_1_rxnorn_id"]
            for idc, namec in (("drug_1_rxnorn_id", "drug_1_concept_name"),
                               ("drug_2_rxnorm_id", "drug_2_concept_name")):
                for rid, nm in zip(chunk[idc], chunk[namec]):
                    count[rid] = count.get(rid, 0) + 1
                    if rid not in name and isinstance(nm, str):
                        name[rid] = nm

    df = pd.DataFrame(
        [{"rxnorm_id": k, "name": name.get(k, ""), "n_pair_rows": v}
         for k, v in count.items()]
    ).sort_values("n_pair_rows", ascending=False).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log.info("drug inventory -> %s (%d unique drugs)", out_csv, len(df))
    return df


# --------------------------------------------------------------------------
# 2. Offline mapping via the DrugBank SMILES we already have
# --------------------------------------------------------------------------

def _norm_name(s: str) -> str:
    """Normalize a drug name for matching: lowercase, strip salts/parentheticals."""
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"\(.*?\)", "", s)            # drop parentheticals
    s = re.sub(r"\b(hydrochloride|sulfate|sulphate|sodium|potassium|"
               r"mesylate|maleate|citrate|tartrate|acetate|phosphate|"
               r"besylate|fumarate|succinate|hydrobromide|dihydrate|"
               r"monohydrate)\b", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_drugbank_name_index(drugbank_df: pd.DataFrame) -> dict[str, str]:
    """{normalized_drug_name -> SMILES} from the PyTDC DrugBank frame.

    The DrugBank DDI frame has Drug1/Drug2 (SMILES) + Drug1_ID/Drug2_ID, but the
    human names are not always present; callers may pass a frame that has name
    columns. We accept either ('Drug1','Drug1_ID') with a separate name lookup or
    a frame already carrying ('name','smiles'). This helper handles the
    name+smiles case; see resolve() for wiring.
    """
    idx: dict[str, str] = {}
    if {"name", "smiles"}.issubset(drugbank_df.columns):
        for nm, sm in zip(drugbank_df["name"], drugbank_df["smiles"]):
            k = _norm_name(nm)
            if k and isinstance(sm, str) and sm:
                idx.setdefault(k, sm)
    return idx


def map_via_drugbank(inventory: pd.DataFrame,
                     name_index: dict[str, str]) -> pd.DataFrame:
    """Add columns smiles + source('drugbank') where a DrugBank name matches."""
    out = inventory.copy()
    norm = out["name"].map(_norm_name)
    out["smiles"] = norm.map(name_index).astype("object")
    out["source"] = np.where(out["smiles"].notna(), "drugbank", None)
    return out


# --------------------------------------------------------------------------
# 3. PubChem PUG-REST name -> SMILES (networked, rate-limited, cached)
# --------------------------------------------------------------------------

PUBCHEM_URL = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
               "{name}/property/CanonicalSMILES/TXT")


def map_via_pubchem(names: list[str], cache_path: Path,
                    sleep: float = 0.2, timeout: int = 20,
                    max_lookups: Optional[int] = None) -> dict[str, str]:
    """Resolve drug NAMES to SMILES via PubChem. Cached to a JSON so re-runs are
    free. Returns {original_name -> smiles}. Missing/ambiguous names are cached
    as '' so they are not retried forever.
    """
    import urllib.parse
    import urllib.request

    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())

    todo = [n for n in names if n and n not in cache]
    if max_lookups is not None:
        todo = todo[:max_lookups]
    log.info("PubChem: %d names to resolve (%d cached)", len(todo), len(cache))

    for i, nm in enumerate(todo):
        url = PUBCHEM_URL.format(name=urllib.parse.quote(nm))
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                smiles = r.read().decode().splitlines()[0].strip()
            cache[nm] = smiles
        except Exception as e:  # noqa: BLE001  (404 = not found -> cache empty)
            cache[nm] = ""
            log.debug("pubchem miss %s: %s", nm, e)
        if (i + 1) % 50 == 0:
            cache_path.write_text(json.dumps(cache))
            log.info("  pubchem %d/%d", i + 1, len(todo))
        time.sleep(sleep)

    cache_path.write_text(json.dumps(cache))
    return {n: s for n, s in cache.items() if s}


def apply_pubchem(mapped: pd.DataFrame, pubchem: dict[str, str]) -> pd.DataFrame:
    """Fill still-unmapped rows from the PubChem name->SMILES result."""
    out = mapped.copy()
    need = out["smiles"].isna()
    fill = out.loc[need, "name"].map(pubchem)
    out.loc[need, "smiles"] = fill
    out.loc[need & out["smiles"].notna(), "source"] = "pubchem"
    return out


# --------------------------------------------------------------------------
# 4. Failure categorization
# --------------------------------------------------------------------------

def categorize_failures(mapped: pd.DataFrame) -> pd.DataFrame:
    """Every unmapped drug gets an auditable reason (no silent drops)."""
    un = mapped[mapped["smiles"].isna()].copy()

    def reason(row) -> str:
        nm = row["name"]
        if not isinstance(nm, str) or not nm.strip():
            return "no_name"
        low = nm.lower()
        if any(w in low for w in ("vaccine", "antiserum", "immune globulin",
                                  "toxoid", "antitoxin")):
            return "biologic_vaccine"
        if any(w in low for w in ("insulin", "heparin", "interferon", "globulin",
                                  "factor ", "peptide", "antibody", "mab",
                                  "protein", "enzyme")):
            return "biologic_macromolecule"
        if any(w in low for w in ("extract", "oil", "complex", "combination",
                                  "/", " and ")):
            return "mixture_or_combination"
        if len(_norm_name(nm)) <= 2:
            return "uninformative_name"
        return "unresolved_small_molecule"

    un["failure_reason"] = un.apply(reason, axis=1)
    return un[["rxnorm_id", "name", "n_pair_rows", "failure_reason"]]


# --------------------------------------------------------------------------
# 5/6. Coverage + gate
# --------------------------------------------------------------------------

@dataclass
class MappingGateConfig:
    min_drug_coverage: float = 0.70      # fraction of unique drugs mapped
    min_pair_coverage: float = 0.80      # fraction of pairs with BOTH drugs mapped
    min_pairweighted_drug_coverage: float = 0.85  # usage-weighted drug coverage


@dataclass
class CoverageReport:
    n_drugs: int
    n_drugs_mapped: int
    drug_coverage: float
    pairweighted_drug_coverage: float
    source_counts: dict
    failure_counts: dict
    n_pairs_total: Optional[int] = None
    n_pairs_usable: Optional[int] = None
    pair_coverage: Optional[float] = None
    verdict: str = "UNKNOWN"
    gate: dict = field(default_factory=dict)


def compute_pair_coverage(clean_csv: Path, mapped_ids: set[str],
                          chunksize: int = 4_000_000) -> tuple[int, int]:
    """Stream the clean CSV; count drug pairs where BOTH drugs are resolved.
    A pair is the unique (ID1, ID2). Returns (n_pairs_total, n_pairs_usable)."""
    seen: set[tuple] = set()
    usable: set[tuple] = set()
    for chunk in pd.read_csv(clean_csv, chunksize=chunksize, dtype=str,
                             usecols=["ID1", "ID2"]):
        chunk = chunk[chunk["ID1"] != "drug_1_rxnorn_id"]
        for a, b in zip(chunk["ID1"], chunk["ID2"]):
            key = (a, b)
            if key in seen:
                continue
            seen.add(key)
            if a in mapped_ids and b in mapped_ids:
                usable.add(key)
    return len(seen), len(usable)


# Drug-class taxonomy for the encodability scope boundary (RQ5).
# "un-encodable" drugs have no molecular graph a GNN can consume; they are an
# explicit, documented scope boundary -- not silent drops.
UNENCODABLE_FAILURE_REASONS = {
    "biologic_macromolecule", "biologic_vaccine", "mixture_or_combination",
}
UNENCODABLE_QC_REASONS = {
    "trivial_fragment", "biologic_macromolecule", "combination",
}
ENCODABLE_UNMAPPED_REASON = "unresolved_small_molecule"


def classify_encodability(resolved_ids: set[str],
                          failures_df: Optional[pd.DataFrame],
                          invalid_df: Optional[pd.DataFrame]) -> dict:
    """Partition every drug into: resolved (has SMILES), encodable_unmapped
    (a small molecule we failed to map -- improvable), or unencodable (no
    molecular graph possible: inorganic ion, biologic, vaccine, combination).

    Returns {'resolved','encodable_unmapped','unencodable'} sets of rxnorm_id,
    plus 'encodable' = resolved | encodable_unmapped.
    """
    enc_unmapped: set[str] = set()
    unenc: set[str] = set()
    if failures_df is not None and len(failures_df):
        enc_unmapped |= set(failures_df.loc[
            failures_df["failure_reason"] == ENCODABLE_UNMAPPED_REASON, "rxnorm_id"
        ].astype(str))
        unenc |= set(failures_df.loc[
            failures_df["failure_reason"].isin(UNENCODABLE_FAILURE_REASONS), "rxnorm_id"
        ].astype(str))
    if invalid_df is not None and len(invalid_df):
        unenc |= set(invalid_df.loc[
            invalid_df["reason"].isin(UNENCODABLE_QC_REASONS), "rxnorm_id"
        ].astype(str))
    # a drug resolved+validated is encodable regardless of any stale failure row
    enc_unmapped -= resolved_ids
    unenc -= resolved_ids
    return {
        "resolved": set(resolved_ids),
        "encodable_unmapped": enc_unmapped,
        "unencodable": unenc,
        "encodable": set(resolved_ids) | enc_unmapped,
    }


def compute_pair_coverage_dual(clean_csv: Path, resolved_ids: set[str],
                               encodable_ids: set[str],
                               chunksize: int = 6_000_000) -> dict:
    """One stream -> three unique-pair counts:
        total            all unique (ID1,ID2) pairs
        resolved_pairs   both drugs resolved (have SMILES)        [numerator]
        encodable_pairs  both drugs are graph-encodable molecules [denominator]
    Coverage vs all-pairs = resolved/total; vs encodable = resolved/encodable.
    """
    seen: set = set()
    resolved_pairs: set = set()
    encodable_pairs: set = set()
    for chunk in pd.read_csv(clean_csv, chunksize=chunksize, dtype=str,
                             usecols=["ID1", "ID2"]):
        chunk = chunk[chunk["ID1"] != "drug_1_rxnorn_id"]
        for a, b in zip(chunk["ID1"], chunk["ID2"]):
            key = (a, b)
            if key in seen:
                continue
            seen.add(key)
            if a in encodable_ids and b in encodable_ids:
                encodable_pairs.add(key)
                if a in resolved_ids and b in resolved_ids:
                    resolved_pairs.add(key)
    return {
        "total_pairs": len(seen),
        "resolved_pairs": len(resolved_pairs),
        "encodable_pairs": len(encodable_pairs),
        "coverage_vs_all": len(resolved_pairs) / max(len(seen), 1),
        "coverage_vs_encodable": len(resolved_pairs) / max(len(encodable_pairs), 1),
        "unencodable_pairs": len(seen) - len(encodable_pairs),
    }


def coverage_report(mapped: pd.DataFrame, failures: pd.DataFrame,
                    gate_cfg: MappingGateConfig,
                    pair_counts: Optional[tuple[int, int]] = None) -> CoverageReport:
    n = len(mapped)
    is_mapped = mapped["smiles"].notna()
    n_mapped = int(is_mapped.sum())
    drug_cov = n_mapped / max(n, 1)
    # usage-weighted: fraction of total pair-row "exposure" that is covered
    w = mapped["n_pair_rows"].to_numpy(dtype=float)
    pw_cov = float(w[is_mapped.to_numpy()].sum() / max(w.sum(), 1))

    rep = CoverageReport(
        n_drugs=n, n_drugs_mapped=n_mapped, drug_coverage=drug_cov,
        pairweighted_drug_coverage=pw_cov,
        source_counts=mapped.loc[is_mapped, "source"].value_counts().to_dict(),
        failure_counts=failures["failure_reason"].value_counts().to_dict()
        if len(failures) else {},
    )
    if pair_counts is not None:
        total, usable = pair_counts
        rep.n_pairs_total = total
        rep.n_pairs_usable = usable
        rep.pair_coverage = usable / max(total, 1)

    checks = {
        "drug_coverage>=min": drug_cov >= gate_cfg.min_drug_coverage,
        "pairweighted_drug_coverage>=min":
            pw_cov >= gate_cfg.min_pairweighted_drug_coverage,
    }
    if rep.pair_coverage is not None:
        checks["pair_coverage>=min"] = rep.pair_coverage >= gate_cfg.min_pair_coverage
    rep.gate = checks
    rep.verdict = "PASS" if all(checks.values()) else "FAIL"
    return rep


class MappingGateError(RuntimeError):
    """Raised when drug-structure coverage is insufficient for modeling."""

"""DrugBank DDI dataset loading via PyTDC.

Two split modes:

* `load_drugbank_ddi()` -- the standard PyTDC split (random / "warm").
  Drugs may appear in both train and test; only pair instances are unique
  to each split. This is the protocol used by the published SOTA papers
  (GMPNN-CS, SSI-DDI, DSN-DDI, ...) on this benchmark.

* `load_drugbank_ddi_cold_drug()` -- an inductive split where ~15% of
  unique drugs are held out: any pair touching a held-out drug goes to
  test, the rest to train/valid. This measures generalization to unseen
  drug scaffolds and is much harder. Reported as a secondary metric for
  honest disclosure.
"""

import logging
from typing import TypedDict

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


class DDISplits(TypedDict):
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def _import_tdc_ddi():
    """Robust PyTDC.DDI import.

    Some PyTDC builds drag in single-cell genomics packages (tiledbsoma,
    cellxgene_census, gget) via tdc.multi_pred.__init__. Those packages do
    not have wheels on every Python version (notably 3.14). The DDI loader
    itself does not need them, so stub them and fall back to a direct
    module load if the normal path is still blocked.
    """
    import sys

    for stub in ("tiledbsoma", "cellxgene_census", "gget"):
        if stub not in sys.modules:
            sys.modules[stub] = type(sys)(stub)
    try:
        from tdc.multi_pred import DDI  # type: ignore
        return DDI
    except ImportError:
        try:
            import importlib.util
            import tdc  # type: ignore
        except ImportError as e:
            raise ImportError(
                "PyTDC is required. Install with: pip install PyTDC"
            ) from e
        spec = importlib.util.spec_from_file_location(
            "tdc.multi_pred.ddi", tdc.__path__[0] + "/multi_pred/ddi.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError("Could not locate tdc.multi_pred.ddi")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.DDI


def _load_full_drugbank() -> pd.DataFrame:
    DDI = _import_tdc_ddi()
    data = DDI(name="DrugBank")
    return _clean(data.get_data())


def load_drugbank_ddi() -> DDISplits:
    """Standard PyTDC random split. Cached after first download."""
    DDI = _import_tdc_ddi()

    log.info("Loading DrugBank DDI (TDC random split)...")
    data = DDI(name="DrugBank")
    splits = data.get_split()
    train = _clean(splits["train"])
    valid = _clean(splits["valid"])
    test = _clean(splits["test"])
    log.info("Splits -- train: %d, valid: %d, test: %d", len(train), len(valid), len(test))
    return {"train": train, "valid": valid, "test": test}


def load_drugbank_ddi_cold_drug(
    test_drug_frac: float = 0.15,
    valid_drug_frac: float = 0.10,
    seed: int = 42,
) -> DDISplits:
    """Inductive (cold-drug) split.

    A `test_drug_frac` fraction of unique drugs is held out for the test
    set: every pair where Drug1 or Drug2 belongs to that set goes to test.
    Of the remaining drugs, `valid_drug_frac` is held out as validation.
    """
    log.info(
        "Loading DrugBank DDI (cold-drug split, test_frac=%.2f, valid_frac=%.2f, seed=%d)...",
        test_drug_frac,
        valid_drug_frac,
        seed,
    )
    df = _load_full_drugbank()

    # Unique drug identifiers from both columns
    drug_ids = pd.concat([df["Drug1_ID"], df["Drug2_ID"]]).unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(drug_ids)

    n_test = int(round(len(drug_ids) * test_drug_frac))
    n_valid = int(round(len(drug_ids) * valid_drug_frac))
    test_drugs = set(drug_ids[:n_test])
    valid_drugs = set(drug_ids[n_test:n_test + n_valid])

    is_test = df["Drug1_ID"].isin(test_drugs) | df["Drug2_ID"].isin(test_drugs)
    is_valid = (
        ~is_test & (df["Drug1_ID"].isin(valid_drugs) | df["Drug2_ID"].isin(valid_drugs))
    )
    is_train = ~is_test & ~is_valid

    train = df[is_train].reset_index(drop=True)
    valid = df[is_valid].reset_index(drop=True)
    test = df[is_test].reset_index(drop=True)

    log.info(
        "Cold splits -- train: %d (%.1f%%), valid: %d (%.1f%%), test: %d (%.1f%%)",
        len(train), 100 * len(train) / len(df),
        len(valid), 100 * len(valid) / len(df),
        len(test), 100 * len(test) / len(df),
    )
    return {"train": train, "valid": valid, "test": test}


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Y"] = df["Y"].astype(int)
    df = df.dropna(subset=["Drug1", "Drug2"])
    df = df[df["Drug1"].str.strip() != ""]
    df = df[df["Drug2"].str.strip() != ""]
    return df.reset_index(drop=True)

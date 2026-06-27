"""Phase 3.5 gate — strict drug-disjoint cold split checks (no training)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "artifacts" / "research" / "strict_cold_split"

pytestmark = pytest.mark.skipif(not (SC / "strict_cold_canonical_split.csv").exists(),
                                reason="Phase 3.5 artifacts not built yet")


@pytest.fixture(scope="module")
def split():
    return pd.read_csv(SC / "strict_cold_canonical_split.csv",
                       dtype={"pair_id": str, "drug_1": str, "drug_2": str})


@pytest.fixture(scope="module")
def parts():
    return pd.read_csv(SC / "strict_cold_drug_partitions.csv", dtype={"drug_id": str})


@pytest.fixture(scope="module")
def lay():
    return pd.read_csv(SC / "strict_cold_layer_index.csv", dtype={"label_id": str})


def _drugs(split, s):
    d = split[split.split == s]
    return set(d.drug_1) | set(d.drug_2)


def _canon(split, s):
    d = split[split.split == s]
    return set(frozenset((a, b)) for a, b in zip(d.drug_1, d.drug_2))


# 1-3 drug overlaps == 0
def test_01_03_drug_overlaps_zero(split):
    tr, va, te = _drugs(split, "train"), _drugs(split, "valid"), _drugs(split, "test")
    assert len(tr & te) == 0
    assert len(tr & va) == 0
    assert len(va & te) == 0


# 4-6 pair overlaps == 0
def test_04_06_pair_overlaps_zero(split):
    ctr, cva, cte = _canon(split, "train"), _canon(split, "valid"), _canon(split, "test")
    assert len(ctr & cte) == 0 and len(ctr & cva) == 0 and len(cva & cte) == 0


# 7 reversed-pair overlap == 0
def test_07_reversed_pair_zero(split):
    otr = set((a, b) for a, b in zip(split[split.split == "train"].drug_1, split[split.split == "train"].drug_2))
    te = split[split.split == "test"]
    assert sum(1 for a, b in zip(te.drug_1, te.drug_2) if (b, a) in otr) == 0


# 8 cross_partition_withheld is a real, separate split value (not used as train/valid/test)
def test_08_cross_partition_separate(split):
    assert "cross_partition_withheld" in set(split.split.unique())
    assert set(split.split.unique()) <= {"train", "valid", "test", "cross_partition_withheld"}
    assert (split.split == "cross_partition_withheld").sum() > 0


# 9-11 each split's pairs use only that partition's drugs
def test_09_11_pairs_use_only_partition_drugs(split, parts):
    part = dict(zip(parts.drug_id, parts.partition))
    for s in ("train", "valid", "test"):
        d = split[split.split == s]
        assert d.drug_1.map(part).eq(s).all() and d.drug_2.map(part).eq(s).all()


# 12 labels banded using train_frequency only
def test_12_band_from_train_freq(lay):
    def band(f):
        return ("common" if f >= 200 else "mid" if f >= 50 else "rare" if f >= 10
                else "extreme" if f >= 1 else "absent_untrainable")
    assert (lay.frequency_band == lay.train_frequency.map(band)).all()


# 13 absent separate from extreme
def test_13_absent_separate(lay):
    assert (lay.loc[lay.train_frequency == 0, "frequency_band"] == "absent_untrainable").all()
    assert (lay.loc[lay.frequency_band == "extreme", "train_frequency"] >= 1).all()


# 14 serious_rare derived correctly
def test_14_serious_rare_derived(lay):
    serious = lay.severity_heuristic.isin(["serious", "severe", "fatal"])
    expect = lay.frequency_band.isin(["rare", "extreme"]) & serious
    assert (lay.is_serious_rare.astype(bool) == expect).all()


# 15 product types preserved
def test_15_product_types_preserved(parts):
    assert parts.product_type.notna().all()
    assert parts.partition.isin(["train", "valid", "test"]).all()
    assert len(parts) == 1916


# 16 non-graph drugs not deleted (present in train and test)
def test_16_non_graph_retained(parts):
    ng = parts[~parts.has_valid_graph.astype(bool)]
    assert (ng.partition == "train").sum() > 0 and (ng.partition == "test").sum() > 0


# 17 strict artifacts label the split strict_drug_disjoint_cold
def test_17_labelled_strict():
    cfg = (SC / "strict_cold_config.yaml").read_text(encoding="utf-8")
    assert "strict_drug_disjoint_cold" in cfg


# 18 no strict artifact calls the OLD semi-cold split strict cold
def test_18_old_split_not_called_strict():
    t = (SC / "strict_cold_vs_semicold_comparison.md").read_text(encoding="utf-8")
    assert "OLD semi-cold" in t and "No** (overlap 1,217)" in t  # old split explicitly NOT drug-disjoint


# 19 (advisor) strict serious_rare is recomputed from STRICT train_freq, not copied from Phase-2
def test_19_serious_rare_recomputed_not_copied(lay):
    # strict serious_rare_trainable must equal the recomputed value AND differ from Phase-2's 1098
    serious = lay.severity_heuristic.isin(["serious", "severe", "fatal"])
    sr_tr = int((lay.frequency_band.isin(["rare", "extreme"]) & serious & (lay.train_frequency > 0)).sum())
    assert sr_tr == int((lay.is_serious_rare_trainable.astype(bool)).sum())
    assert sr_tr != 1098, "serious_rare appears copied from Phase-2 (should be recomputed on strict bands)"

"""Phase 2 gate — lightweight checks that recompute from SOURCE (not just self-consistency).

No training, no heavy compute. Validates the canonical denominator / product-universe /
layer-definition artifacts against the committed RQ5 data. Run: pytest tests/test_phase2_universe.py
"""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
LAY = ROOT / "artifacts" / "research" / "layers"
DEN = ROOT / "artifacts" / "research" / "denominators"
PU = ROOT / "artifacts" / "research" / "product_universe"

pytestmark = pytest.mark.skipif(not (LAY / "layer_index.csv").exists(),
                                reason="Phase 2 artifacts not built yet")


@pytest.fixture(scope="module")
def li():
    return pd.read_csv(LAY / "layer_index.csv", dtype={"meddra_id": str})


def test_01_label_universe_reproduces(li):
    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv")
    reach = pd.read_csv(RQ5 / "rq5_reachable_labels.csv")
    unreach = pd.read_csv(RQ5 / "rq5_unreachable_labels.csv")
    assert len(li) == len(bi) == 12725                      # modeled
    assert len(reach) + len(unreach) == len(li)             # modeled = reachable + unreachable
    assert len(unreach) == 222 and (li.train_freq == 0).sum() == 457  # absent(457) != unreachable(222)


def test_02_one_band_per_label(li):
    bands = {"common", "mid", "rare", "extreme", "absent_untrainable"}
    assert set(li.frequency_band.unique()) <= bands
    # band must be a pure function of train_freq -> exactly one band each (no label appears twice)
    assert li.meddra_id.is_unique
    # recompute from source and assert equality with committed band column
    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str}
                     ).set_index("meddra_id")["band"]
    rec = li.set_index("meddra_id").frequency_band.replace({"absent_untrainable": "absent"})
    assert (rec == bi.reindex(rec.index)).all()


def test_03_absent_not_folded_into_extreme(li):
    # canonical absent must be its own band, never extreme
    assert (li.loc[li.train_freq == 0, "frequency_band"] == "absent_untrainable").all()
    assert (li.loc[li.frequency_band == "extreme", "train_freq"] >= 1).all()


def test_04_serious_rare_is_derived_view(li):
    serious = {"serious_heuristic", "severe_heuristic", "fatal_heuristic"}
    expect = li.frequency_band.isin(["rare", "extreme"]) & li.severity_axis.isin(serious)
    assert (li.is_serious_rare == expect).all()
    assert int(li.is_serious_rare.sum()) == 1098            # canonical (absent excluded)
    # serious_rare is NOT a frequency band value
    assert "serious_rare" not in set(li.frequency_band.unique())


def test_05_denominator_artifacts_carry_provenance():
    dt = pd.read_csv(DEN / "denominator_table.csv")
    for c in ("key", "value", "source_file", "computation", "evaluability"):
        assert c in dt.columns
    assert (dt["source_file"].str.len() > 0).all()
    assert json.loads((DEN / "denominator_sources.json").read_text())["denominators"]


def test_06_every_product_has_type_and_flags():
    pu = pd.read_csv(PU / "product_universe_table.csv", dtype={"rxnorm_id": str})
    assert len(pu) == 1916
    valid = {"small_molecule_graph_valid", "unresolved_small_molecule", "biologic_or_macromolecule",
             "fixed_dose_combination", "inorganic_or_electrolyte", "vaccine", "unknown_or_other"}
    assert set(pu.product_type.unique()) <= valid
    assert pu.product_type.notna().all()
    for f in ("has_valid_graph", "non_graph_scientifically_expected", "unresolved_mapping_gap",
              "weak_nonstructural_representation", "graph_absence_explicitly_flagged"):
        assert f in pu.columns


def test_07_non_graph_products_in_main_universe():
    pu = pd.read_csv(PU / "product_universe_table.csv")
    assert (~pu.has_valid_graph).sum() == 417               # retained, not deleted
    # no fake graphs for non-small-molecules
    fake = pu[pu.product_type.isin(["biologic_or_macromolecule", "vaccine",
                                    "inorganic_or_electrolyte", "fixed_dose_combination"])]
    assert not fake.has_valid_graph.any()


def test_08_graph_only_is_ablation_only():
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", usecols=["has_graph1", "has_graph2"])
    bg = (pairs.has_graph1.astype(str).str.lower().isin(["true", "1"]) &
          pairs.has_graph2.astype(str).str.lower().isin(["true", "1"]))
    assert int(bg.sum()) == 157889 and int((~bg).sum()) == 54100
    txt = (DEN / "denominator_report.md").read_text(encoding="utf-8").lower()
    assert "ablation" in txt and "no-drop" in txt


def test_09_threshold_arm_cannot_report_serious_rare():
    cov = pd.read_csv(RQ5 / "rq5_full_label_coverage.csv").set_index("Model")
    assert int(cov.loc["A_threshold_delete", "Serious-Rare Evaluated Labels"]) == 0
    # full arms DO evaluate serious-rare
    assert int(cov.loc["E_fulldata_hybrid_asl", "Serious-Rare Evaluated Labels"]) == 771


def test_10_paper_scheme_mismatch_report_exists():
    p = LAY / "layer_conflict_resolution.md"
    assert p.exists()
    t = p.read_text(encoding="utf-8")
    assert "4-stratum" in t and "5-band" in t and "1,195" in t


def test_11_pair_and_label_denominators_match_source(li):
    pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", usecols=["split"])
    sp = pairs.split.value_counts().to_dict()
    sources = json.loads((DEN / "denominator_sources.json").read_text())["denominators"]
    assert sources["train_pair_count"]["value"] == sp["train"] == 119810
    assert sources["valid_pair_count"]["value"] == sp["valid"] == 38139
    assert sources["test_pair_count"]["value"] == sp["test"] == 54040
    assert sources["test_evaluable_label_universe"]["value"] == int((li.test_freq > 0).sum()) == 10773

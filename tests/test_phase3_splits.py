"""Phase 3 gate — split/leakage + weak-label checks (no training).

Encodes the MEASURED reality as regression guards (the Gate-A "NEEDS WORK" verdict lives in
phase3_review.md, not as a red test). Run: pytest tests/test_phase3_splits.py
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
SPL = ROOT / "artifacts" / "research" / "splits"
WL = ROOT / "artifacts" / "research" / "weak_labels"

pytestmark = pytest.mark.skipif(not (SPL / "split_overlap_counts.csv").exists(),
                                reason="Phase 3 artifacts not built yet")


@pytest.fixture(scope="module")
def oc():
    df = pd.read_csv(SPL / "split_overlap_counts.csv")
    return dict(zip(df.metric, df.value))


def _docs(folder):
    return " ".join(p.read_text(encoding="utf-8", errors="ignore") for p in folder.glob("*.md"))


# 1. cold split train/test drug overlap (measured: NOT 0 -> >=1-unseen-drug inductive)
def test_01_drug_overlap_semicold(oc):
    assert oc["drug_overlap_train_test"] == 1217          # strict cold (==0) is NOT met -> Gate A NEEDS WORK
    assert oc["test_pairs_both_unseen"] == 3906           # only the strict subset is truly inductive
    assert oc["heldout_drugs_test_only"] == 292


# 2. train/test canonical pair overlap == 0 (the real leakage guard)
def test_02_pair_disjoint(oc):
    assert oc["canonical_pair_overlap_train_test"] == 0
    assert oc["canonical_pair_overlap_valid_test"] == 0


# 3. reversed-pair overlap == 0
def test_03_reversed_pair_zero(oc):
    assert oc["reversed_pair_overlap_train_test"] == 0
    assert oc["duplicate_pair_id_rows"] == 0
    assert oc["self_pairs_ID1_eq_ID2"] == 0


# 4. no test label frequency used for train-time layer assignment (band from TRAIN rows only)
def test_04_band_from_train_only():
    src = (ROOT / "scripts" / "run_layered_experiment.py").read_text(encoding="utf-8")
    assert 'Y[np.where(cold == "train")[0]].sum(0)' in src      # tf computed from TRAIN rows
    li = pd.read_csv(ROOT / "artifacts" / "research" / "layers" / "layer_index.csv")
    assert (li.train_freq != li.test_freq).any()                # train and test freq are distinct columns


# 5. RxNorm-ID cold behaviour explicitly classified
def test_05_rxnorm_id_classified():
    t = (SPL / "rxnorm_id_leakage_report.md").read_text(encoding="utf-8")
    assert "Random, untrained embeddings" in t and "OOV" in t and "no_id" in t


# 6. all split artifacts have a lineage classification
def test_06_split_artifact_lineage():
    j = json.loads((SPL / "split_artifact_lineage.json").read_text())
    assert j["split_artifacts"]
    for a in j["split_artifacts"].values():
        assert a.get("leakage_class")
    fa = pd.read_csv(SPL / "feature_leakage_audit.csv")
    assert {"lineage", "allowed_as_model_input"} <= set(fa.columns)
    # no outcome-derived feature is allowed as a model input
    bad = fa[(fa.lineage.str.contains("outcome")) & (fa.allowed_as_model_input == "yes")]
    assert len(bad) == 0


# 7. target builder documents zero semantics (unobserved, not negative)
def test_07_zero_semantics_documented():
    t = (WL / "current_target_semantics_audit.md").read_text(encoding="utf-8").lower()
    assert "unobserved" in t and "no curated/confirmed-negative" in t.lower() or "no curated" in t
    assert "98.4" in t


# 8. metric schema includes target_semantics
def test_08_metric_schema_has_target_semantics():
    t = (WL / "metric_language_guard.md").read_text(encoding="utf-8")
    for f in ("target_semantics", "zero_definition", "evaluated_split", "denominator_label_count"):
        assert f in t


# 9. loss sensitivity configs explicitly name how unobserved entries are treated
def test_09_pu_config_names_unobserved_treatment():
    cfg = json.loads((WL / "pu_sensitivity_config.json").read_text())
    assert cfg["target_semantics"]["zero_definition"]
    for name, m in cfg["modes"].items():
        assert m.get("unobserved_treatment"), f"mode {name} missing unobserved_treatment"


def _windows(text, term):
    """Yield +/-90 char windows around each occurrence of `term` (handles line wrapping)."""
    for m in re.finditer(term, text, re.I):
        yield text[max(0, m.start() - 90): m.end() + 90]


# 10. no Phase-3 report asserts zeros are "true negatives" (glossary/negating context is allowed)
def test_10_no_true_negative_claim():
    for folder in (SPL, WL):
        for p in folder.glob("*.md"):
            t = p.read_text(encoding="utf-8")
            for w in _windows(t, r"true[- ]negative"):
                assert re.search(r"forbidden|not |never|n't|does not|!=|NOT|conflates|`", w, re.I), \
                    f"unguarded 'true negative' in {p.name}: ...{w}..."


# 11. 'probability' only near a calibration / negating / glossary context
def test_11_no_unqualified_probability():
    for folder in (SPL, WL):
        for p in folder.glob("*.md"):
            t = p.read_text(encoding="utf-8")
            for w in _windows(t, r"probabilit"):
                assert re.search(r"calibrat|not a probab|only.*probab|ranking score|forbidden|unless|`",
                                 w, re.I), f"unqualified 'probability' in {p.name}: ...{w}..."

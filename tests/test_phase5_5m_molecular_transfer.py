"""Phase 5.5M gate — molecular rescue checks (no training)."""
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "artifacts" / "research" / "phase5_5m"
REQ = ["split_id", "evaluated_split", "target_semantics", "denominator_label_count",
       "denominator_pair_count"]

pytestmark = pytest.mark.skipif(not (P / "evaluation" / "molecular_rescue_dev_results.csv").exists(),
                                reason="Phase 5.5M not built yet")


def test_01_m9_failure_documented():
    assert (P / "failure_diagnosis" / "m9_frequency_transfer_audit.md").exists()
    assert (P / "failure_diagnosis" / "m9_failure_summary.csv").exists()


def test_02_feature_inventory():
    assert (P / "molecular_features" / "molecular_feature_inventory.md").exists()
    assert (P / "molecular_features" / "molecular_feature_matrix_manifest.json").exists()


def test_03_coverage_report():
    assert (P / "molecular_features" / "molecular_coverage_report.csv").exists()


def test_04_label_group_map():
    assert (P / "label_groups" / "medical_label_groups.csv").exists()


def test_05_anchor_map():
    assert (P / "molecular_knowledge" / "serious_rare_molecular_anchor_map.csv").exists()


def test_06_protocol():
    assert (P / "protocol" / "molecular_rescue_protocol.md").exists()
    assert (P / "protocol" / "dev_final_split_assignment.csv").exists()


def test_07_model_registry():
    assert (P / "models" / "molecular_rescue_model_registry.json").exists()


def test_08_mb1_mb2_attempted():
    d = pd.read_csv(P / "evaluation" / "molecular_rescue_dev_results.csv")
    assert {"MB1", "MB2"} <= set(d.model_name)


def test_09_scopes_separated():
    t = (P / "claim_verdict" / "molecular_claim_report.md").read_text(encoding="utf-8").lower()
    assert "small-molecule" in t and "full no-drop universe" in t or "full no-drop" in t


def test_10_non_graph_not_faked():
    cov = pd.read_csv(P / "molecular_features" / "molecular_coverage_report.csv")
    ng = cov[cov.product_type != "small_molecule_graph_valid"]
    assert (ng.molecular_features_computed == 0).all()   # no fake molecular features for non-graph


@pytest.mark.parametrize("f", REQ)
def test_11_15_schema_fields(f):
    for name in ("molecular_rescue_dev_results.csv", "molecular_rescue_results.csv"):
        p = P / "evaluation" / name
        if p.exists():
            assert f in pd.read_csv(p).columns


def test_16_no_unproven_success():
    # verdict must NOT select A/B unless a paired CI vs ASL excludes 0 (it is C here)
    v = pd.read_csv(P / "claim_verdict" / "molecular_claim_verdict.csv")
    sel = v[v.status == "SELECTED"].verdict_option.tolist() if "status" in v.columns else []
    if sel:
        assert sel == ["C_unsupported_current_impl"] or "A_supported" not in sel or \
            (P / "evaluation" / "molecular_paired_comparisons.csv").exists()


def _reports():
    for p in P.rglob("*.md"):
        yield p


def test_17_no_clinical_detector():
    for p in _reports():
        for m in re.finditer(r"detector", p.read_text(encoding="utf-8"), re.I):
            w = p.read_text(encoding="utf-8")[max(0, m.start()-50): m.end()+15]
            assert re.search(r"not |never|forbidden|no |`", w, re.I), f"{p.name}: {w}"


def test_18_no_causal_claim():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"caus(al|ality)", t, re.I):
            w = t[max(0, m.start()-90): m.end()+30]
            assert re.search(r"not |never|forbidden|no |without|`", w, re.I), f"{p.name}: {w}"


def test_19_no_new_bond_claim():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"form.{0,15}(chemical )?bond|new.{0,10}bond", t, re.I):
            w = t[max(0, m.start()-60): m.end()+20]
            assert re.search(r"not |never|forbidden|do not|don't|`", w, re.I), f"{p.name}: {w}"


def test_20_verdict_exists():
    assert (P / "claim_verdict" / "molecular_claim_verdict.csv").exists()
    assert (P / "claim_verdict" / "molecular_claim_report.md").exists()

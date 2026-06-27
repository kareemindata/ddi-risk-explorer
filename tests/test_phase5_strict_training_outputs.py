"""Phase 5 gate — strict-cold training output checks (schema + claim-safety)."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "artifacts" / "research" / "phase5"
REQ = ["split_id", "evaluated_split", "target_semantics", "denominator_label_count",
       "denominator_pair_count", "model_name", "arm_name", "metric_name", "metric_value"]

pytestmark = pytest.mark.skipif(not (P5 / "core" / "core_results_reference_split.csv").exists(),
                                reason="Phase 5 core results not built yet")


def _metric_csvs():
    for p in (P5 / "core" / "core_results_reference_split.csv",
              P5 / "smoke" / "smoke_results.csv",
              P5 / "repeated_strict" / "repeated_strict_results.csv"):
        if p.exists():
            yield p


# 1-6 every metric row has the required schema fields (non-null)
def test_01_06_schema_fields():
    for p in _metric_csvs():
        b = pd.read_csv(p)
        for f in REQ:
            assert f in b.columns, f"{p.name} missing {f}"
            assert b[f].notna().all(), f"{p.name} null in {f}"


# 7 every strict result uses a strict evaluated_split value
def test_07_strict_labeling():
    ok = {"strict_drug_disjoint_cold", "strict_drug_disjoint_cold_reference",
          "strict_drug_disjoint_cold_random", "strict_drug_disjoint_cold_product_stratified"}
    for p in (P5 / "core" / "core_results_reference_split.csv",
              P5 / "repeated_strict" / "repeated_strict_results.csv"):
        if p.exists():
            assert set(pd.read_csv(p).evaluated_split.unique()) <= ok
    # no semi-cold leakage into Phase-5 strict results
    for p in _metric_csvs():
        assert not pd.read_csv(p).evaluated_split.str.contains("semi_cold").any()


# 8 smoke results labeled smoke_only_not_for_claims
def test_08_smoke_labeled():
    s = pd.read_csv(P5 / "smoke" / "smoke_results.csv")
    assert "smoke_only_not_for_claims" in s.columns and s.smoke_only_not_for_claims.all()


def _reports():
    for d in P5.rglob("*.md"):
        yield d


# 9 no report calls unobserved labels true negatives (outside negating/glossary context)
def test_09_no_true_negative():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"true[- ]negative", t, re.I):
            w = t[max(0, m.start() - 90): m.end() + 90]
            assert re.search(r"not |never|\bno\b|n't|forbidden|`|unobserved", w, re.I), f"{p.name}: {w}"


# 10 no report calls scores clinical probabilities
def test_10_no_clinical_probability():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"probabilit", t, re.I):
            w = t[max(0, m.start() - 90): m.end() + 90]
            assert re.search(r"calibrat|not a probab|ranking|forbidden|`|unless", w, re.I), f"{p.name}: {w}"


# 11 no report says clinical DDI detector (outside forbidden listing)
def test_11_no_clinical_detector():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"detector", t, re.I):
            w = t[max(0, m.start() - 60): m.end() + 20]
            assert re.search(r"not |never|forbidden|no |cannot|`", w, re.I), f"{p.name}: {w}"


# 12 no report claims causal DDI prediction
def test_12_no_causal_claim():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"caus(al|ality)", t, re.I):
            w = t[max(0, m.start() - 90): m.end() + 40]
            assert re.search(r"not |never|forbidden|no |cannot|without|`", w, re.I), f"{p.name}: {w}"


# 13 bias-leak guard exists for transfer models and PASSes
def test_13_bias_leak_guard():
    g = P5 / "core" / "bias_leak_guard.json"
    assert g.exists()
    d = json.loads(g.read_text())
    assert all(v.get("PASS") for v in d.values())


# 14 no-ID / OOV-ID configs exist (in the model registry + reference results)
def test_14_id_ablation_configs():
    reg = json.loads((P5 / "core" / "core_model_registry.json").read_text())["models"]
    assert "M6_asl_no_id" in reg and "M7_asl_oov_id" in reg
    assert (P5 / "id_ablation" / "id_ablation_results.csv").exists()


# 15 repeated summary contains all 12 strict split IDs or explicitly marks incomplete
def test_15_repeated_completeness():
    res = P5 / "repeated_strict" / "repeated_strict_results.csv"
    status = P5 / "repeated_strict" / "_split_status.json"
    if not res.exists():
        pytest.skip("repeated run not started")
    n = pd.read_csv(res).split_id.nunique()
    assert n == 12 or status.exists(), "repeated incomplete and no status file to mark it"


# 16 paired comparison file exists if repeated completed (12 splits)
def test_16_paired_if_complete():
    res = P5 / "repeated_strict" / "repeated_strict_results.csv"
    if not res.exists() or pd.read_csv(res).split_id.nunique() < 12:
        pytest.skip("repeated not complete yet")
    assert (P5 / "repeated_strict" / "paired_comparisons.csv").exists()


# 17 claim audit exists (predeclared)
def test_17_claim_audit():
    assert (P5 / "claim_gate" / "phase5_claim_audit.csv").exists()

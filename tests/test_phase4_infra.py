"""Phase 4 gate — evaluation infrastructure checks (no training)."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "artifacts" / "research" / "evaluation"
BL = ROOT / "artifacts" / "research" / "baselines"
LO = ROOT / "artifacts" / "research" / "losses"

pytestmark = pytest.mark.skipif(not (EV / "metrics_schema.json").exists(),
                                reason="Phase 4 artifacts not built yet")
REQ = ["split_id", "evaluated_split", "target_semantics",
       "denominator_label_count", "denominator_pair_count"]


@pytest.fixture(scope="module")
def schema():
    return json.loads((EV / "metrics_schema.json").read_text())


@pytest.fixture(scope="module")
def baselines():
    return pd.read_csv(BL / "baseline_results.csv")


# 1-5 schema requires the five non-null fields
@pytest.mark.parametrize("field", REQ)
def test_01_05_schema_requires(schema, field):
    assert field in schema["required_non_null"]
    assert field in schema["fields"]


# 6 schema supports strict_drug_disjoint_cold
def test_06_schema_supports_strict(schema):
    assert "strict_drug_disjoint_cold" in schema["enums"]["evaluated_split"]
    assert "observed_signal_vs_unobserved" in schema["enums"]["target_semantics"]
    assert "strict_both_drugs_unseen" in schema["enums"]["cold_status"]


# 7 baseline outputs carry repeated strict split IDs
def test_07_repeated_strict_split_ids(baselines):
    strict = baselines[baselines.evaluated_split.str.startswith("strict")]
    assert strict.split_id.nunique() >= 6


# 8-11 baseline outputs include the required schema fields (non-null)
def test_08_11_baseline_has_required(baselines):
    for f in REQ:
        assert f in baselines.columns
        assert baselines[f].notna().all()
    assert (baselines.target_semantics == "observed_signal_vs_unobserved").all()


# 12 loss configs include unobserved_treatment for every loss
def test_12_loss_configs_unobserved(schema_unused=None):
    cfg = json.loads((LO / "loss_sensitivity_configs.json").read_text())
    for name, m in cfg["losses"].items():
        assert m.get("unobserved_treatment"), f"{name} missing unobserved_treatment"
    tbl = pd.read_csv(LO / "loss_assumption_table.csv")
    assert "unobserved_zero_treatment" in tbl.columns and tbl.unobserved_zero_treatment.notna().all()


# 13 loss configs / tables do not call unobserved "true negative"
def test_13_no_true_negative_in_losses():
    for p in list(LO.glob("*.json")) + list(LO.glob("*.csv")) + list(LO.glob("*.md")):
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"true[- ]negative", t, re.I):
            w = t[max(0, m.start() - 90): m.end() + 90]
            assert re.search(r"forbidden|not |never|n't|\bno\b|`", w, re.I), f"unguarded in {p.name}: {w}"


# 14 benchmark claim matrix exists
def test_14_claim_matrix_exists():
    assert (EV / "benchmark_claim_matrix.md").exists()
    assert (EV / "allowed_forbidden_claims.csv").exists()
    df = pd.read_csv(EV / "allowed_forbidden_claims.csv")
    assert "strict_drug_disjoint_cold_repeated_12" in set(df.benchmark)


# 15 legacy relabeling plan exists
def test_15_legacy_plan_exists():
    assert (EV / "legacy_relabeling_plan.md").exists()
    assert (EV / "legacy_metric_migration_plan.md").exists()
    assert (EV / "metric_artifact_audit.csv").exists()


def _reports():
    for d in (EV, BL, LO):
        for p in d.glob("*.md"):
            yield p


# 16 no Phase-4 report calls the OLD (semi-cold) split strict cold
def test_16_old_split_not_strict():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        # the old split must be tied to semi-cold, never to strict_drug_disjoint in the same breath
        for m in re.finditer(r"old semi-?cold|semi[_-]cold", t, re.I):
            w = t[m.start(): m.end() + 60]
            assert "strict_drug_disjoint" not in w, f"old split labelled strict in {p.name}: {w}"


# 17 no Phase-4 report claims clinical probability (outside calibration / glossary)
def test_17_no_clinical_probability():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"probabilit", t, re.I):
            w = t[max(0, m.start() - 90): m.end() + 90]
            assert re.search(r"calibrat|not a probab|forbidden|ranking|`|unless", w, re.I), \
                f"unqualified probability in {p.name}: {w}"


# 18 no Phase-4 report claims causal DDI prediction (outside forbidden-listing)
def test_18_no_causal_claim():
    for p in _reports():
        t = p.read_text(encoding="utf-8")
        for m in re.finditer(r"caus(al|ality)", t, re.I):
            w = t[max(0, m.start() - 90): m.end() + 60]
            assert re.search(r"forbidden|not |never|cannot|no |without|`", w, re.I), \
                f"unguarded causal claim in {p.name}: {w}"

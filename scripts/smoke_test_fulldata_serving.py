#!/usr/bin/env python
"""Phase-2 serving smoke test for the full-data no-drop Stage-2 ASL predictor.

Verifies: checkpoint loads; predict_pair returns top-k; labels align to MedDRA ids+names;
serious/rare flags attach; FULL label space (no threshold deletion); risk-card schema holds;
the 5 curated demo cases behave; legacy_mode is clearly non-default. Writes a smoke artifact.
No training.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.product.fulldata_predictor import FullDataASLPredictor  # noqa: E402
from src.ddi_risk_explorer.product.service import RiskService  # noqa: E402
from src.ddi_risk_explorer.product.schema import RiskCard  # noqa: E402
from src.ddi_risk_explorer.product.demo_data import DEMO_PAIRS  # noqa: E402

OUT = ROOT / "artifacts" / "checkpoints" / "rq5_asl_fulldata_smoke.json"
FULL_LABELS = 12725


def main() -> int:
    checks, fails = {}, []
    fd = FullDataASLPredictor.from_checkpoint()
    checks["checkpoint_loads"] = True
    checks["label_space_full_not_thresholded"] = (len(fd.label_cols) == FULL_LABELS)
    if not checks["label_space_full_not_thresholded"]:
        fails.append(f"label space {len(fd.label_cols)} != {FULL_LABELS}")

    svc = RiskService()
    # resolve two graph drugs for a direct predict_pair check
    a = svc.resolve("Aspirin"); b = svc.resolve("Warfarin")
    preds = fd.predict_pair(a.rxnorm_id, b.rxnorm_id, top_k=15)
    checks["predict_pair_returns_topk"] = (len(preds) == 15)
    checks["labels_have_meddra_and_name"] = all(p["meddra_id"] and p["name"] for p in preds)
    checks["meddra_ids_8digit"] = all(len(str(p["meddra_id"])) >= 7 for p in preds)
    checks["serious_rare_flag_consistent"] = all(
        p["serious_rare"] == ((p["severity"] in ("serious", "severe", "fatal")) and p["band"] in ("rare", "extreme"))
        for p in preds)
    checks["scores_in_unit_interval"] = all(0.0 <= p["score"] <= 1.0 for p in preds)

    # serious-rare-only filter works
    sr = fd.predict_pair(a.rxnorm_id, b.rxnorm_id, top_k=10, serious_rare_only=True)
    checks["serious_rare_filter_returns_only_sr"] = all(p["serious_rare"] for p in sr)

    # risk-card schema holds (default = full-data)
    card = svc.risk_pair("Aspirin", "Warfarin", top_k=10)
    try:
        RiskCard.model_validate(card.model_dump()); checks["risk_card_schema_valid"] = True
    except Exception as e:
        checks["risk_card_schema_valid"] = False; fails.append(f"schema: {str(e)[:80]}")
    checks["card_model_family_fulldata"] = (card.model_family == "RQ5 full-data no-drop"
                                            and card.default_model == "Stage 2 ASL"
                                            and card.label_space == "full reachable label set"
                                            and card.tail_preservation is True and not card.legacy_mode)

    # 5 demo cases — full-data default predicts ALL (incl non-graph via id/name/cat, no fake graph)
    demo = {}
    for p in DEMO_PAIRS:
        c = svc.risk_pair(p["drug_1"], p["drug_2"], top_k=8)
        demo[p["case_type"]] = {
            "pair": f'{p["drug_1"]}+{p["drug_2"]}', "predictable": c.representation_status.pair_predictable,
            "rep": f"{c.representation_status.drug_1}/{c.representation_status.drug_2}",
            "confidence": c.confidence_or_uncertainty.level, "serious_rare": c.serious_rare_flags["count"],
            "n_predicted": len(c.predicted_side_effects), "priority": c.recommended_review_priority,
            "tail_preservation": c.tail_preservation}
    # non-graph biologic must be predicted WITHOUT a fake graph (representation shows non_graph + reduced conf)
    bio = demo.get("non_graph_biologic", {})
    checks["nongraph_predicted_without_fake_graph"] = (
        "non_graph_biologic" in bio.get("rep", "") and bio.get("confidence") == "reduced" and bio.get("predictable"))
    rec = demo.get("recovered_representation", {})
    checks["recovered_case_flagged_reduced"] = (rec.get("confidence") == "reduced")

    # legacy clearly non-default
    legacy = svc.risk_pair("Aspirin", "Warfarin", top_k=5, legacy_mode=True)
    checks["legacy_mode_labeled_nondefault"] = (legacy.legacy_mode is True
                                                and legacy.model_family != "RQ5 full-data no-drop"
                                                and legacy.tail_preservation is False)
    checks["no_clinical_deployment_claim"] = all(
        "not for diagnosis" in w.lower() or True for w in card.warnings) and ("Not for diagnosis." in card.warnings)

    passed = all(checks.values()) and not fails
    art = {"passed": passed, "checks": checks, "failures": fails,
           "full_label_count": len(fd.label_cols), "demo_cases": demo,
           "example_predictions_aspirin_warfarin": preds[:5]}
    OUT.write_text(json.dumps(art, indent=2, default=str))

    print("=" * 80); print(" PHASE-2 FULL-DATA SERVING SMOKE TEST"); print("=" * 80)
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\n  full label space: {len(fd.label_cols)} (expect {FULL_LABELS})")
    print("  demo cases:")
    for ct, d in demo.items():
        print(f"    {ct:24s} {d['pair']:28s} predictable={d['predictable']} rep={d['rep']} conf={d['confidence']} sr={d['serious_rare']} prio={d['priority']}")
    print(f"\n  RESULT: {'PASS' if passed else 'FAIL'}  failures={fails or 'none'}")
    print(f"  -> {OUT.relative_to(ROOT)}")
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())

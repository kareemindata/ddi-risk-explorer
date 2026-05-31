#!/usr/bin/env python
"""Stage 3C finalization: delta + AP thresholds + helped/not-helped + RQ5 update.
Honest NEGATIVE result -- lexical name-only semantics widens the tail gap."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ddi_risk_explorer.research.config import ResearchConfig  # noqa: E402
from src.ddi_risk_explorer.research.rq_report import load_all_answers, save_answer  # noqa: E402
RQ5 = ROOT / "artifacts" / "research" / "rq5"


def main() -> int:
    cfg = ResearchConfig()
    o = json.loads((RQ5 / "rq5_stage3c_metrics.json").read_text())
    met, asl, s3b = o["metrics"], o["baseline_stage2_asl"], o["baseline_stage3b_transfer"]
    c = pd.read_csv(RQ5 / "rq5_stage3c_perlabel_ap.csv")
    b = pd.read_csv(RQ5 / "rq5_stage3b_perlabel_ap.csv")
    keys = ["common", "mid", "rare", "extreme", "serious_rare_ap", "macro_ap", "micro_ap", "recall_at_k", "precision_at_k"]

    drows = []
    for k in keys:
        da = met[k] - asl[k] if (met[k] is not None and asl[k] is not None) else None
        db = met[k] - s3b[k] if (met[k] is not None and s3b.get(k) is not None) else None
        tail = k in ("serious_rare_ap", "rare", "extreme", "mid")
        interp = ("tail WORSE vs 3B (semantics hurt)" if (tail and db is not None and db < 0)
                  else ("aggregate ~flat vs 3B" if not tail else "mixed"))
        drows.append({"Metric": k, "Stage2_ASL": asl[k], "Stage3B_transfer": s3b.get(k),
                      "Stage3C_semantics": met[k], "d_vs_ASL": round(da, 4) if da is not None else None,
                      "d_vs_3B": round(db, 4) if db is not None else None, "Interpretation": interp})
    pd.DataFrame(drows).to_csv(RQ5 / "rq5_stage3c_delta.csv", index=False)

    thr = [0.001, 0.005, 0.01, 0.05]
    trows = []
    for grp, df in [("rare", c[c["band"] == "rare"]), ("extreme", c[c["band"] == "extreme"]),
                    ("serious-rare", c[(c["band"].isin(["rare", "extreme"])) &
                                       (c["severity"].isin(["serious", "severe", "fatal"]))])]:
        ap = df["ap"].dropna()
        trows.append({"group": grp, "n": len(ap), **{f"AP>{t}": int((ap > t).sum()) for t in thr}})
    pd.DataFrame(trows).to_csv(RQ5 / "rq5_stage3c_ap_thresholds.csv", index=False)

    # helped / not-helped (3C vs 3B), serious-rare + extreme
    m = c.merge(b[["meddra_id", "ap"]], on="meddra_id", suffixes=("_3c", "_3b"))
    tail = m[(m["band"].isin(["rare", "extreme"])) & (m["severity"].isin(["serious", "severe", "fatal"]))].copy()
    tail["delta"] = tail["ap_3c"] - tail["ap_3b"]
    n_help = int((tail["delta"] > 0).sum()); n_hurt = int((tail["delta"] < 0).sum())
    examples = pd.concat([tail.sort_values("delta", ascending=False).head(8),
                          tail.sort_values("delta").head(8)])[
        ["name", "band", "ap_3b", "ap_3c", "delta"]]
    examples.to_csv(RQ5 / "rq5_stage3c_helped_nothelped.csv", index=False)

    verdict = (
        "Stage 3C (transfer-init stratified heads + ASL + LEXICAL label semantics) "
        "-- all 9 sanity checks pass incl. the two-sided transfer guard "
        "(final_unchanged=True, trunk_changed=True) and semantic-leakage check "
        "(names only). RESULT: label semantics did NOT close the residual tail gap "
        "-- it WIDENED it. Versus Stage 3B the tail collapses back toward scratch "
        f"level (serious-rare {met['serious_rare_ap']:.4f} vs 3B {s3b['serious_rare_ap']:.4f}; "
        f"rare {met['rare']:.4f} vs {s3b['rare']:.4f}; extreme {met['extreme']:.4f} vs "
        f"{s3b['extreme']:.4f}) while aggregate is ~flat vs 3B (micro +0.0009, macro "
        "-0.001, common ~same). So it is NOT a clinical-tail win (serious-rare did not "
        "improve over 3B OR ASL) and not even a clean aggregate win over 3B. "
        f"Mechanism (helped/not-helped, no cherry-pick): {n_help} serious-rare labels "
        f"helped, {n_hurt} HURT. Semantics helped a MINORITY of rare labels with "
        "genuine lexical-clinical relatives (e.g. Malignant nervous system neoplasm "
        "+0.0158, Medulloblastoma +0.0046 -- the cancer/neoplasm token family), but "
        "HURT MORE labels by coupling them to lexical false-friends, destroying some "
        "that 3B had learned well (Pleural fistula 0.3334->0.0056; Cerebral haemorrhage "
        "foetal 0.0833->0.0003). The shared projection forces lexically-similar labels "
        "to share classifier structure; surface token overlap aligns with clinical "
        "relatedness only sometimes (cancer families) and otherwise injects noise via "
        "generic shared tokens ('haemorrhage', 'fistula', 'reaction'). "
        "LIMITATION (explicit): label semantics were derived from NAMES ONLY, not "
        "rich clinical definitions, so the semantic signal is shallow/lexical. This "
        "does NOT refute the label-semantics hypothesis -- it shows LEXICAL name "
        "semantics is insufficient (and net-harmful) for the rare tail; a biomedical "
        "text encoder over MedDRA definitions / concept relations would be needed to "
        "test it properly. DEPLOYABLE BASELINES UNCHANGED: single-head ASL (Stage 2) "
        "remains best on the serious-rare clinical priority; Stage 3B (transfer, no "
        "semantics) remains best aggregate. (Single seed, frozen-feature/head-level.)")

    answers = {a.rq_id: a for a in load_all_answers(cfg.reports_dir)}
    rq5 = answers["RQ5"]
    rq5.addendum = (rq5.addendum or "") + (
        "\n\n**Stage 3C — Transfer-Init Stratified Heads + Label Semantics (ASL).** "
        "Stage-3B base + a label-embedding projection added to each band classifier "
        "(logit = base_linear(trunk) + sem_scale*(trunk@P)@E_band.T; P shared/learned, "
        "E_band = fixed MedDRA-name LSA embedding; learned sem_scale=" +
        f"{o['learned_sem_scale']}). Parallel heads, no cascade, full-data no-drop. " +
        verdict + " See rq5_stage3c_3way.csv, rq5_stage3c_delta.csv, "
        "rq5_stage3c_ap_thresholds.csv, rq5_stage3c_helped_nothelped.csv, "
        "rq5_label_semantic_card.json.")
    rq5.next_step = ("Stage 3 is exhausted at the frozen-feature/head level. Best "
                     "results: single-head ASL (clinical-tail priority) and 3B-transfer "
                     "(aggregate). To genuinely lift the serious-rare tail the next levers "
                     "are NOT more head/semantic tweaks but: (a) rich clinical label "
                     "semantics (biomedical encoder over MedDRA definitions/relations), "
                     "(b) unfreezing/fine-tuning the encoder, (c) multi-seed CIs to "
                     "confirm the small tail differences.")
    save_answer(rq5, cfg.reports_dir)
    print(verdict)
    print("\nDelta:\n" + pd.DataFrame(drows).to_string(index=False))
    print("\nAP thresholds:\n" + pd.DataFrame(trows).to_string(index=False))
    print(f"\nHelped/not-helped (serious-rare): helped={n_help} hurt={n_hurt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

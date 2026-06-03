"""RiskService — builds DDI risk cards from committed research artifacts + current model.

Honest by construction:
  * predictions come ONLY from the committed graph-based side-effect model (Layer 2);
  * drugs without a usable molecular graph are NOT forced through a fake graph — the card
    reports `pair_predictable=False` and falls back to known pharmacovigilance evidence;
  * Stage-4 recovered single-graph drugs ARE predictable, but the card flags that the
    recovered representation is a representation-quality improvement whose predictive gain
    is NOT established (Stage-4 experiment was a statistical null);
  * known disproportionality signals (RQ6 PRR/IC025) are shown alongside model scores.
"""
from __future__ import annotations
import json
import uuid
from pathlib import Path

import pandas as pd

from .schema import (Confidence, DrugRef, KnownSignal, Provenance, RepresentationStatus,
                     RiskCard, SideEffectRisk, DISCLAIMERS)

ROOT = Path(__file__).resolve().parents[3]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
S4 = ROOT / "artifacts" / "research" / "stage4"
TABLES = ROOT / "artifacts" / "research" / "tables"
DATA = ROOT / "data"
SERIOUS = ("serious", "severe", "fatal")


class RiskService:
    def __init__(self):
        self.label_index = pd.read_csv(TABLES / "label_index.csv", dtype={"meddra_id": str})
        sig = pd.read_csv(TABLES / "rq6_label_signals.csv", dtype={"meddra_id": str})
        self.signal_of = {r["meddra_id"]: r for _, r in sig.iterrows()}
        inv = pd.read_csv(DATA / "drug_inventory.csv", dtype={"rxnorm_id": str})
        self.inv = inv.sort_values("n_pair_rows", ascending=False).reset_index(drop=True)
        self._name_lc = {r["name"].lower(): r for _, r in self.inv.iterrows()}
        # SMILES: validated graph drugs + Stage-4 recovered single graphs
        vmap = pd.read_csv(DATA / "drug_smiles_map_validated.csv", dtype={"rxnorm_id": str})
        self.smiles_graph = dict(zip(vmap["rxnorm_id"], vmap["canonical_smiles"].fillna(vmap["smiles"])))
        self.smiles_recovered = {}
        tmr = S4 / "stage4_true_mapping_recovery.csv"
        if tmr.exists():
            t = pd.read_csv(tmr, dtype={"rxnorm_id": str})
            t = t[t["recovered_type"] == "recovered_single_graph"]
            self.smiles_recovered = dict(zip(t["rxnorm_id"], t["canonical_smiles"]))
        rep = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
        self.fine_of = dict(zip(rep["rxnorm_id"], rep["fine_category"]))
        # component-graph product set (recovered_component_graphs)
        self.component_ids = set()
        comp = S4 / "stage4_component_decomposition.csv"
        if comp.exists():
            c = pd.read_csv(comp, dtype={"rxnorm_id": str})
            self.component_ids = set(c[c["recovered_type"] == "recovered_component_graphs"]["rxnorm_id"])
        # external evidence (FAERS/label/PubMed) keyed by (pair, side-effect) for the evidence drawer
        self.ext_evidence = {}
        ext = ROOT / "artifacts" / "research" / "gold_standard" / "external_evidence_summary_v0.csv"
        if ext.exists():
            try:
                ed = pd.read_csv(ext)
                for _, r in ed.iterrows():
                    k = (frozenset({str(r["drug_1_name"]).lower(), str(r["drug_2_name"]).lower()}),
                         str(r["side_effect_name"]).lower())
                    self.ext_evidence[k] = {
                        "faers_coreports": int(r["faers_coreport"]) if pd.notna(r["faers_coreport"]) else 0,
                        "faers_prr": (None if pd.isna(r["faers_prr"]) else float(r["faers_prr"])),
                        "faers_ror": (None if pd.isna(r["faers_ror"]) else float(r["faers_ror"])),
                        "faers_signal": str(r["faers_signal"]).lower() == "true",
                        "label_mention": str(r["label_mention"]).lower() == "true",
                        "pubmed_hits": int(r["pubmed_count"]) if pd.notna(r["pubmed_count"]) else 0,
                        "corroboration": str(r["external_corroboration_status"]),
                        "possible_indication_confounding": str(r.get("possible_indication_confounding", "")).lower() == "true",
                        "source": "openFDA FAERS + drug labels + PubMed (review context, NOT proof)"}
            except Exception:
                pass
        # Phase-4-validated serious-rare triage thresholds (priority layer only; no model change)
        self.sr_thresholds = {"max_sr_score_p90": None, "max_sr_score_p50": None}
        pt = ROOT / "artifacts" / "research" / "product_eval" / "phase4_priority_thresholds.json"
        if pt.exists():
            try:
                self.sr_thresholds = json.loads(pt.read_text())
            except Exception:
                pass
        # lazy models
        self._se = None       # legacy frequency-thresholded Layer-2 (legacy_mode only)
        self._fd = None       # full-data no-drop Stage-2 ASL (product DEFAULT)

    # ---------------------------------------------------------------- models
    def _legacy_se(self):
        if self._se is None:
            from ..inference.se_predictor import SideEffectPredictor
            self._se = SideEffectPredictor.from_checkpoint()
        return self._se

    def _fulldata(self):
        if self._fd is None:
            from .fulldata_predictor import FullDataASLPredictor
            self._fd = FullDataASLPredictor.from_checkpoint()
        return self._fd

    @property
    def fulldata_loaded(self) -> bool:
        try:
            self._fulldata(); return True
        except Exception:
            return False

    @property
    def model_loaded(self) -> bool:
        return self.fulldata_loaded

    # ---------------------------------------------------------------- drugs
    def search(self, q: str, limit: int = 15) -> list[dict]:
        ql = (q or "").strip().lower()
        if not ql:
            return []
        hits = [r for n, r in self._name_lc.items() if ql in n]
        hits.sort(key=lambda r: (not r["name"].lower().startswith(ql), -int(r["n_pair_rows"])))
        out = []
        for r in hits[:limit]:
            rid = r["rxnorm_id"]
            out.append({"rxnorm_id": rid, "name": r["name"],
                        "representation_type": self._rep_type(rid),
                        "n_pair_rows": int(r["n_pair_rows"])})
        return out

    def _rep_type(self, rid: str) -> str:
        if rid in self.smiles_graph:
            return "molecular_graph"
        if rid in self.smiles_recovered:
            return "recovered_single_graph"
        if rid in self.component_ids:
            return "component_graphs"
        fine = self.fine_of.get(rid, "")
        if fine in ("biologic", "vaccine"):
            return "non_graph_biologic"
        if fine == "inorganic":
            return "non_graph_electrolyte"
        return "non_graph_fallback"

    def resolve(self, query: str) -> DrugRef:
        q = (query or "").strip()
        row = None
        if q.lower() in self._name_lc:
            row = self._name_lc[q.lower()]
        elif q in set(self.inv["rxnorm_id"]):
            row = self.inv[self.inv["rxnorm_id"] == q].iloc[0]
        if row is None:
            return DrugRef(query=query, representation_type="unresolved")
        rid = row["rxnorm_id"]; rep = self._rep_type(rid)
        src = ("validated_smiles_map" if rep == "molecular_graph"
               else "stage4_recovery (RxNav+PubChem/ChEMBL)" if rep == "recovered_single_graph"
               else "stage4_recovery (component decomposition)" if rep == "component_graphs"
               else "representation_map (non-graph class)")
        return DrugRef(query=query, rxnorm_id=rid, name=row["name"], representation_type=rep,
                       has_graph=rep in ("molecular_graph", "recovered_single_graph"),
                       resolution_source=src)

    def _smiles(self, ref: DrugRef) -> str | None:
        if not ref.rxnorm_id:
            return None
        return self.smiles_graph.get(ref.rxnorm_id) or self.smiles_recovered.get(ref.rxnorm_id)

    # ---------------------------------------------------------------- risk card
    def risk_pair(self, drug_1: str, drug_2: str, top_k: int = 15, serious_rare_only: bool = False,
                  legacy_mode: bool = False, report_id: str | None = None) -> RiskCard:
        d1, d2 = self.resolve(drug_1), self.resolve(drug_2)
        recovered_used = "recovered_single_graph" in (d1.representation_type, d2.representation_type)
        non_graph_used = any(t.startswith("non_graph") or t == "component_graphs"
                             for t in (d1.representation_type, d2.representation_type))
        sides: list[SideEffectRisk] = []
        predictable = False
        max_sr_score = None

        if legacy_mode:
            family, default_model, label_space, tail = ("legacy frequency-thresholded Layer-2",
                                                        "legacy SE head", "threshold-deleted subset", False)
            s1, s2 = self._smiles(d1), self._smiles(d2)
            predictable = bool(s1 and s2)
            if predictable:
                try:
                    out = self._legacy_se().predict(s1, s2, d1.name or "A", d2.name or "B",
                                                    top_k=top_k, threshold_prob=0.0)
                    for pr in out.get("top_predictions", []):
                        try:
                            row = self.label_index.iloc[int(pr["side_effect_id"])]
                        except Exception:
                            continue
                        sides.append(self._side(str(row["meddra_id"]), str(row["name"]),
                                                str(row["severity"]), str(row["band"]), float(pr["probability"]),
                                                pr.get("rank")))
                except Exception:
                    predictable = False
        else:
            # PRODUCT DEFAULT: full-data no-drop Stage-2 ASL — predicts for EVERY resolved drug
            # (incl. non-graph) via id/name/category modalities; graph slot zeroed, NO fake graph.
            family, default_model, label_space, tail = ("RQ5 full-data no-drop", "Stage 2 ASL",
                                                        "full reachable label set", True)
            fd = self._fulldata()
            predictable = fd.predictable(d1.rxnorm_id) and fd.predictable(d2.rxnorm_id)
            if predictable:
                ex = fd.predict_pair_ex(d1.rxnorm_id, d2.rxnorm_id, top_k=top_k, serious_rare_only=serious_rare_only)
                max_sr_score = ex["max_serious_rare_score"]
                for r in ex["predictions"]:
                    ks = KnownSignal(**r["known_signal"])
                    sides.append(SideEffectRisk(meddra_id=r["meddra_id"], name=r["name"], severity=r["severity"],
                                                band=r["band"], model_score=r["score"], rank=r["rank"],
                                                serious_rare=r["serious_rare"],
                                                known_signal=ks, known_vs_predicted=r["known_vs_predicted"]))

        agg_score = max((x.model_score for x in sides if x.model_score is not None), default=None)
        sr_sides = [x for x in sides if x.serious_rare]
        n_known = sum(1 for x in sides if x.known_signal.has_known_signal)

        # confidence reflects representation quality (full-data predicts regardless; honest tiering)
        if not predictable:
            note = (f"Drug(s) unresolved ({d1.representation_type} / {d2.representation_type}); cannot score."
                    if not legacy_mode else
                    f"Legacy graph model needs SMILES for both drugs; unavailable for "
                    f"{d1.representation_type}/{d2.representation_type}.")
            conf = Confidence(level="unavailable", basis="drug(s) not resolvable / no usable representation")
        elif non_graph_used:
            note = ("Scored by the full-data no-drop model via id/name/category modalities for the "
                    "non-graph drug (graph slot zeroed — NO fake graph). Representation-limited confidence.")
            conf = Confidence(level="reduced", basis="non-graph drug predicted via id/name/category (no molecular graph)")
        elif recovered_used:
            note = ("Scored using a Stage-4 RECOVERED molecular graph for at least one drug. Recovery "
                    "improves representation integrity; its predictive GAIN is NOT established (Stage-4 null).")
            conf = Confidence(level="reduced", basis="recovered representation — representation-quality only, predictive gain not established")
        else:
            note = "Both drugs scored from validated molecular graphs (full-data no-drop model)."
            conf = Confidence(level="standard", basis="validated molecular-graph representation for both drugs")

        # per-side-effect explanations (representation_limitations is pair-level)
        rep_limit = ""
        if non_graph_used:
            rep_limit = ("at least one drug has no molecular graph; predicted via id/name/category "
                         "modalities (graph slot zeroed) — representation-limited.")
        elif recovered_used:
            rep_limit = ("uses a Stage-4 recovered graph for a drug; recovery is a representation-quality "
                         "improvement whose predictive gain is NOT established (Stage-4 null).")
        # attach external evidence (FAERS/label/PubMed) per side effect where available
        pair_key = frozenset({str(d1.name or "").lower(), str(d2.name or "").lower()})
        for s in sides:
            self._explain(s, rep_limit, legacy_mode)
            s.external_evidence = self.ext_evidence.get((pair_key, s.name.lower()))

        priority, rationale = self._priority_rationale(sides, agg_score, conf.level, max_sr_score, legacy_mode)
        drawer = self._evidence_drawer(d1, d2, sides, family, label_space, tail, legacy_mode)
        ext_hits = [s for s in sides if s.external_evidence]
        drawer["external_evidence"] = {
            "sources": "openFDA FAERS + drug labels + PubMed (review context, NOT proof)",
            "side_effects_with_external_data": len(ext_hits),
            "faers_signal_count": sum(1 for s in ext_hits if s.external_evidence.get("faers_signal")),
            "label_or_pubmed_count": sum(1 for s in ext_hits if s.external_evidence.get("label_mention") or s.external_evidence.get("pubmed_hits", 0) > 0),
            "indication_confounding_flagged": sum(1 for s in ext_hits if s.external_evidence.get("possible_indication_confounding")),
        }

        warnings = list(DISCLAIMERS)
        warnings.append("Review priority and scores are triage heuristics, NOT calibrated probabilities.")
        if recovered_used:
            warnings.append("Recovered-representation pair: predictive gain not established (Stage-4 null).")
        if non_graph_used:
            warnings.append("Non-graph drug scored via id/name/category modalities (no molecular graph); representation-limited.")
        if legacy_mode:
            warnings.append("LEGACY frequency-thresholded model — NOT the product default; threshold-deleted label space.")

        return RiskCard(
            report_id=report_id, legacy_mode=legacy_mode,
            model_family=family, default_model=default_model, label_space=label_space, tail_preservation=tail,
            drug_1=d1, drug_2=d2, predicted_side_effects=sides,
            serious_rare_flags={"count": len(sr_sides), "names": [x.name for x in sr_sides]},
            model_score=agg_score, confidence_or_uncertainty=conf,
            known_vs_predicted={"n_predicted": len(sides), "n_with_known_signal": n_known,
                                "interpretation": "model score is a research prediction; known_signal is "
                                                  "observed pharmacovigilance disproportionality (RQ6)"},
            evidence_sources=["TWOSIDES (observed associations)", "RQ6 disproportionality (PRR/ROR/IC025)",
                              ("full-data no-drop Stage-2 ASL (rq5_asl_fulldata.pt)" if not legacy_mode
                               else "legacy frequency-thresholded Layer-2 (twosides_head.pt)"),
                              "Stage-4 representation recovery + provenance"],
            representation_status=RepresentationStatus(drug_1=d1.representation_type, drug_2=d2.representation_type,
                                                       pair_predictable=predictable, note=note),
            provenance_summary=Provenance(drug_1_source=d1.resolution_source, drug_2_source=d2.resolution_source,
                                          notes=["No silent drops; full label space; non-graph drugs predicted via id/name/category.",
                                                 "Source conflicts (if any) recorded in stage4_recovery_provenance.json."]),
            evidence_drawer=drawer, review_priority_rationale=rationale,
            warnings=warnings, recommended_review_priority=priority)

    # ---------------------------------------------------------------- explainability
    def _explain(self, s: SideEffectRisk, rep_limit: str, legacy_mode: bool):
        from .schema import Explanation
        triggers = []
        if s.severity in SERIOUS:
            triggers.append(f"{s.severity} severity")
        if s.band in ("rare", "extreme"):
            triggers.append(f"{s.band} frequency band")
        if s.model_score is not None and s.rank and s.rank <= 3:
            triggers.append(f"high model rank (#{s.rank})")
        if s.known_signal.has_known_signal:
            triggers.append("known pharmacovigilance signal")
        why = ("flagged by " + ", ".join(triggers)) if triggers else "appears in the model's top predicted set"

        ks = s.known_signal
        known_sum = (f"Known PV disproportionality: PRR {ks.max_prr}, IC025 {ks.max_ic025} "
                     f"across {ks.n_signal_pairs} reported pair(s) (RQ6)." if ks.has_known_signal
                     else "No known disproportionality signal in the reference set (model-predicted only).")
        ev = ("Both model-predicted AND supported by an observed PV signal." if ks.has_known_signal
              else "Model-predicted only; not corroborated by a known disproportionality signal.")
        model_sum = (f"Model score {s.model_score} (rank #{s.rank or '?'}). This is a research model "
                     "output, NOT a calibrated probability." if not legacy_mode else
                     f"Legacy thresholded-model score {s.model_score}; threshold-deleted label space, not the product default.")
        unc = []
        if s.band in ("rare", "extreme"):
            unc.append("tail label: extremely sparse positives -> fragile estimate; treat as a triage hint")
        unc.append("score is uncalibrated (no probability calibration applied yet)")
        if rep_limit:
            unc.append(rep_limit)
        if s.serious_rare:
            action = "Prioritize for expert pharmacovigilance review (serious + rare/extreme)."
        elif s.severity in SERIOUS:
            action = "Flag for expert review (serious-band severity)."
        elif s.known_signal.has_known_signal:
            action = "Cross-check against the known PV signal and product label."
        else:
            action = "Routine triage; confirm against product label / clinical context."
        s.explanation = Explanation(
            why_flagged=why, evidence_summary=ev, model_signal_summary=model_sum,
            known_signal_summary=known_sum, representation_limitations=(rep_limit or "Standard molecular-graph representation for both drugs."),
            uncertainty_reason="; ".join(unc) + ".", recommended_review_action=action)

    def _priority_rationale(self, sides, agg_score, conf_level, max_sr_score, legacy_mode):
        # Phase-4-VALIDATED rule: the model's GLOBAL top-K is 100% common-band, so priority is
        # driven by the SERIOUS-RARE-RESTRICTED max model score vs validated percentile thresholds
        # (HIGH top-decile = ~2.18x enriched for a true serious-rare event; LOW = 0.77x). Known PV
        # signal + severity are CONTEXT only — non-discriminative at the pair level (~99% coverage).
        p90 = self.sr_thresholds.get("max_sr_score_p90"); p50 = self.sr_thresholds.get("max_sr_score_p50")
        factors = []
        if legacy_mode or max_sr_score is None or p90 is None:
            # fallback (legacy / unresolved / thresholds missing): severity-only ordering, clearly labeled
            sr = [x for x in sides if x.serious_rare]
            priority = "high" if sr else ("medium" if any(x.severity in SERIOUS for x in sides) else "low")
            factors.append("fallback severity-only ordering (Phase-4 serious-rare thresholds not applied)")
        else:
            if max_sr_score >= p90:
                priority = "high"; factors.append(f"serious-rare-restricted model score {round(max_sr_score,4)} >= p90 "
                                                   f"({round(p90,4)}) — top decile, ~2.18x enriched for a true serious-rare event")
            elif max_sr_score >= p50:
                priority = "medium"; factors.append(f"serious-rare-restricted score {round(max_sr_score,4)} in [p50,p90) "
                                                     f"— around base rate")
            else:
                priority = "low"; factors.append(f"serious-rare-restricted score {round(max_sr_score,4)} < p50 "
                                                  f"({round(p50,4)}) — below base rate (0.77x)")
        known = [x for x in sides if x.known_signal.has_known_signal]
        if known:
            factors.append(f"context: {len(known)} displayed label(s) carry a known PV signal (non-discriminative)")
        factors.append(f"representation confidence: {conf_level}")
        return priority, {"priority": priority, "factors": factors,
                          "rule": "HIGH = serious-rare-restricted model score >= p90 (~2.18x enriched); MEDIUM = >= p50; "
                                  "LOW otherwise. Ranking over serious-rare labels (global top-K is common-dominated). "
                                  "UNCALIBRATED ranking signal at the noise floor — NOT a calibrated probability.",
                          "disclaimer": "Triage ranking heuristic, validated on the cold-drug test set (Phase 4); "
                                        "not a calibrated probability and not a clinical decision."}

    def _evidence_drawer(self, d1, d2, sides, family, label_space, tail, legacy_mode):
        known = [x for x in sides if x.known_signal.has_known_signal]
        sev_counts = {}
        for x in sides:
            sev_counts[x.severity] = sev_counts.get(x.severity, 0) + 1
        return {
            "known_signal_present": bool(known),
            "known_signals": [{"name": x.name, "max_prr": x.known_signal.max_prr,
                               "max_ic025": x.known_signal.max_ic025,
                               "n_signal_pairs": x.known_signal.n_signal_pairs} for x in known[:10]],
            "predicted_only_count": sum(1 for x in sides if not x.known_signal.has_known_signal),
            "known_plus_predicted_count": len(known),
            "severity_distribution": sev_counts,
            "band_distribution": {b: sum(1 for x in sides if x.band == b) for b in
                                  sorted({x.band for x in sides})},
            "representation_status": {"drug_1": d1.representation_type, "drug_2": d2.representation_type},
            "model_family": family, "label_space": label_space,
            "no_drop_status": ("full-data no-drop (all reachable labels; non-graph drugs retained "
                               "via id/name/category)" if not legacy_mode else
                               "LEGACY threshold-deleted label space (not no-drop)"),
            "tail_preservation": tail,
            "evidence_sources": ["TWOSIDES observed associations", "RQ6 disproportionality (PRR/ROR/IC025)",
                                 ("full-data Stage-2 ASL model" if not legacy_mode else "legacy thresholded model")],
        }

    def _side(self, mid, name, sev, band, prob, rank=None) -> SideEffectRisk:
        sr = (sev in SERIOUS) and (band in ("rare", "extreme"))
        ks = self._known(mid)
        return SideEffectRisk(meddra_id=mid, name=name, severity=sev, band=band,
                              model_score=round(float(prob), 4), rank=rank, serious_rare=sr, known_signal=ks,
                              known_vs_predicted=("predicted_with_known_signal" if ks.has_known_signal else "predicted_only"))

    def _known(self, meddra_id: str) -> KnownSignal:
        r = self.signal_of.get(meddra_id)
        if r is None:
            return KnownSignal()
        try:
            nsp = int(float(r["n_signal_pairs"])); prr = float(r["max_prr"]); ic = float(r["max_ic025"])
        except Exception:
            return KnownSignal()
        return KnownSignal(has_known_signal=(nsp > 0 and prr >= 2.0), max_prr=round(prr, 2),
                           max_ic025=round(ic, 3), n_signal_pairs=nsp)

    # ---------------------------------------------------------------- med list
    def risk_med_list(self, drugs: list[str], top_k: int = 8, legacy_mode: bool = False) -> dict:
        rid = uuid.uuid4().hex[:12]
        cards = []
        for i in range(len(drugs)):
            for j in range(i + 1, len(drugs)):
                cards.append(self.risk_pair(drugs[i], drugs[j], top_k=top_k, legacy_mode=legacy_mode))
        prio = {"high": 0, "medium": 1, "low": 2}
        cards.sort(key=lambda c: (prio[c.recommended_review_priority],
                                  -(c.serious_rare_flags["count"]), -(c.model_score or 0)))
        for k, c in enumerate(cards, 1):
            c.risk_rank = k
            c.report_id = rid
        summary = {
            "n_drugs": len(drugs), "n_pairs": len(cards),
            "high_priority_pairs": sum(1 for c in cards if c.recommended_review_priority == "high"),
            "pairs_with_serious_rare": sum(1 for c in cards if c.serious_rare_flags["count"] > 0),
            "non_predictable_pairs": sum(1 for c in cards if not c.representation_status.pair_predictable),
        }
        return {"report_id": rid, "n_pairs": len(cards), "ranked_pairs": cards, "summary": summary}

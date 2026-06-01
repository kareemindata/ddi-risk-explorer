"""Full-data no-drop Stage-2 ASL predictor (product default).

Serves the materialized `artifacts/checkpoints/rq5_asl_fulldata.pt` over the FULL reachable
label space (no threshold deletion, not graph-only). Because the model is multi-modal
(frozen GINE graph + id + name-bag + category + modality flags), it predicts for EVERY
resolved drug — including non-graph biologics/electrolytes — via the id/name/category
modalities, with the graph slot honestly zeroed (NO fake graph). This is the no-drop
property the legacy frequency-thresholded predictor lacked.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
TABLES = ROOT / "artifacts" / "research" / "tables"
CKPT = ROOT / "artifacts" / "checkpoints" / "rq5_asl_fulldata.pt"
SERIOUS = ("serious", "severe", "fatal")


class FullDataModelUnavailable(RuntimeError):
    pass


class FullDataASLPredictor:
    MODEL_FAMILY = "RQ5 full-data no-drop"
    DEFAULT_MODEL = "Stage 2 ASL"
    LABEL_SPACE = "full reachable label set"
    TAIL_PRESERVATION = True

    def __init__(self, model, feats, row_of, device, label_cols, signal_of):
        self.model = model
        self.feats = feats
        self.row_of = row_of
        self.device = device
        self.label_cols = label_cols          # DataFrame: col, meddra_id, name, severity, band
        self.signal_of = signal_of
        self._sr_mask = ((label_cols["severity"].isin(SERIOUS)) &
                         (label_cols["band"].isin(["rare", "extreme"]))).to_numpy()
        self._sr_cols = self._sr_mask.nonzero()[0]

    # ------------------------------------------------------------------ load
    @classmethod
    def from_checkpoint(cls, path: Path = CKPT, device=None):
        import torch
        from ..research.multimodal import MultiModalDrugModel, build_drug_feature_tensors
        from ..research.config import ResearchConfig, band_of
        if not path.exists():
            raise FullDataModelUnavailable(
                f"Full-data serving checkpoint not found at {path}. "
                "Run scripts/materialize_rq5_asl_fulldata.py.")
        device = device or __import__("torch").device(ResearchConfig().resolve_device())
        ck = torch.load(path, map_location=device, weights_only=False)
        cfg = ck["model_config"]; ff = ck["feature_files"]
        idv = pd.read_csv(ROOT / ff["id_vocab"], dtype={"rxnorm_id": str})
        id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
        rep_map = pd.read_csv(ROOT / ff["representation_map"], dtype={"rxnorm_id": str})
        feats, row_of, _, _ = build_drug_feature_tensors(
            rep_map, id_vocab, ROOT / ff["name_tokens"], ROOT / ff["graph_emb_npz"], ff["categories"], device)
        model = MultiModalDrugModel(
            cfg["n_drugs"], cfg["n_tokens"], cfg["n_categories"], cfg["n_labels"],
            use_graph=cfg["use_graph"], use_id=cfg["use_id"], use_name=cfg["use_name"], use_cat=cfg["use_cat"])
        model.load_state_dict(ck["model_state_dict"]); model.to(device).eval()

        # label-column map = band index recomputed from TRAIN frequencies (same as training)
        import scipy.sparse as sp
        Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr()
        pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"ID1": str, "ID2": str})
        tfreq = np.asarray((Y[np.where(pairs["split"].to_numpy() == "train")[0]] > 0).sum(0)).ravel()
        bi = pd.read_csv(ROOT / ff["label_band_index"], dtype={"meddra_id": str}).sort_values("col").reset_index(drop=True)
        bi["band"] = [band_of(int(tfreq[c])) for c in bi["col"].to_numpy()]
        label_cols = bi[["col", "meddra_id", "name", "severity", "band"]].reset_index(drop=True)
        sig = pd.read_csv(TABLES / "rq6_label_signals.csv", dtype={"meddra_id": str})
        signal_of = {r["meddra_id"]: r for _, r in sig.iterrows()}
        return cls(model, feats, row_of, device, label_cols, signal_of)

    # ------------------------------------------------------------------ predict
    def predictable(self, rxnorm_id: str | None) -> bool:
        return bool(rxnorm_id) and rxnorm_id in self.row_of

    def _rows_for(self, prob, order, top_k):
        out = []
        for rank, col in enumerate(order[:top_k], 1):
            row = self.label_cols.iloc[int(col)]
            mid = str(row["meddra_id"]); sev = str(row["severity"]); band = str(row["band"])
            sr = (sev in SERIOUS) and (band in ("rare", "extreme"))
            ks = self._known(mid)
            out.append({"meddra_id": mid, "name": str(row["name"]), "severity": sev, "band": band,
                        "score": round(float(prob[col]), 4), "rank": rank, "serious_rare": sr,
                        "known_signal": ks,
                        "known_vs_predicted": ("predicted_with_known_signal" if ks["has_known_signal"] else "predicted_only")})
        return out

    def predict_pair_ex(self, rxnorm_id_1: str, rxnorm_id_2: str, top_k: int = 15,
                        serious_rare_only: bool = False) -> dict:
        """One forward pass -> global (or serious-rare-restricted) top-k predictions PLUS the
        serious-rare-restricted signal used for Phase-4-validated triage priority."""
        import torch
        if not (self.predictable(rxnorm_id_1) and self.predictable(rxnorm_id_2)):
            return {"predictions": [], "max_serious_rare_score": None, "serious_rare_top": []}
        i1 = torch.tensor([self.row_of[rxnorm_id_1]], device=self.device)
        i2 = torch.tensor([self.row_of[rxnorm_id_2]], device=self.device)
        with torch.no_grad():
            prob = torch.sigmoid(self.model(self.feats, i1, i2)).cpu().numpy().ravel()
        order = np.argsort(-prob)
        disp_order = order[self._sr_mask[order]] if serious_rare_only else order
        # serious-rare-restricted ranking (the meaningful triage view; global top-K is common-dominated)
        sr_sorted = self._sr_cols[np.argsort(-prob[self._sr_cols])]
        max_sr = float(prob[self._sr_cols].max()) if self._sr_cols.size else None
        return {"predictions": self._rows_for(prob, disp_order, top_k),
                "max_serious_rare_score": max_sr,
                "serious_rare_top": self._rows_for(prob, sr_sorted, top_k)}

    def predict_pair(self, rxnorm_id_1: str, rxnorm_id_2: str, top_k: int = 15,
                     serious_rare_only: bool = False) -> list[dict]:
        return self.predict_pair_ex(rxnorm_id_1, rxnorm_id_2, top_k, serious_rare_only)["predictions"]

    def _known(self, meddra_id: str) -> dict:
        r = self.signal_of.get(meddra_id)
        if r is None:
            return {"has_known_signal": False, "max_prr": None, "max_ic025": None, "n_signal_pairs": None}
        try:
            nsp = int(float(r["n_signal_pairs"])); prr = float(r["max_prr"]); ic = float(r["max_ic025"])
        except Exception:
            return {"has_known_signal": False, "max_prr": None, "max_ic025": None, "n_signal_pairs": None}
        return {"has_known_signal": (nsp > 0 and prr >= 2.0), "max_prr": round(prr, 2),
                "max_ic025": round(ic, 3), "n_signal_pairs": nsp}

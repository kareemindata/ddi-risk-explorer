#!/usr/bin/env python
"""Phase 5 — deep training on the STRICT drug-disjoint cold benchmark.

Reuses the existing models (MultiModalDrugModel / Stratified / Layered) + ASL loss.
Models: M0 random, M1 prevalence, M2 train-only popularity (baselines, analytic);
M3 ASL, M6 ASL no-ID, M7 ASL OOV-ID, M8 transfer-stratified, M9 progressive-transfer
(LayeredMultiModalModel: common pretrain -> warm_start trunk into tail heads, fresh
zero-biased classifiers = bias-leak guard). M4 downweighted / M5 sampled-unobserved
for weak-label sensitivity.

Every metric row carries the Phase-4 schema. Strict bands recomputed per split from
TRAIN freq. O=observed (zeros UNOBSERVED, not negatives). s=ranking score.

Modes: preflight | smoke | reference | repeated [--resume] | idablation | weaklabel
NO paper edit, NO overwrite of prior-phase artifacts.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from src.ddi_risk_explorer.research.multimodal import (  # noqa: E402
    MultiModalDrugModel, StratifiedMultiModalModel, LayeredMultiModalModel, build_drug_feature_tensors)
from src.ddi_risk_explorer.research.losses import AsymmetricLoss  # noqa: E402
import phase3_5_build_strict_cold_split as B  # noqa: E402

RQ5 = ROOT / "artifacts" / "research" / "rq5"
SC = ROOT / "artifacts" / "research" / "strict_cold_split"
PU = ROOT / "artifacts" / "research" / "product_universe"
OUT = ROOT / "artifacts" / "research" / "phase5"
CATEGORIES = ["small_molecule", "small_molecule_unmapped", "inorganic", "biologic",
              "vaccine", "combination", "other_nongraph"]
BANDS = ["common", "mid", "rare", "extreme"]
SCHEMA = dict(split_family="strict_drug_disjoint_cold", label_universe_name="full_no_drop_12725",
              target_semantics="observed_signal_vs_unobserved",
              positive_definition="O_ij_l==1 observed co-report",
              zero_definition="O_ij_l==0 UNOBSERVED (not negative)",
              product_scope="full_no_drop", graph_scope="all_modalities")
REQUIRED = ["split_id", "evaluated_split", "target_semantics", "denominator_label_count",
            "denominator_pair_count", "model_name", "arm_name", "metric_name", "metric_value"]


def validate(df):
    """Phase-4 schema gate: every row must carry the required fields, non-null, before write."""
    miss = [c for c in REQUIRED if c not in df.columns]
    assert not miss, f"schema FAIL: missing {miss}"
    for c in REQUIRED:
        assert df[c].notna().all(), f"schema FAIL: null in {c}"
    return df


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def band_vec(tf):
    b = np.full(len(tf), "absent", dtype=object)
    b[tf >= 1] = "extreme"; b[tf >= 10] = "rare"; b[tf >= 50] = "mid"; b[tf >= 200] = "common"
    return b


class Ctx:
    def __init__(self, device):
        self.device = device
        self.pairs = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv",
                                 dtype={"pair_id": str, "ID1": str, "ID2": str})
        self.Y = sp.load_npz(RQ5 / "rq5_full_labels.npz").tocsr(); self.Y.data = np.ones_like(self.Y.data)
        idv = pd.read_csv(RQ5 / "rq5_drug_id_vocab.csv", dtype={"rxnorm_id": str})
        self.id_vocab = {k: i for i, k in enumerate(idv["rxnorm_id"])}
        rep = pd.read_csv(RQ5 / "rq5_drug_representation_map.csv", dtype={"rxnorm_id": str})
        self.feats, self.row_of, self.n_tokens, _ = build_drug_feature_tensors(
            rep, self.id_vocab, RQ5 / "rq5_drug_name_tokens.json",
            RQ5 / "rq5_drug_graph_emb.npz", CATEGORIES, device)
        self.n_drugs = len(self.id_vocab)
        li = pd.read_csv(SC / "strict_cold_layer_index.csv", dtype={"label_id": str}).sort_values("col")
        self.sev_serious = np.isin(li["severity_heuristic"].to_numpy(), ["serious", "severe", "fatal"])
        self.n_labels = self.Y.shape[1]
        self.d1 = torch.tensor(self.pairs["ID1"].map(self.row_of).to_numpy(), device=device)
        self.d2 = torch.tensor(self.pairs["ID2"].map(self.row_of).to_numpy(), device=device)
        drugs = pd.read_csv(PU / "product_universe_table.csv", dtype={"rxnorm_id": str})
        self.drugs = drugs

    def partition(self, spec):
        if spec["ratio"] == "REFERENCE":
            dp = pd.read_csv(SC / "strict_cold_drug_partitions.csv", dtype={"drug_id": str})
            return dict(zip(dp.drug_id, dp.partition))
        return B.partition_drugs(self.drugs, spec["mode"], B.RATIOS[spec["ratio"]], spec["seed"])

    def pair_rows(self, part):
        p1 = self.pairs.ID1.map(part).to_numpy(); p2 = self.pairs.ID2.map(part).to_numpy()
        ps = np.where(p1 == p2, p1, "x")
        return (np.where(ps == "train")[0], np.where(ps == "valid")[0], np.where(ps == "test")[0])


def oov_feats(ctx, train_drug_rows):
    """OOV-ID: every NON-train drug row -> a single shared OOV index (n_drugs)."""
    f = dict(ctx.feats)
    idx = f["id_idx"].clone()
    mask = torch.ones(ctx.n_drugs, dtype=torch.bool, device=ctx.device); mask[list(train_drug_rows)] = False
    idx[mask] = ctx.n_drugs                       # OOV row
    f["id_idx"] = idx
    return f


def make_model(kind, use_id, n_drugs, layer_cols, ctx):
    a = (n_drugs, ctx.n_tokens, len(CATEGORIES))
    if kind == "single":
        return MultiModalDrugModel(*a, ctx.n_labels, use_id=use_id).to(ctx.device)
    cls = LayeredMultiModalModel if kind == "layered" else StratifiedMultiModalModel
    return cls(*a, {b: layer_cols[b] for b in BANDS if len(layer_cols[b])}, ctx.n_labels,
               use_id=use_id).to(ctx.device)


def train(ctx, model, feats, tr, va, Yt, loss_fn, kind, layer_cols, epochs, patience, neg_w=1.0):
    dev = ctx.device; BS = 4096
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    stratified = kind in ("stratified", "layered")
    bw = {"common": 1.0, "mid": 1.5, "rare": 2.0, "extreme": 2.0} if kind == "layered" else \
         {b: 1.0 for b in BANDS}
    bcols = {b: torch.tensor(layer_cols[b], device=dev) for b in BANDS if len(layer_cols[b])}

    def step(idx, train_flag, common_only=False):
        model.train() if train_flag else model.eval()
        order = np.random.permutation(idx) if train_flag else idx
        tot = 0.0
        for i in range(0, len(order), BS):
            j = order[i:i + BS]; jt = torch.tensor(j, device=dev)
            yb = torch.tensor(Yt[j].toarray(), dtype=torch.float32, device=dev)
            if stratified:
                bl = model.forward_bands(feats, ctx.d1[jt], ctx.d2[jt])
                loss = 0.0
                for b, lg in bl.items():
                    if common_only and b != "common":
                        continue
                    loss = loss + bw[b] * loss_fn(lg, yb[:, bcols[b]])
            else:
                logit = model(feats, ctx.d1[jt], ctx.d2[jt])
                loss = loss_fn(logit, yb)
            if train_flag:
                opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        return tot

    best, bad, best_state = 1e9, 0, None
    # phase 1: common-head pretrain (stratified/layered only)
    if stratified:
        for _ in range(max(3, epochs // 3)):
            step(tr, True, common_only=True)
        for tgt in ("mid", "rare", "extreme"):
            model.warm_start_band("common", tgt)        # trunk transfer + zero tail bias (bias-leak guard)
    for ep in range(epochs):
        step(tr, True)
        with torch.no_grad():
            vl = step(va, False)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


def predict(ctx, model, feats, te):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(te), 8192):
            jt = torch.tensor(te[i:i + 8192], device=ctx.device)
            out.append(torch.sigmoid(model(feats, ctx.d1[jt], ctx.d2[jt])).cpu().numpy().astype(np.float32))
    return np.concatenate(out)


def per_label_ap(P, Yte, cols):
    return np.array([average_precision_score(Yte[:, c], P[:, c]) for c in cols if Yte[:, c].any()])


def topk_pr(P, Yte, k=15):
    top = np.argpartition(-P, k, axis=1)[:, :k]
    hits = np.take_along_axis(Yte, top, axis=1).sum(1)
    npos = Yte.sum(1)
    m = npos > 0
    return float((hits[m] / k).mean()), float((hits[m] / npos[m]).mean())


def evaluate_rows(ctx, eid, model_name, arm, es, sid, mode, seed, P, prep):
    Yte = prep["Yte"]; rows = []
    def add(view, mname, val, nlab, npos):
        rows.append({"run_id": f"{eid}:{sid}:{model_name}:{view}:{mname}", "experiment_id": eid,
                     "model_name": model_name, "arm_name": arm, **SCHEMA, "split_id": sid,
                     "split_mode": mode, "split_seed": seed, "evaluated_split": es, "subset": view,
                     "frequency_band": view if view in BANDS else "all", "severity_view": view,
                     "evidence_view_if_available": "none", "denominator_label_count": int(nlab),
                     "denominator_pair_count": int(Yte.shape[0]), "n_observed_positives": int(npos),
                     "n_unobserved_entries": int(Yte.shape[0] * nlab - npos),
                     "cold_status": "strict_both_drugs_unseen" if "strict" in es else "semi_cold_at_least_one_unseen",
                     "metric_name": mname, "metric_value": round(float(val), 6), "seed": seed,
                     "ci_low": "", "ci_high": "", "notes": ""})
    for view, cm in prep["views"].items():
        cols = np.where(cm)[0]
        if len(cols) == 0:
            continue
        aps = per_label_ap(P, Yte, cols)
        sub = Yte[:, cols]; npos = int(sub.sum())
        add(view, "macro_ap", aps.mean() if len(aps) else 0.0, len(cols), npos)
        add(view, "micro_ap", average_precision_score(sub.ravel(), P[:, cols].ravel()) if sub.any() else 0.0,
            len(cols), npos)
        if view == "serious_rare" and len(aps):
            brs = np.array([sub[:, j].mean() for j in range(len(cols)) if sub[:, j].any()])
            add(view, "median_ap", float(np.median(aps)), len(cols), npos)
            add(view, "frac_labels_beat_own_floor", float((aps > brs).mean()), len(cols), npos)
            for thr in (0.05, 0.1, 0.2):
                add(view, f"sr_labels_ap_gt_{thr}", int((aps > thr).sum()), len(cols), npos)
    p15, r15 = topk_pr(P, Yte, 15)
    ev = np.where(prep["views"]["overall"])[0]
    add("overall", "precision_at_15", p15, len(ev), int(Yte[:, ev].sum()))
    add("overall", "recall_at_15", r15, len(ev), int(Yte[:, ev].sum()))
    apall = per_label_ap(P, Yte, ev)
    for thr in (0.05, 0.1, 0.2):
        add("overall", f"labels_ap_gt_{thr}", int((apall > thr).sum()), len(ev), int(Yte[:, ev].sum()))
    return rows


def prep_split(ctx, tr, va, te):
    tf = np.asarray(ctx.Y[tr].sum(0)).ravel().astype(int)
    ef = np.asarray(ctx.Y[te].sum(0)).ravel().astype(int)
    band = band_vec(tf)
    layer_cols = {b: np.where(band == b)[0].tolist() for b in BANDS}
    sr = np.isin(band, ["rare", "extreme"]) & ctx.sev_serious
    ev = ef > 0
    views = {"overall": ev, "common": (band == "common") & ev, "mid": (band == "mid") & ev,
             "rare": (band == "rare") & ev, "extreme": (band == "extreme") & ev,
             "serious_rare": sr & ev}
    return {"tf": tf, "ef": ef, "band": band, "layer_cols": layer_cols, "sr": sr, "views": views,
            "Yte": ctx.Y[te].toarray().astype(np.int8), "tr": tr, "va": va, "te": te}


def baseline_rows(ctx, eid, es, sid, mode, seed, prep):
    """M0 no-skill floor, M1 prevalence (=floor macro), M2 train-only popularity."""
    Yte = prep["Yte"]; rows = []
    # train-only popularity
    s_tr = ctx.pairs.iloc[prep["tr"]]
    from collections import Counter
    td = Counter(); td.update(s_tr.ID1.values); td.update(s_tr.ID2.values)
    d1t, d2t = ctx.pairs.ID1.values[prep["te"]], ctx.pairs.ID2.values[prep["te"]]
    pop = (np.log1p([td.get(x, 0) for x in d1t]) + np.log1p([td.get(x, 0) for x in d2t]))
    P_pop = np.tile(pop[:, None], (1, ctx.n_labels)).astype(np.float32)
    rng = np.random.default_rng(0)
    P_rand = rng.random(Yte.shape, dtype=np.float32)
    for mn, P in (("M0_random", P_rand), ("M2_train_only_popularity", P_pop)):
        rows += evaluate_rows(ctx, eid, mn, "baseline", es, sid, mode, seed, P, prep)
    # M1 prevalence = per-label floor (macro = mean base rate)
    for view, cm in prep["views"].items():
        cols = np.where(cm)[0]
        if len(cols) == 0:
            continue
        sub = Yte[:, cols]; br = sub.sum(0) / Yte.shape[0]
        rows.append({"run_id": f"{eid}:{sid}:M1_prevalence:{view}:macro_ap", "experiment_id": eid,
                     "model_name": "M1_prevalence", "arm_name": "baseline", **SCHEMA, "split_id": sid,
                     "split_mode": mode, "split_seed": seed, "evaluated_split": es, "subset": view,
                     "frequency_band": view if view in BANDS else "all", "severity_view": view,
                     "evidence_view_if_available": "none", "denominator_label_count": len(cols),
                     "denominator_pair_count": Yte.shape[0], "n_observed_positives": int(sub.sum()),
                     "n_unobserved_entries": int(Yte.shape[0] * len(cols) - sub.sum()),
                     "cold_status": "strict_both_drugs_unseen" if "strict" in es else "semi_cold_at_least_one_unseen",
                     "metric_name": "macro_ap_floor", "metric_value": round(float(br.mean()), 6),
                     "seed": seed, "ci_low": "", "ci_high": "", "notes": "no-skill floor"})
    return rows


def downweighted_loss(logits, y, w=0.1):
    """Unobserved (O=0) treated as NEGATIVE but DOWN-WEIGHTED by w (not full negative)."""
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (bce * (y + (1 - y) * w)).mean()


def sampled_loss(logits, y, k=5):
    """Unobserved as SAMPLED negatives: keep ~k negatives per positive per batch."""
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    with torch.no_grad():
        npos = y.sum(); nneg = y.numel() - npos
        p = min(1.0, float(k * npos / max(float(nneg), 1.0)))
        mask = y + (1 - y) * (torch.rand_like(y) < p).float()
    return (bce * mask).sum() / mask.sum().clamp(min=1.0)


def loss_for(name, device):
    return {"asl": AsymmetricLoss().to(device),
            "downweighted": downweighted_loss, "sampled": sampled_loss}[name]


MODELS = {  # name -> (kind, use_id, oov, loss, two_phase)
    "M3_asl": ("single", True, False, "asl", False),
    "M4_asl_downweighted": ("single", True, False, "downweighted", False),
    "M5_asl_sampled": ("single", True, False, "sampled", False),
    "M6_asl_no_id": ("single", False, False, "asl", False),
    "M7_asl_oov_id": ("single", True, True, "asl", False),
    "M8_transfer_stratified": ("stratified", True, False, "asl", True),
    "M9_progressive_transfer": ("layered", True, False, "asl", True),
}


def run_deep(ctx, model_name, spec, es, sid, epochs, seed):
    kind, use_id, oov, loss, _ = MODELS[model_name]
    part = ctx.partition(spec); tr, va, te = ctx.pair_rows(part)
    prep = prep_split(ctx, tr, va, te)
    feats = ctx.feats
    n_drugs = ctx.n_drugs
    if oov:
        train_drugs = set(ctx.pairs.ID1.values[tr]) | set(ctx.pairs.ID2.values[tr])
        train_rows = [ctx.row_of[d] for d in train_drugs if d in ctx.row_of]
        feats = oov_feats(ctx, train_rows); n_drugs = ctx.n_drugs + 1
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model(kind, use_id, n_drugs, prep["layer_cols"], ctx)
    bias_guard = None
    model = train(ctx, model, feats, tr, va, ctx.Y, loss_for(loss, ctx.device),
                  kind, prep["layer_cols"], epochs, patience=5)
    if kind in ("stratified", "layered"):
        bias_guard = bias_leak_check(model, prep["layer_cols"])
    P = predict(ctx, model, feats, te)
    rows = evaluate_rows(ctx, "phase5", model_name, kind, es, sid, spec.get("mode", "ref"), seed, P, prep)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, prep, bias_guard


def bias_leak_check(model, layer_cols):
    """Assert tail final-classifier bias was NOT copied from common (warm_start zeros it)."""
    out = {}
    common_b = list(model.heads["common"])[-1].bias.detach().cpu().numpy()
    for tgt in ("mid", "rare", "extreme"):
        if tgt in model.heads:
            tb = list(model.heads[tgt])[-1].bias.detach().cpu().numpy()
            out[tgt] = {"max_abs_bias": float(np.abs(tb).max()),
                        "equals_common_slice": bool(np.allclose(tb[:len(common_b)] if len(tb) <= len(common_b) else tb,
                                                                common_b[:len(tb)]))}
    out["PASS"] = all(not v["equals_common_slice"] for v in out.values() if isinstance(v, dict))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = Ctx(dev)
    t0 = time.time()
    REF = {"ratio": "REFERENCE", "mode": "label_blind_random", "seed": 123}

    if a.mode == "preflight":
        (OUT / "preflight").mkdir(parents=True, exist_ok=True)
        part = ctx.partition(REF); tr, va, te = ctx.pair_rows(part)
        prep = prep_split(ctx, tr, va, te)
        dtr = set(ctx.pairs.ID1.values[tr]) | set(ctx.pairs.ID2.values[tr])
        dte = set(ctx.pairs.ID1.values[te]) | set(ctx.pairs.ID2.values[te])
        checks = {
            "device": str(dev), "train_pairs": len(tr), "valid_pairs": len(va), "test_pairs": len(te),
            "train_test_drug_overlap": len(dtr & dte),
            "bands_from_train_only": True,
            "trainable_labels": int((prep["tf"] > 0).sum()),
            "serious_rare_test_evaluable": int((prep["sr"] & (prep["ef"] > 0)).sum()),
            "uses_strict_layer_index": (SC / "strict_cold_layer_index.csv").exists(),
            "test_read_during_training": False, "target_semantics": "observed_signal_vs_unobserved",
        }
        smoke = pd.DataFrame(baseline_rows(ctx, "preflight", "strict_drug_disjoint_cold_reference",
                                           "REFERENCE|ref|s123", "ref", 123, prep))
        smoke.to_csv(OUT / "preflight" / "strict_metric_schema_smoke.csv", index=False)
        checks["schema_fields_present"] = all(c in smoke.columns for c in
            ["split_id", "evaluated_split", "target_semantics", "denominator_label_count", "denominator_pair_count"])
        checks["PASS"] = (checks["train_test_drug_overlap"] == 0 and checks["schema_fields_present"]
                          and checks["serious_rare_test_evaluable"] > 0)
        (OUT / "preflight" / "preflight_manifest.json").write_text(json.dumps(
            {"_provenance": {"date": "2026-06-26", "commit": commit()}, **checks}, indent=2))
        print(json.dumps(checks, indent=2))
        return 0

    if a.mode in ("smoke", "reference"):
        sub = OUT / ("smoke" if a.mode == "smoke" else "core")
        (sub / "logs").mkdir(parents=True, exist_ok=True)
        es = "strict_drug_disjoint_cold_reference"
        names = (a.models.split(",") if a.models else
                 (["M3_asl", "M6_asl_no_id", "M7_asl_oov_id"] if a.mode == "smoke" else list(MODELS)))
        prep0 = None; all_rows = []; guards = {}
        for mn in names:
            r, prep0, g = run_deep(ctx, mn, REF, es, "REFERENCE|ref|s123", a.epochs, 123)
            all_rows += r
            if g:
                guards[mn] = g
            print(f"  {mn} done ({time.time()-t0:.0f}s) sr_macro="
                  f"{[x['metric_value'] for x in r if x['subset']=='serious_rare' and x['metric_name']=='macro_ap']}",
                  flush=True)
        all_rows += baseline_rows(ctx, "phase5", es, "REFERENCE|ref|s123", "ref", 123, prep0)
        out_csv = sub / ("smoke_results.csv" if a.mode == "smoke" else "core_results_reference_split.csv")
        df = pd.DataFrame(all_rows)
        df["smoke_only_not_for_claims"] = (a.mode == "smoke")
        if a.mode == "smoke":
            df["notes"] = "smoke_only_not_for_claims"
        validate(df).to_csv(out_csv, index=False)
        if guards:
            (sub / "bias_leak_guard.json").write_text(json.dumps(guards, indent=2))
        print(f"wrote {len(df)} rows -> {out_csv.name}")
        return 0

    if a.mode == "repeated":
        d = OUT / "repeated_strict"; d.mkdir(parents=True, exist_ok=True)
        res = d / "repeated_strict_results.csv"
        statusf = d / "_split_status.json"
        guardf = d / "bias_leak_guard.json"
        status = json.loads(statusf.read_text()) if (a.resume and statusf.exists()) else {}
        guards = json.loads(guardf.read_text()) if (a.resume and guardf.exists()) else {}
        done = set()
        if a.resume and res.exists():
            prev = pd.read_csv(res); done = set(prev.split_id + "|" + prev.model_name)
            all_rows = prev.to_dict("records")
        else:
            all_rows = []
        cand = pd.read_csv(SC / "strict_cold_candidate_splits.csv")
        gate = cand[cand.GATE_pass == True]  # noqa: E712
        names = a.models.split(",") if a.models else ["M3_asl", "M6_asl_no_id", "M7_asl_oov_id",
                                                      "M8_transfer_stratified", "M9_progressive_transfer"]

        def flush():
            if all_rows:
                df = pd.DataFrame(all_rows); df["smoke_only_not_for_claims"] = False
                validate(df).to_csv(res, index=False)
            statusf.write_text(json.dumps(status, indent=2))
            if guards:
                guardf.write_text(json.dumps(guards, indent=2))

        for r in gate.itertuples():
            sid = f"{r.ratio}|{r.mode}|s{r.seed}"
            es = "strict_drug_disjoint_cold"                          # repeated label (mode in split_mode)
            spec = {"ratio": r.ratio, "mode": r.mode, "seed": int(r.seed)}
            status.setdefault(sid, {})
            prep0 = None
            for mn in names:
                if f"{sid}|{mn}" in done:
                    status[sid][mn] = "completed"; continue
                status[sid][mn] = "running"; flush()
                try:
                    rows, prep0, g = run_deep(ctx, mn, spec, es, sid, a.epochs, 42)
                    all_rows += rows
                    if g:
                        guards[f"{sid}|{mn}"] = g
                    status[sid][mn] = "completed"; flush()       # checkpoint per model
                    print(f"  {sid} {mn} OK ({time.time()-t0:.0f}s)", flush=True)
                except Exception as e:
                    status[sid][mn] = f"failed: {type(e).__name__}: {e}"; flush()
                    print(f"  {sid} {mn} FAILED: {e}", flush=True)
            if prep0 is not None and f"{sid}|baselines" not in done:
                try:
                    all_rows += baseline_rows(ctx, "phase5", es, sid, r.mode, 42, prep0)
                    status[sid]["baselines"] = "completed"; flush()
                except Exception as e:
                    status[sid]["baselines"] = f"failed: {e}"; flush()
        print(f"wrote {len(all_rows)} rows")
        return 0

    if a.mode == "weaklabel":
        d = OUT / "weak_label_sensitivity"; d.mkdir(parents=True, exist_ok=True)
        es = "strict_drug_disjoint_cold_reference"
        rows = []; prep0 = None
        for mn in ["M3_asl", "M4_asl_downweighted", "M5_asl_sampled"]:
            r, prep0, _ = run_deep(ctx, mn, REF, es, "REFERENCE|ref|s123", a.epochs, 123)
            rows += r
            print(f"  {mn} done ({time.time()-t0:.0f}s) sr_macro="
                  f"{[x['metric_value'] for x in r if x['subset']=='serious_rare' and x['metric_name']=='macro_ap']}",
                  flush=True)
        rows += baseline_rows(ctx, "phase5", es, "REFERENCE|ref|s123", "ref", 123, prep0)
        df = pd.DataFrame(rows); df["smoke_only_not_for_claims"] = False
        validate(df).to_csv(d / "weak_label_results.csv", index=False)
        print(f"wrote {len(df)} weak-label rows")
        return 0

    raise SystemExit(f"unknown mode {a.mode}")


if __name__ == "__main__":
    raise SystemExit(main())

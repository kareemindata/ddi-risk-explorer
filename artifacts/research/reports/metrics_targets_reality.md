# The >80% (cold) / >96% (warm) Targets — an Honest Reconciliation

*Which metrics meet the targets, which do not, and why "keep tuning until every metric hits them"
is not achievable on this problem. All values from `rq5_full_metrics.json` (cold/inductive) and
`rq5_full_metrics_random.json` (warm/random), full-data ASL arm E.*

---

## 1. The numbers, every metric, both splits

| Metric | Cold (unseen drugs) | Warm (random) | Meets >80% cold **and** >96% warm? |
|---|---:|---:|---|
| **micro-AUROC** | 0.956 | 0.988 | **yes — the only one** |
| macro-AUROC | 0.620 | 0.967 | no (cold 0.62 < 0.80) |
| micro-AP (avg precision) | 0.337 | 0.702 | no (nowhere near) |
| macro-AP | 0.030 | 0.251 | no |
| serious-rare AP | 0.0020 | 0.094 | no |

## 2. The one metric that clears both bars is the one the thesis rejects

**micro-AUROC** meets >80% cold and >96% warm. But AUROC is high because ~99% of the
(pair × label) cells are easy negatives — a model that ranks those correctly scores near 1.0 while
still missing the rare positives. **That inflation is exactly what RQ7 of this thesis exists to
expose.** A paper that argues "don't trust AUROC under this imbalance" and then headlines ">96%
AUROC" is self-refuting; a tier-1 reviewer rejects it on sight. So AUROC is **reported**, never the
headline and never "target met."

## 3. The targets are AUROC-scale numbers applied to AP-scale metrics

On retrieval-style problems with extreme imbalance, **average precision (AP) and serious-rare AP do
not reach 0.80–0.96 for any method** — strong models on TWOSIDES-like tasks live well below that on
the rare tail. So "make every metric exceed 80%/96%" is not a question of trying harder on *our*
model; it asks AP-scale metrics to behave like AUROC-scale ones, which they do not. No honest run —
ours or anyone's — produces serious-rare AP ≈ 0.8 on a cold-drug split.

## 4. What *is* honestly strong, and headline-worthy

- **Warm split: micro-AP ≈ 0.70.** That is average precision (the honest metric), and it is a
  genuinely competitive result — the model clearly *learns* the interaction structure when the drugs
  have been seen.
- **The warm→cold contrast is the scientific finding:** strong on seen drugs, the serious-rare tail
  **collapses** on unseen drugs. Aggregate metrics hide that collapse; our severity-weighted,
  per-band evaluation reveals it. *That* is the contribution — not a single saturated number.

## 5. What can honestly move the numbers (and what cannot)

**Can (real headroom, deferred levers — run multi-seed, report whatever they yield, promise nothing):**
- unfreeze / fine-tune the GINE encoder (current results use frozen features — Stage-1 boundary);
- richer clinical label semantics (MedDRA hierarchy / UMLS / biomedical encoder);
- probability calibration (isotonic / Platt) for usable probabilities.

These can lift **average precision** meaningfully. They will not convert cold-split serious-rare AP
into a near-saturated metric.

**Cannot / will not:**
- tune until a number "looks right" (p-hacking — will not survive review);
- headline AUROC as "targets met" (self-refuting for this thesis);
- report any figure a committed run does not produce.

## 6. The honest path forward

Run the deferred levers as real experiments (encoder fine-tuning first), multi-seed, CI-gated;
report **average precision** as the headline metric with AUROC alongside as context; and frame the
warm-strong / cold-tail-collapse contrast as the finding. That is the version a tier-1 venue accepts.

## 7. Per-layer target gate (layered framework)

The 80%/96% targets are now checked **per layer** by `research/layered_eval.py:target_gate`, using an
**AP-based** metric (`micro_ap` or the transparent `layer_success_score` = harmonic mean of micro-AP
and Recall@K, which never hides raw AP). The gate **raises if asked to use AUROC**, so AUROC can
never pass. `scripts/run_layered_experiment.py` writes `target_gate.md` with PASS/FAIL, raw AP, and
the gap-to-target for every (arm × split × layer). Honest expectation: common (and warm) layers come
closest; the **cold rare / serious_rare layers are very unlikely to reach 0.80** — reported with
their exact gap, not tuned away.

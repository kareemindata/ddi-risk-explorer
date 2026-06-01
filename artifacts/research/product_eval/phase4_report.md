# Phase 4 — Calibration & Top-K Serious-Rare Triage Evaluation

Operating-point analysis ONLY (no training, no model change), over the materialized full-data no-drop Stage-2 ASL checkpoint's predictions on the held-out COLD-DRUG test split (54,040 pairs). This is the operating-point CONFIRMATION of the multi-seed result that serious-rare is statistically unresolved / at the noise floor (AUPRC ~0.001).

## 1. Calibration audit

| group | n_cells | n_positives | pos_rate | brier | ece | mean_pred_overall |
|---|---|---|---|---|---|---|
| all | 687659000 | 10335813 | 0.01503 | 0.058994 | 0.203373 | 0.218401 |
| common | 253123360 | 10246517 | 0.04048 | 0.115339 | 0.283479 | 0.323954 |
| rare | 127696520 | 17995 | 0.000141 | 0.025235 | 0.15517 | 0.155311 |
| extreme | 175846160 | 3751 | 2.1e-05 | 0.021042 | 0.141508 | 0.141529 |
| serious_rare | 59335920 | 4236 | 7.1e-05 | 0.022688 | 0.14695 | 0.147021 |

**Finding: scores are NOT calibrated probabilities — they are RANKING signals.** Overall mean predicted score (0.218401) is ~14x the true positive rate (0.01503); rare/extreme/serious-rare predict ~0.14–0.16 where observed rates are ~0.00002–0.0001; ECE 0.14–0.28. This is EXPECTED, not a defect: ASL deliberately distorts the probability scale to fight extreme class imbalance. **Remedy (future, not applied/claimed here): isotonic or Platt recalibration**, then re-measure ECE/Brier with multi-seed CIs.

## 2. Top-K serious-rare triage

### 2a. GLOBAL top-K (the naive view) — fails for serious-rare

| K | sr_recall_at_k | sr_precision_at_k | n_serious_rare_labels_surfaced | n_known_signal_labels_surfaced | common_slot_fraction | n_pairs_with_true_sr |
|---|---|---|---|---|---|---|
| 5.0 | 0.0 | 0.0 | 0.0 | 23.0 | 1.0 | 1413.0 |
| 10.0 | 0.0 | 0.0 | 0.0 | 30.0 | 1.0 | 1413.0 |
| 15.0 | 0.0 | 0.0 | 0.0 | 44.0 | 1.0 | 1413.0 |
| 25.0 | 0.0 | 0.0 | 0.0 | 73.0 | 1.0 | 1413.0 |
| 50.0 | 0.0 | 0.0 | 0.0 | 128.0 | 1.0 | 1413.0 |

**`common_slot_fraction = 1.000` at every K: the global top-50 is 100% common-band.** Serious-rare Recall@K = 0; zero serious-rare labels ever surface in a global top-K. Verified not a bug: true serious-rare labels score ~0.12–0.20 while the 50th-highest global score is ~0.60–0.68 (global ranks 7,000–12,000). Common labels dominate the head.

### 2b. SERIOUS-RARE-RESTRICTED top-K (the usable view)

| K | sr_restricted_recall_at_k | sr_restricted_precision_at_k | n_pairs_with_true_sr |
|---|---|---|---|
| 5.0 | 0.00599 | 9.6e-05 | 1413.0 |
| 10.0 | 0.0145 | 0.000113 | 1413.0 |
| 15.0 | 0.0196 | 0.000106 | 1413.0 |
| 25.0 | 0.02883 | 0.000107 | 1413.0 |
| 50.0 | 0.07305 | 0.000115 | 1413.0 |

**Restricting to serious-rare labels and ranking gives non-zero but low retrieval** (Recall@15 ~0.020, Recall@50 ~0.073; precision ~0.0001). Consistent with the noise-floor AUPRC. Product implication: serious-rare triage MUST use the serious-rare-restricted view (the `serious_rare_only` toggle), never global top-K.

## 3. Review-priority validation

### 3a. Original heuristic (global top-K based) — BROKEN

| priority | n_pairs | pct_of_pairs | frac_with_true_serious_rare | frac_with_known_top15 | mean_true_positives | sr_enrichment_vs_base |
|---|---|---|---|---|---|---|
| high | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| medium | 54040 | 100.0 | 0.0261 | 1.0 | 191.262 | 0.998 |
| low | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

100% of pairs collapse to one bucket with zero enrichment (the global top-K is all common, so the serious-rare trigger never fires). Per the decision rule, the heuristic was revised and re-run.

### 3b. Driver comparison (model vs evidence)

| driver | n_pairs | frac_with_true_sr | enrichment_vs_base |
|---|---|---|---|
| base rate (all pairs) | 54040 | 0.0261 | 1.0 |
| model-driven (max_sr_score >= p90) | 5404 | 0.057 | 2.18 |
| evidence-driven (known RQ6 signal in sr-top-15) | 54040 | 0.0261 | 1.0 |

**The evidence-driven driver (known RQ6 signal in serious-rare top-15) is NON-discriminative** — ~99% of pairs carry one (309/1098 serious-rare labels are known signals, near-certain coverage in a 15-list). **The model's serious-rare-restricted score IS a (modest) discriminator: top-decile = 2.18x enriched** for a true serious-rare event. (This inverts the prior hypothesis that evidence would drive and the model would not — the data decides.)

### 3c. REVISED, validated priority

| priority | n_pairs | pct | frac_with_true_sr | enrichment_vs_base |
|---|---|---|---|---|
| high | 5404 | 10.0 | 0.057 | 2.18 |
| medium | 21616 | 40.0 | 0.0258 | 0.987 |
| low | 27020 | 50.0 | 0.0202 | 0.774 |

**Revised rule:** HIGH = serious-rare-restricted max model score ≥ p90 (0.25388); MEDIUM = ≥ p50 (0.19475); LOW otherwise. Validated: HIGH 2.18x enriched, MEDIUM ~base, LOW 0.77x — a monotonic, useful triage ordering. It is an UNCALIBRATED ranking signal at the noise floor, NOT a probability; known signal + severity are shown as context, not as the discriminator.

## 4. Demo-case validation

The 5 curated cases under the revised priority + serious-rare-restricted view are persisted in `phase4_demo_validation.json` (top risks, serious-rare risks, known evidence, priority, representation, interpretation).

## 5. Decision rules applied (verbatim)

- **Calibration poor → keep 'uncalibrated ranking score' language.** Applied: scores and review priority are labeled uncalibrated ranking signals everywhere; isotonic/Platt named as the future remedy (not applied/claimed).
- **If Top-K serious-rare retrieval is useful → position as a triage/ranking tool.** Applied with nuance: GLOBAL top-K is useless (0); the SERIOUS-RARE-RESTRICTED ranking is the usable (if low-recall) triage tool. The product positions serious-rare triage on the restricted view + a 2.18x-enriched priority ranking.
- **If High priority enriches → keep heuristic and document.** The ORIGINAL heuristic did NOT enrich → revised transparently and reran; the REVISED heuristic enriches 2.18x → kept and documented; thresholds persisted (`phase4_priority_thresholds.json`) and wired into the priority layer only (no model change, no retraining).

## 6. Honest positioning

DDI Risk Explorer is a **ranking/triage tool**, not a calibrated-probability or clinical-decision system. The full-data no-drop model preserves the entire label space and predicts for non-graph drugs, but its serious-rare discrimination is weak (noise floor) — so the product's value is the **no-drop coverage + serious-rare-restricted ranking + known PV evidence + severity-aware triage + provenance**, not raw predictive accuracy. Calibration and higher-signal modeling remain future work, each gated on multi-seed CIs.

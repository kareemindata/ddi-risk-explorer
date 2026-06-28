# Phase 5 Gate Review — Deep training on the strict drug-disjoint cold benchmark

> Provenance: 2026-06-28 · branch `refactor/risk-stratified-progressive-transfer` · harness
> `scripts/phase5_strict_train.py` + `phase5_aggregate.py`. Repeated: 12/12 strict splits, 0 failures,
> 1,668 rows, schema-validated. bias-leak guard PASS (M8/M9). **No paper edit, no architecture change
> mid-run, no claims from the single reference split, no clinical overclaiming.**

## Verdict: PASS — honest, thesis-grade result. Phase 6 allowed.

## THE headline (method-negative, stated first)
**Risk-stratified progressive transfer (M9 — the project's named contribution) provides NO measurable
benefit over plain single-head ASL (M3) under honest strict drug-disjoint cold evaluation.** Paired
over 12 splits: M9−M3 serious-rare CI includes 0 (+0.00023 [−0.00059, +0.00104]); M9−M3 common CI
includes 0; M8 (Stage-3B)−M3 also unresolved. The architecture is **unsupported**.

## Secondary findings
- **Serious-rare is weak-but-real, NOT a pure noise floor — and absolutely tiny.** M3/M8/M9 beat the
  prevalence floor, train-only popularity AND realized-random with paired CI excluding 0 over 12
  splits (reliable above chance), **but mean macro-AP ≈ 0.003 (≈2× random), median ≈ 0.0007 (≈ floor),
  sr_labels_ap>0.05 ≈ 0** — a clinically-unusable ranking signal carried by a handful of labels.
- **Frequent signal (separate firewall):** deep models beat chance on common micro-AP (+0.28) and
  P@15 (+0.65) by large margins. **NOT a serious-rare result.**
- **ID-independent (clean cold generalization):** full-ID ≈ no-ID ≈ OOV-ID (M3−M6, M3−M7 CIs include
  0). Identity is not the source of cold performance.

## Claim gate (predeclared rule applied exactly)
2 beats floor: **allowed** · 3 beats popularity: **allowed** · 4 ASL vs floor: **allowed** ·
5 M8 vs M3: **UNRESOLVED** · 6 M9 serious-rare: **UNRESOLVED** · 7 M9 common/macro:
**UNRESOLVED/NOT-SUPPORTED** · 8 ID ablation: **allowed (no id exploitation)** ·
9 weak-label: see `weak_label_sensitivity/` · 10 noise-floor: **refuted (strong) / restated (weak)** ·
11–13 clinical detector / causal / calibrated probability: **FORBIDDEN**.

## Hardest-reviewer board (Phase-5 roles)

| reviewer | verdict | top rejection risk | Phase 6? | progressive transfer |
|---|:--:|---|:--:|:--:|
| Clinical pharmacologist | PASS | misreading ~0.003 AP as useful | yes | unsupported |
| Pharmacovigilance scientist | PASS | observed-signal ≠ Y\* must stay loud | yes | unsupported |
| Pharmacoepidemiologist | NEEDS WORK | single dataset/release; no temporal split | yes | unsupported |
| Biostatistician | PASS | mean carried by few labels (median≈floor) — disclosed | yes | unsupported |
| Long-tailed ML reviewer | PASS | tail signal tiny; method gives no lift | yes | **unsupported (key)** |
| Leakage auditor | PASS | strict-cold + ID-ablation clean | yes | n/a |
| Weak-supervision reviewer | PASS | unobserved-as-negative (5E sensitivity) | yes | n/a |
| Baseline reviewer | PASS | must cite realized-random, not just floor | yes | unsupported |
| GNN/representation reviewer | PASS | frozen GINE; graph not the source either | yes | unsupported |
| Paper-claims auditor | NEEDS WORK | paper still says old "cold"/scheme-mix (Phase 8) | yes | unsupported |

## Allowed (post-evidence) / forbidden
- **Allowed:** strict drug-disjoint benchmark implemented; deep models beat chance on serious-rare
  *weakly and reliably but at a clinically-unusable magnitude*; frequent-label signal strong; clean
  cold generalization (ID-independent). **The negative: progressive transfer gives no tail benefit.**
- **Forbidden:** clinical DDI detector · causal prediction · calibrated clinical probability ·
  "progressive transfer improves serious-rare" · reading the frequent number as a tail result.

## Top-10 remaining rejection risks after Phase 5
1. Single dataset/TWOSIDES release; no temporal/cross-dataset split. 2. Serious-rare signal tiny
(~0.003) and median ≈ floor. 3. M9 contribution unsupported — the paper's thesis must pivot to the
honest negative + benchmark. 4. Observed-signal O ≠ Y\* (not clinical). 5. 74% default-fallback
severity (F6). 6. 45% pairs withheld (strict coverage cost). 7. valid_freq full ledger (F5). 8. No
calibration yet (Phase 7). 9. Weak-label sensitivity limited to reference (5E). 10. Paper/figures
still legacy (Phase 8).

## Gate verdict
**PASS.** Phase 5 produced an honest, schema-clean, claim-gated result: a real strict-cold benchmark
on which **plain ASL extracts only a weak, clinically-unusable serious-rare signal, the proposed
risk-stratified progressive transfer adds nothing, and performance is identity-independent.** Phase 6
(calibration/triage + external evidence) is **allowed**; the paper thesis must be re-centered on the
benchmark + the honest negative (Phase 8), never on a tail-superiority claim.

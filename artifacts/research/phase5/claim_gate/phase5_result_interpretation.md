# Phase 5 Result Interpretation / Claim Gate (5G)
> Provenance 2026-06-26 · repeated strict-cold over 12 splits · script phase5_aggregate.py.

Predeclared rule applied exactly (`phase5_claim_audit.csv`): a serious-rare claim is allowed iff the
paired CI (model - no_skill_floor) AND (model - train_only_popularity) excludes 0 across the strict
splits. M9 serious-rare and common are gated on separate rows.

## Headline (honest) — lead with the method-negative

1. **Risk-stratified progressive transfer (M9 — the project's named contribution) provides NO
   measurable benefit over plain single-head ASL (M3) under honest strict drug-disjoint cold
   evaluation.** M9 vs M3 serious-rare CI includes 0 (includes_0_UNRESOLVED);
   M9 vs M3 common CI includes 0 (includes_0_UNRESOLVED); M8 (Stage-3B) vs
   M3 also unresolved. The architecture is not supported. (M9 > M8 by a hair is irrelevant — neither
   beats M3.)
2. **Serious-rare is weak-but-real, NOT a pure noise floor — and absolutely tiny.** M3/M8/M9 beat the
   prevalence floor, train-only popularity AND realized-random with paired CI excluding 0 over 12
   splits — so reliable above chance — **but the magnitude is ~0.003 macro-AP (≈2× random),
   sr_labels_ap>0.05 ≈ 0: a clinically-unusable ranking signal, not a solved problem.**
3. **Frequent signal (reported SEPARATELY — do not associate with serious-rare):** deep models beat
   chance on common/micro and P@15 by large margins (repeated_strict_summary.csv). This is NOT a
   serious-rare result.
4. **ID ablation:** allowed (full~=no-ID~=OOV: no id exploitation) — full-ID ≈ no-ID ≈ OOV-ID; identity is not the source of cold
   performance (clean cold generalization).

## Allowed / forbidden (post-evidence)
- claim 1 (strict drug-disjoint benchmark implemented): **PREDECLARED_allowed**
- claim 2 (deep model beats no-skill floor on serious-rare): **allowed**
- claim 3 (deep model beats train-only popularity on serious-rare): **allowed**
- claim 4 (ASL improves serious-rare under strict cold): **allowed**
- claim 5 (Stage-3B transfer improves serious-rare under strict cold): **UNRESOLVED**
- claim 6 (Risk-Stratified Progressive Transfer improves SERIOUS-RARE u): **UNRESOLVED (M9 serious-rare CI includes 0)**
- claim 7 (Risk-Stratified Progressive Transfer improves COMMON/MACRO u): **UNRESOLVED/NOT-SUPPORTED (M9 common CI includes 0 or negative)**
- claim 8 (no-ID/OOV-ID supports genuine cold generalization): **allowed (full~=no-ID~=OOV: no id exploitation)**
- claim 9 (weak-label sensitivity changes conclusions): **PENDING_results**
- claim 10 (current models remain at serious-rare noise floor under stri): **REFUTED (strong form) / RESTATED (weak form): M3/M8/M9 reliably beat floor, popularity AND realized-random on serious-rare (CI excludes 0) so it is NOT a pure noise floor; but the signal is absolutely tiny (~0.003 AP, sr_labels_ap>0.05 ~ 0) and progressive transfer does not improve it**
- claim 11 (clinical DDI detector): **FORBIDDEN**
- claim 12 (causal adverse-event prediction): **FORBIDDEN**
- claim 13 (calibrated clinical probability): **FORBIDDEN**

## Failure-aware note
Splits failed: NONE (complete-case == full-case).

Forbidden throughout: clinical detector, causal prediction, true negatives, probability of adverse event.

# Phase 5.5M Gate Review — Molecular/Bond-Aware Knowledge Transfer Rescue

> Provenance 2026-06-28 · branch refactor/risk-stratified-progressive-transfer · harness
> `scripts/phase5_5m_*.py`. Strict drug-disjoint cold primary; fresh dev (seeds 7/77/777) + final
> holdout (2024/4096/8192), final run once. **No paper edit, no Phase 6, M9 negative kept visible,
> no clinical/causal/new-bond claims.**

## Verdict: PASS (gate) · Original molecular-transfer claim: C — UNSUPPORTED by current implementation

## Direction corrected
M9 tested FREQUENCY-layer transfer (unsupported, and hurts common micro -0.063). This phase tested
**MOLECULAR/bond-aware** transfer with explicit chemistry (RDKit: 1,499 small molecules; Morgan/MACCS/
descriptors/functional groups; Tanimoto pair features) and molecular-anchor transfer, under the same
strict benchmark on FRESH held-out splits.

## Result (honest, held-out)
- **MB2 (molecular-ANCHOR transfer — the real test) adds EXACTLY nothing over MB1** (gate learned ~0).
  Structure-grounded *transfer* does not work.
- **MB1 (explicit molecular features) does NOT beat ASL on the final holdout** (MB1-M3 serious-rare
  -0.0005, CI includes 0, mean negative). The small +0.00018 DEV bump **did not replicate** -> noise;
  the dev/final protocol caught it (a methodological success).
- Neither beats the failed M9; all of M3/MB1/MB2/M9 sit in the same serious-rare band.

## The scientific conclusion (both negatives together)
**The serious-rare bottleneck under strict drug-disjoint cold is label SPARSITY (information ceiling:
~1-2 train positives per serious-rare label; ~7-8/478 rankable), NOT the transfer mechanism or the
feature set.** Neither frequency (M9) nor molecular (MB1/MB2) knowledge transfer rescues it. Plain ASL
(already GINE-aware) is as good as anything tried. This is NOT project failure — it is a precise,
honest scoping.

## Hardest-reviewer board (Phase-5.5M roles)
| reviewer | verdict | top rejection risk | Phase 6? | molecular transfer |
|---|:--:|---|:--:|:--:|
| Clinical pharmacologist | PASS | reading any tiny number as useful | yes | unsupported |
| Pharmacovigilance scientist | PASS | malignancy 41% indication-confounded | yes | unsupported |
| Pharmacoepidemiologist | NEEDS WORK | single dataset; no mechanistic features | yes | unsupported |
| Biostatistician | PASS | dev n=3 low power — but final confirms negative | yes | unsupported |
| Long-tailed ML reviewer | PASS | sparsity ceiling, not method | yes | unsupported |
| Leakage auditor | PASS | dev/final clean; no test tuning | yes | n/a |
| Weak-supervision reviewer | PASS | — | yes | n/a |
| Baseline reviewer | PASS | MB vs ASL/M9 on same splits — clean | yes | unsupported |
| GNN/representation reviewer | PASS | GINE already an input; MB1~ASL | yes | unsupported |
| Paper-claims auditor | NEEDS WORK | paper must NOT center on transfer | yes | unsupported |

## Can the paper center on molecular knowledge transfer?
**No.** Both frequency (M9) and molecular (MB1/MB2) transfer are unsupported under honest strict cold.
The paper centers on: the **strict drug-disjoint no-drop benchmark**, the **honest negatives** (a tail
information ceiling robust to transfer mechanism, feature set, loss, and drug identity), and the
**audit/triage framework** — never a tail-superiority or molecular-rescue claim.

## Top-10 remaining rejection risks
1. Single dataset/release. 2. No mechanistic (CYP/transporter/target) features. 3. malignancy 41%
confounded. 4. dev n=3 low power (final confirms). 5. serious-rare ~1-2 pos/label (intrinsic ceiling).
6. 45% pairs withheld (strict cost). 7. severity keyword map (F6). 8. No calibration (Phase 7).
9. FDC ingredient graphs not wired. 10. Paper/figures still legacy (Phase 8).

## Gate verdict
**PASS.** MB1 + MB2 honestly attempted on fresh held-out splits; molecular-transfer claim = **C
(unsupported by current implementation)** by the predeclared rule; M9 negative preserved; no
overclaiming. **Phase 6 (calibration/triage + external evidence) is allowed.** The paper centers on
the benchmark + the honest negatives, not molecular transfer.

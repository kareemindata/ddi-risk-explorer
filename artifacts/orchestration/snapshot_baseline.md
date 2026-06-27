# Baseline Snapshot — drift guard (Phase 0)

> **Provenance.** Date: 2026-06-26 · Branch: `refactor/risk-stratified-progressive-transfer`
> · Parent commit: `b26c8ad` · Author: hand-authored this session. · Purpose: freeze the current
> headline numbers + paper claims BEFORE any refactor, so later drift is detectable.
> **All numbers below are transcribed from already-committed artifacts and are TO BE RE-VERIFIED**
> by the Evaluation (Squad 12) and Statistical Rigor (Squad 16) squads — not trusted blindly.

## Dataset (as reported)
- TWOSIDES: **211,989** unique drug pairs × **12,725** reachable side-effect labels; **1,916** drugs
  (**1,499** graph-encodable + **417** non-graph). Train positives total **24,769,202**.
  Source: `data/twosides_clean.csv`, `rq5_full_*`, `label_layer_summary.json`.
- Cold-drug inductive split: **train 119,810 / valid 38,139 / test 54,040** pairs (15% drugs held out).

## Layer strata — 4-stratum scheme (`label_layer_summary.json`)
| stratum | #labels | % of train positives | freq range | #serious | trainable |
|---|---:|---:|---|---:|---:|
| common | 4,684 | 98.873% | 200–93,230 | 920 | 4,684 |
| mid | 1,967 | 0.848% | 50–199 | 376 | 1,967 |
| rare | 4,879 | 0.226% | 0–49 | 0 | 4,519 |
| serious_rare | 1,195 | 0.053% | 0–49 | 1,195 | 1,098 |

> Conflicts with the 5-band scheme in `research/config.py` (common/mid/rare 10–50/extreme/absent).
> See Finding F1 (`master_review.md` §6). **Not reconciled here.**

## Full-data arms A–H, cold single-seed (`rq5_full_metrics.json`, via paper §VI-A)
- A threshold-delete (≥200, BCE): macro-AP 0.0714 over **4,684** labels, **0 serious-rare evaluated**
  (serious-rare AP = NaN), `missed_serious_rate` 0.967.
- E hybrid + **ASL**: serious-rare AP **0.00203**, rare AP 0.00390 (≈3.4× the BCE hybrid 0.00060).
- Full-data arms evaluate **10,773** labels incl. **771** serious-rare.

## Stage-3 stratified, cold single-seed (`rq5_stage3{a,b,c}_metrics.json`)
- 3A from-scratch: serious-rare 0.00038 (under-signaled).
- 3B transfer-init: serious-rare 0.00166; strongest aggregate.
- 3C + lexical semantics: serious-rare 0.00036 (net-harmful).

## Multi-seed central result (5 seeds) — `rq5_multiseed_pairwise.csv` (Δ = 3B − ASL, 95% CI)
| metric | ASL | 3B | Δ | ±CI | verdict |
|---|---:|---:|---:|---:|---|
| common | 0.0656 | 0.0709 | +0.0053 | 0.0046 | 3B (excl 0) |
| mid | 0.0025 | 0.0033 | +0.0008 | 0.0011 | unresolved |
| rare | 0.0014 | 0.0020 | +0.0006 | 0.0015 | unresolved |
| extreme | 0.0008 | 0.0011 | +0.0003 | 0.0004 | unresolved |
| **serious_rare** | 0.0008 | 0.0015 | **+0.0007** | 0.0013 | **UNRESOLVED** |
| macro | 0.0294 | 0.0320 | +0.0026 | 0.0022 | 3B (excl 0) |
| micro | 0.3249 | 0.3105 | −0.0144 | 0.0232 | unresolved (leans ASL) |
| recall@15 | 0.1430 | 0.1435 | +0.0005 | 0.0009 | unresolved |
| precision@15 | 0.6724 | 0.6748 | +0.0023 | 0.0013 | 3B (excl 0) |

**Current honest central claim:** serious-rare clinical-tail superiority between ASL and 3B is
**statistically unresolved** (paired CI includes 0; seed winners flip).

## Matched-protocol benchmark (`benchmark_protocol_result.md`, `approach_sota_result.*`)
- Ours (full-data ASL, re-scored under field protocol): macro-AUROC **0.900** / macro-AUPRC **0.908**
  on top-964 frequent labels, balanced 1:1, transductive (± ~0.000 over 5 neg-sampling seeds).
- Decagon (published): 0.872 / 0.832. Tensor-factorization SOTA (published): ≈0.98 / ≈0.97.
- Focused/fine-tuned variants: up to ~0.908/0.914; gap to ~0.97 persists.

## Published companion paper (FROZEN, out of scope) — `paper/README.md`
- Warm: 96.39 / 99.69 / 93.20; Cold: 64.14 / 84.14 / 46.69; majority baseline 31.72%.
  IEEE Xplore document **11428029** ("Edge-Aware GNN for DDI Typing…", Elsersy/Waly/Sherif).

## Long-tail manuscript current claims (the one under revision)
- Title in markdown: **"Keep the Fatal Few"** (`paper_ieee_dont_drop_the_tail.md` → `paper_ieee.pdf`,
  7 figures). Parallel LaTeX: `paper/ddi_tail_paper.tex` ("Don't Drop the Tail"). Divergence = F2.
- Verifier: `scripts/verify_project.py` reported 46/46 checks passing (to be re-run by Squad 17).

> **Drift rule:** any later change to these numbers must be explained by a named artifact diff,
> not silently. Squads 12 & 16 own re-verification.

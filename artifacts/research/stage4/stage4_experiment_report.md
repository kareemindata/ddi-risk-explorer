# Stage 4 Controlled Modeling Experiment — Recovered vs Current Representation

4 arms × 5 seeds (42/123/456/789/1000). The ONLY variable between arms is the drug
graph-embedding npz (current `rq5_drug_graph_emb.npz` vs recovered
`rq5_drug_graph_emb_recovered.npz`; +32 graph drugs). Architecture, ASL settings, 3B
transfer schedule, cold-drug split, label bands, unified eval — identical; the
`is_multicomponent` flag was deliberately NOT wired into the model (it would change
in_dim and confound the representation-only comparison). Pre-registered as a SMALL-effect
test (only 32 drugs change; serious-rare reachability +2).

## 1. Run-level sanity
- **All 20 model×seed runs completed** (`stage4_exp_sanity.json`, clean=True, flags=none).
- No NaN/inf (0 non-finite probs across all runs); no loss explosion; predictions
  non-degenerate (min prob_std 0.105 → no all-positive/all-negative behavior).
- No split drift; no label-band drift; all 20 per-label AP files present.
- **Graph-drug counts confirmed: current 1499, recovered 1531 (+32).**

## 2. Table 1 — Multi-seed summary (mean ± 95% CI)

| Model | Repr | Arch | Common | Mid | Rare | Extreme | Serious-Rare | Macro | Micro | Recall@15 | Precision@15 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | current | ASL | 0.0656±0.0053 | 0.0025±0.0005 | 0.0014±0.0004 | 0.0008±0.0002 | 0.0008±0.0002 | 0.0294±0.0023 | 0.3249±0.0181 | 0.1430±0.0009 | 0.6724±0.0015 |
| A2 | recovered | ASL | 0.0663±0.0049 | 0.0029±0.0010 | 0.0016±0.0007 | 0.0009±0.0004 | 0.0010±0.0007 | 0.0298±0.0021 | 0.3258±0.0175 | 0.1431±0.0009 | 0.6726±0.0016 |
| A3 | current | 3B | 0.0709±0.0053 | 0.0033±0.0010 | 0.0020±0.0014 | 0.0011±0.0004 | 0.0015±0.0012 | 0.0320±0.0021 | 0.3105±0.0265 | 0.1435±0.0002 | 0.6748±0.0006 |
| A4 | recovered | 3B | 0.0702±0.0054 | 0.0032±0.0011 | 0.0019±0.0009 | 0.0010±0.0003 | 0.0013±0.0007 | 0.0317±0.0023 | 0.3192±0.0148 | 0.1436±0.0003 | 0.6750±0.0006 |

(A1/A3 reproduce the committed multi-seed ASL/3B numbers exactly — protocol consistency confirmed.)

## 3. Table 2 — Paired representation deltas

**A2 − A1 (ASL: recovered − current)**

| Metric | Δ mean | CI half | Winner | Interpretation |
|---|---|---|---|---|
| common | +0.0007 | 0.0010 | unresolved | CI overlaps 0 (null) |
| mid | +0.0003 | 0.0006 | unresolved | null |
| rare | +0.0002 | 0.0006 | unresolved | null |
| extreme | +0.0001 | 0.0003 | unresolved | null |
| serious_rare | +0.0002 | 0.0006 | unresolved | null |
| macro | +0.0004 | 0.0005 | unresolved | null |
| micro | +0.0008 | 0.0047 | unresolved | null |
| recall@15 | +0.0001 | 0.0001 | recovered | CI excludes 0 (trivially small, non-tail) |
| precision@15 | +0.0002 | 0.0002 | unresolved | null |

**A4 − A3 (3B: recovered − current)**

| Metric | Δ mean | CI half | Winner | Interpretation |
|---|---|---|---|---|
| common | −0.0007 | 0.0022 | unresolved | null |
| mid | −0.0001 | 0.0003 | unresolved | null |
| rare | −0.0001 | 0.0005 | unresolved | null |
| extreme | −0.0001 | 0.0006 | unresolved | null |
| serious_rare | −0.0002 | 0.0006 | unresolved | null |
| macro | −0.0004 | 0.0011 | unresolved | null |
| micro | +0.0086 | 0.0182 | unresolved | null |
| recall@15 | +0.0001 | 0.0002 | unresolved | null |
| precision@15 | +0.0003 | 0.0003 | unresolved | null |

**Every tail metric (serious-rare / rare / extreme) paired CI overlaps zero for BOTH
ASL and 3B.** The only CI-excludes-0 result is ASL Recall@15 (+0.0001) — trivially small
and not a clinical-tail metric.

## 4. Table 4 — AP threshold counts (mean AP across seeds)

| Arm | group | n | AP>0.001 | AP>0.005 | AP>0.01 | AP>0.05 |
|---|---|---|---|---|---|---|
| A1 current ASL | rare | 2363 | 594 | 88 | 30 | 2 |
| A2 recovered ASL | rare | 2363 | **641** | **126** | **45** | **4** |
| A1 current ASL | extreme | 3254 | 187 | 40 | 22 | 0 |
| A2 recovered ASL | extreme | 3254 | **225** | **50** | **30** | **1** |
| A1 current ASL | serious_rare | 1098 | 138 | 15 | 7 | 0 |
| A2 recovered ASL | serious_rare | 1098 | **154** | **26** | **13** | **1** |
| A3 current 3B | rare | 2363 | 616 | 154 | 83 | 11 |
| A4 recovered 3B | rare | 2363 | 645 | 148 | 73 | 9 |
| A3 current 3B | extreme | 3254 | 145 | 34 | 22 | 7 |
| A4 recovered 3B | extreme | 3254 | 153 | 34 | 22 | 5 |
| A3 current 3B | serious_rare | 1098 | 132 | 29 | 16 | 4 |
| A4 recovered 3B | serious_rare | 1098 | 142 | 29 | 16 | 2 |

Note: under **ASL**, the recovered representation moves *more* individual tail labels above
every AP threshold (rare/extreme/serious-rare, all four cutoffs). Under **3B** the counts are
mixed (slightly up at AP>0.001, flat/slightly down at higher cutoffs). This is a
hypothesis-generating signal, not a claim — see decision.

## 5. Final decision (pre-registered rule applied verbatim)

**Decision rule:** adopt recovered representations only if they improve rare/extreme/
serious-rare *within paired multi-seed CIs* without degrading common or micro.

- **Tail (serious-rare/rare/extreme): paired CIs overlap zero for BOTH ASL and 3B → the
  improvement is NOT established within CIs.** → **STATISTICALLY UNRESOLVED / NULL.**
- Common and micro are NOT significantly degraded (all CIs overlap zero), so there is no
  evidence of harm either.
- **Per the rule: do NOT adopt the recovered representation as the default**, and do NOT
  claim a predictive-performance improvement. **Stage 4 stands as a representation-quality
  audit**, not a modeling win.

**Honest nuance (not a claim):** the ASL arm shows *consistently positive* tail point
estimates (serious-rare +0.0002, rare +0.0002) AND a consistent rise in the count of tail
labels above usable AP thresholds (Table 4) — directionally favorable but well within
seed noise at n=5. The 3B arm shows no such direction (tail point estimates slightly
negative). This is exactly the pre-registered outcome: with only 32 changed drugs the
test is **underpowered** to resolve an effect this small. A larger seed budget or a
representation change touching more drugs would be needed to test the ASL-tail direction
properly. No clinical-tail win is claimed.

**Summary:** recovered representation = a clean, no-drop **data-quality improvement** with
**no seed-stable predictive effect** at this scale. Keep current representation as default;
keep the recovered npz as an audited, reproducible asset for a future higher-powered test.

## 6. Final Stage 4 experiment conclusion

> Recovered representations were tested in a controlled 4-arm × 5-seed experiment where
> the only variable was the graph-embedding tensor. Although ASL showed small favorable
> point-estimate and AP-threshold-count movement in rare and serious-rare labels, paired
> multi-seed confidence intervals overlapped zero. Therefore, recovered representations
> are not adopted as the default predictive representation. Stage 4 improves
> representation integrity and auditability, but does not establish a seed-stable
> predictive gain under the current frozen-feature/head-level setting.

> Because only 32 drugs changed and serious-rare reachability increased by only +2, the
> experiment was intentionally framed as a small-effect test. The null result is
> consistent with the bounded exposure of the recovered representations.

### Five distinctions (kept separate)

| # | Distinction | Status |
|---|---|---|
| 1 | **Representation-quality win** | YES — 5 genuine single graphs + 27 component-graph products recovered with provenance, no fake graphs, no-drop; a real integrity/auditability improvement. |
| 2 | **Predictive-performance** | NULL — tail paired CIs overlap zero for both ASL and 3B; no seed-stable gain established. |
| 3 | **ASL directional signal** | Present but NOT significant — consistently positive tail point estimates + more tail labels above AP thresholds under recovered-ASL; hypothesis-generating only, CI-unresolved. |
| 4 | **Clinical-tail win** | NONE claimed — serious-rare/rare/extreme not improved within CIs; no clinical-tail superiority asserted. |
| 5 | **Default adoption** | NO — current representation remains the default; recovered npz retained as an audited asset for a future higher-powered test. |

# Paper Tables (rendered from committed multi-seed artifacts)

## Table 1 — Multi-seed summary (mean ± 95% CI, 5 seeds)

| Model | Seeds | common | mid | rare | extreme | serious_rare_ap | macro_ap | micro_ap | recall_at_k | precision_at_k |
|---|---|---|---|---|---|---|---|---|---|---|
| ASL_single_head | 5 | 0.0656±0.0053 | 0.0025±0.0005 | 0.0014±0.0004 | 0.0008±0.0002 | 0.0008±0.0002 | 0.0294±0.0023 | 0.3249±0.0181 | 0.1430±0.0009 | 0.6724±0.0015 |
| 3B_transfer | 5 | 0.0709±0.0053 | 0.0033±0.0010 | 0.0020±0.0014 | 0.0011±0.0004 | 0.0015±0.0012 | 0.0320±0.0021 | 0.3105±0.0265 | 0.1435±0.0002 | 0.6748±0.0006 |

## Table 2 — Paired difference (3B − ASL), 95% CI

| Metric | ASL_mean | 3B_mean | Delta_mean | Delta_CI_halfwidth | Winner | Interpretation |
|---|---|---|---|---|---|---|
| common | 0.0656 | 0.0709 | 0.0053 | 0.0046 | 3B | 3B better (CI excludes 0) |
| mid | 0.0025 | 0.0033 | 0.0008 | 0.0011 | unresolved | CIs overlap 0 (not significant) |
| rare | 0.0014 | 0.002 | 0.0006 | 0.0015 | unresolved | CIs overlap 0 (not significant) |
| extreme | 0.0008 | 0.0011 | 0.0003 | 0.0004 | unresolved | CIs overlap 0 (not significant) |
| serious_rare_ap | 0.0008 | 0.0015 | 0.0007 | 0.0013 | unresolved | CIs overlap 0 (not significant) |
| macro_ap | 0.0294 | 0.032 | 0.0026 | 0.0022 | 3B | 3B better (CI excludes 0) |
| micro_ap | 0.3249 | 0.3105 | -0.0144 | 0.0232 | unresolved | CIs overlap 0 (not significant) |
| recall_at_k | 0.143 | 0.1435 | 0.0005 | 0.0009 | unresolved | CIs overlap 0 (not significant) |
| precision_at_k | 0.6724 | 0.6748 | 0.0023 | 0.0013 | 3B | 3B better (CI excludes 0) |

## Table 3 — Seed stability (mean / std / min / max)

| Model | Metric | Mean | Std | Min | Max | Notes |
|---|---|---|---|---|---|---|
| ASL_single_head | common | 0.0656 | 0.0043 | 0.0587 | 0.0687 |  |
| ASL_single_head | mid | 0.0025 | 0.0004 | 0.002 | 0.0031 |  |
| ASL_single_head | rare | 0.0014 | 0.0003 | 0.001 | 0.0018 | tail (sparse, fragile) |
| ASL_single_head | extreme | 0.0008 | 0.0002 | 0.0005 | 0.001 | tail (sparse, fragile) |
| ASL_single_head | serious_rare_ap | 0.0008 | 0.0002 | 0.0006 | 0.001 | tail (sparse, fragile) |
| ASL_single_head | macro_ap | 0.0294 | 0.0019 | 0.0263 | 0.0308 |  |
| ASL_single_head | micro_ap | 0.3249 | 0.0146 | 0.3075 | 0.3372 |  |
| ASL_single_head | recall_at_k | 0.143 | 0.0007 | 0.1419 | 0.1437 |  |
| ASL_single_head | precision_at_k | 0.6724 | 0.0012 | 0.6713 | 0.6738 |  |
| 3B_transfer | common | 0.0709 | 0.0042 | 0.0652 | 0.076 |  |
| 3B_transfer | mid | 0.0033 | 0.0008 | 0.0024 | 0.0043 |  |
| 3B_transfer | rare | 0.002 | 0.0011 | 0.0011 | 0.0037 | tail (sparse, fragile) |
| 3B_transfer | extreme | 0.0011 | 0.0004 | 0.0008 | 0.0017 | tail (sparse, fragile) |
| 3B_transfer | serious_rare_ap | 0.0015 | 0.001 | 0.0007 | 0.0031 | tail (sparse, fragile) |
| 3B_transfer | macro_ap | 0.032 | 0.0017 | 0.03 | 0.034 |  |
| 3B_transfer | micro_ap | 0.3105 | 0.0213 | 0.2833 | 0.3411 |  |
| 3B_transfer | recall_at_k | 0.1435 | 0.0002 | 0.1433 | 0.1437 |  |
| 3B_transfer | precision_at_k | 0.6748 | 0.0005 | 0.6743 | 0.6756 |  |

*Serious-rare/rare/extreme paired CIs include 0 → clinical-tail superiority statistically unresolved. 3B significant only on common + Precision@15 (macro marginal).*

# Repeated Strict-Cold Results (Phase 5D)
> Provenance 2026-06-26 · repeated strict-cold over 12 splits · script phase5_aggregate.py.

## Serious-rare macro-AP (mean +/- 95% CI over splits)
| model | mean | 95% CI |
|---|---:|---|
| M3_asl | 0.00294 | [0.00216, 0.00372] |
| M6_asl_no_id | 0.00428 | [0.00092, 0.00764] |
| M7_asl_oov_id | 0.00312 | [0.00147, 0.00477] |
| M8_transfer_stratified | 0.00265 | [0.00220, 0.00311] |
| M9_progressive_transfer | 0.00317 | [0.00237, 0.00397] |
| M0_random | 0.00159 | [0.00132, 0.00186] |
| M2_train_only_popularity | 0.00035 | [0.00030, 0.00040] |

## Common micro-AP (mean +/- 95% CI)
| model | mean | 95% CI |
|---|---:|---|
| M3_asl | 0.32274 | [0.31698, 0.32850] |
| M6_asl_no_id | 0.31857 | [0.30903, 0.32811] |
| M7_asl_oov_id | 0.32226 | [0.31699, 0.32753] |
| M8_transfer_stratified | 0.25964 | [0.24731, 0.27198] |
| M9_progressive_transfer | 0.25935 | [0.24703, 0.27166] |
| M0_random | 0.04163 | [0.03781, 0.04546] |
| M2_train_only_popularity | 0.04166 | [0.03786, 0.04547] |

## Key paired verdicts (predeclared rule: CI excludes 0)
- M3_asl - no_skill_floor [serious_rare/macro_ap]: delta=+0.00259 [+0.00182,+0.00336] -> **excludes_0_positive**
- M3_asl - train_only_popularity [serious_rare/macro_ap]: delta=+0.00259 [+0.00182,+0.00336] -> **excludes_0_positive**
- M3_asl - realized_random [serious_rare/macro_ap]: delta=+0.00135 [+0.00053,+0.00217] -> **excludes_0_positive**
- M3_asl - no_skill_floor [common/macro_ap]: delta=+0.00851 [+0.00538,+0.01164] -> **excludes_0_positive**
- M6_asl_no_id - no_skill_floor [serious_rare/macro_ap]: delta=+0.00393 [+0.00056,+0.00730] -> **excludes_0_positive**
- M6_asl_no_id - train_only_popularity [serious_rare/macro_ap]: delta=+0.00393 [+0.00056,+0.00730] -> **excludes_0_positive**
- M6_asl_no_id - realized_random [serious_rare/macro_ap]: delta=+0.00269 [-0.00078,+0.00616] -> **includes_0_UNRESOLVED**
- M6_asl_no_id - no_skill_floor [common/macro_ap]: delta=+0.00865 [+0.00379,+0.01351] -> **excludes_0_positive**
- M7_asl_oov_id - no_skill_floor [serious_rare/macro_ap]: delta=+0.00277 [+0.00112,+0.00442] -> **excludes_0_positive**
- M7_asl_oov_id - train_only_popularity [serious_rare/macro_ap]: delta=+0.00277 [+0.00112,+0.00442] -> **excludes_0_positive**
- M7_asl_oov_id - realized_random [serious_rare/macro_ap]: delta=+0.00153 [-0.00017,+0.00324] -> **includes_0_UNRESOLVED**
- M7_asl_oov_id - no_skill_floor [common/macro_ap]: delta=+0.00665 [+0.00316,+0.01015] -> **excludes_0_positive**
- M8_transfer_stratified - no_skill_floor [serious_rare/macro_ap]: delta=+0.00230 [+0.00186,+0.00274] -> **excludes_0_positive**
- M8_transfer_stratified - train_only_popularity [serious_rare/macro_ap]: delta=+0.00230 [+0.00186,+0.00274] -> **excludes_0_positive**
- M8_transfer_stratified - realized_random [serious_rare/macro_ap]: delta=+0.00106 [+0.00054,+0.00158] -> **excludes_0_positive**
- M8_transfer_stratified - no_skill_floor [common/macro_ap]: delta=+0.01019 [+0.00673,+0.01365] -> **excludes_0_positive**
- M9_progressive_transfer - no_skill_floor [serious_rare/macro_ap]: delta=+0.00282 [+0.00204,+0.00360] -> **excludes_0_positive**
- M9_progressive_transfer - train_only_popularity [serious_rare/macro_ap]: delta=+0.00282 [+0.00204,+0.00360] -> **excludes_0_positive**
- M9_progressive_transfer - realized_random [serious_rare/macro_ap]: delta=+0.00158 [+0.00071,+0.00245] -> **excludes_0_positive**
- M9_progressive_transfer - no_skill_floor [common/macro_ap]: delta=+0.01050 [+0.00678,+0.01422] -> **excludes_0_positive**
- M9_progressive_transfer - M3_asl [serious_rare/macro_ap]: delta=+0.00023 [-0.00059,+0.00104] -> **includes_0_UNRESOLVED**
- M9_progressive_transfer - M8_transfer_stratified [serious_rare/macro_ap]: delta=+0.00052 [+0.00009,+0.00094] -> **excludes_0_positive**
- M8_transfer_stratified - M3_asl [serious_rare/macro_ap]: delta=-0.00029 [-0.00099,+0.00041] -> **includes_0_UNRESOLVED**
- M9_progressive_transfer - M3_asl [serious_rare/micro_ap]: delta=+0.00001 [-0.00007,+0.00010] -> **includes_0_UNRESOLVED**
- M9_progressive_transfer - M3_asl [common/macro_ap]: delta=+0.00199 [-0.00213,+0.00611] -> **includes_0_UNRESOLVED**
- M9_progressive_transfer - M8_transfer_stratified [common/macro_ap]: delta=+0.00031 [-0.00056,+0.00117] -> **includes_0_UNRESOLVED**
- M8_transfer_stratified - M3_asl [common/macro_ap]: delta=+0.00168 [-0.00206,+0.00543] -> **includes_0_UNRESOLVED**
- M9_progressive_transfer - M3_asl [common/micro_ap]: delta=-0.06339 [-0.07190,-0.05489] -> **excludes_0_negative**
- M3_asl - M6_asl_no_id [serious_rare/macro_ap]: delta=-0.00134 [-0.00431,+0.00163] -> **includes_0_UNRESOLVED**
- M3_asl - M7_asl_oov_id [serious_rare/macro_ap]: delta=-0.00018 [-0.00140,+0.00103] -> **includes_0_UNRESOLVED**
- M3_asl - M6_asl_no_id [common/macro_ap]: delta=-0.00014 [-0.00367,+0.00340] -> **includes_0_UNRESOLVED**
- M3_asl - M7_asl_oov_id [common/macro_ap]: delta=+0.00186 [+0.00055,+0.00316] -> **excludes_0_positive**

Full tables: repeated_strict_summary.csv, paired_comparisons.csv. Random vs product-stratified split_groups are reported separately in the summary.

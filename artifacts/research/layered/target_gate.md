# Layered framework — target gate (mean over seeds)

Cold target >= 0.80 per layer · Warm target >= 0.96 per layer · gate metric = **micro_ap** (AUROC is context only and can never pass).

| arm | split | layer | mean micro_ap | target | PASS? | raw micro-AP | mean AUROC (ctx) |
|---|---|---|---:|---:|:--:|---:|---:|
| A | cold | common | 0.3235 | 0.80 | FAIL | 0.3235 | 0.8940 |
| A | cold | mid | 0.0020 | 0.80 | FAIL | 0.0020 | 0.7133 |
| A | cold | rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7271 |
| A | cold | serious_rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7014 |
| A | warm | common | 0.7044 | 0.96 | FAIL | 0.7044 | 0.9699 |
| A | warm | mid | 0.1401 | 0.96 | FAIL | 0.1401 | 0.9792 |
| A | warm | rare | 0.0513 | 0.96 | FAIL | 0.0513 | 0.9837 |
| A | warm | serious_rare | 0.0639 | 0.96 | FAIL | 0.0639 | 0.9845 |
| B | cold | common | 0.3264 | 0.80 | FAIL | 0.3264 | 0.8940 |
| B | cold | mid | 0.0019 | 0.80 | FAIL | 0.0019 | 0.7094 |
| B | cold | rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7450 |
| B | cold | serious_rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7471 |
| B | warm | common | 0.7069 | 0.96 | FAIL | 0.7069 | 0.9704 |
| B | warm | mid | 0.1407 | 0.96 | FAIL | 0.1407 | 0.9785 |
| B | warm | rare | 0.0409 | 0.96 | FAIL | 0.0409 | 0.9834 |
| B | warm | serious_rare | 0.0665 | 0.96 | FAIL | 0.0665 | 0.9845 |
| C | cold | common | 0.3224 | 0.80 | FAIL | 0.3224 | 0.8919 |
| C | cold | mid | 0.0017 | 0.80 | FAIL | 0.0017 | 0.6860 |
| C | cold | rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7140 |
| C | cold | serious_rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.6838 |
| C | warm | common | 0.7045 | 0.96 | FAIL | 0.7045 | 0.9699 |
| C | warm | mid | 0.1209 | 0.96 | FAIL | 0.1209 | 0.9761 |
| C | warm | rare | 0.0378 | 0.96 | FAIL | 0.0378 | 0.9809 |
| C | warm | serious_rare | 0.0504 | 0.96 | FAIL | 0.0504 | 0.9818 |
| D | cold | common | 0.3338 | 0.80 | FAIL | 0.3338 | 0.8906 |
| D | cold | mid | 0.0016 | 0.80 | FAIL | 0.0016 | 0.6692 |
| D | cold | rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7042 |
| D | cold | serious_rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.6819 |
| D | warm | common | 0.7003 | 0.96 | FAIL | 0.7003 | 0.9692 |
| D | warm | mid | 0.1184 | 0.96 | FAIL | 0.1184 | 0.9749 |
| D | warm | rare | 0.0355 | 0.96 | FAIL | 0.0355 | 0.9782 |
| D | warm | serious_rare | 0.0459 | 0.96 | FAIL | 0.0459 | 0.9799 |
| E | cold | common | 0.3187 | 0.80 | FAIL | 0.3187 | 0.8883 |
| E | cold | mid | 0.0015 | 0.80 | FAIL | 0.0015 | 0.6765 |
| E | cold | rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7075 |
| E | cold | serious_rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.6836 |
| E | warm | common | 0.7101 | 0.96 | FAIL | 0.7101 | 0.9709 |
| E | warm | mid | 0.1287 | 0.96 | FAIL | 0.1287 | 0.9780 |
| E | warm | rare | 0.0375 | 0.96 | FAIL | 0.0375 | 0.9828 |
| E | warm | serious_rare | 0.0522 | 0.96 | FAIL | 0.0522 | 0.9837 |
| F | cold | common | 0.3187 | 0.80 | FAIL | 0.3187 | 0.8883 |
| F | cold | mid | 0.0015 | 0.80 | FAIL | 0.0015 | 0.6765 |
| F | cold | rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.7075 |
| F | cold | serious_rare | 0.0002 | 0.80 | FAIL | 0.0002 | 0.6836 |
| F | warm | common | 0.7101 | 0.96 | FAIL | 0.7101 | 0.9709 |
| F | warm | mid | 0.1287 | 0.96 | FAIL | 0.1287 | 0.9780 |
| F | warm | rare | 0.0375 | 0.96 | FAIL | 0.0375 | 0.9828 |
| F | warm | serious_rare | 0.0522 | 0.96 | FAIL | 0.0522 | 0.9837 |

---
*See [`layered_results.md`](layered_results.md) for the full executive summary, per-layer AP-over-random lift, interpretation, and paper-ready conclusion.*

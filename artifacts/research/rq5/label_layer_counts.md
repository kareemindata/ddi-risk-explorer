# Label-layer counts

Total labels **12,725** · total train positives **24,769,202**

| Layer | #labels | #train positives | % of positives | #serious | trainable | freq range |
|---|---:|---:|---:|---:|---:|---|
| common | 4,684 | 24,489,959 | 98.873% | 920 | 4,684 | 200–93230 |
| mid | 1,967 | 210,052 | 0.848% | 376 | 1,967 | 50–199 |
| rare | 4,879 | 56,075 | 0.226% | 0 | 4,519 | 0–49 |
| serious_rare | 1,195 | 13,116 | 0.053% | 1,195 | 1,098 | 0–49 |

*Layer 4 (serious_rare) = rarity ∧ clinical seriousness (severity ∈ {serious,severe,fatal} or configured serious-label list).*
# cft-lmbench Evaluation Report — `qwen3-4b-seed101`

Total scored instances: **500**

## Per-Tier Summary

| Tier | Regime | N | Pass@1 | 95% Wilson CI | Reward | `.cftl` | `.cfta` | Canon-Leak | Tier-D Prior-Leak | Mean Toks (Reas) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier B** | `opaque-names` | 250 | **64.4%** (161/250) | [58.3%, 70.1%] | 0.703 | 90.4% | 38.4% | 0 | - | 2654 |
| **Tier C** | `opaque-tokens` | 250 | **57.6%** (144/250) | [51.4%, 63.6%] | 0.668 | 73.6% | 41.6% | 2 | - | 3123 |

## Difficulty × Tier Pass Rate

| Difficulty | Tier B | Tier C |
| :--- | ---: | ---: |
| **L1** | 68.3% (41/60) | 75.0% (45/60) |
| **L2** | 71.4% (50/70) | 62.9% (44/70) |
| **L3** | 68.6% (48/70) | 51.4% (36/70) |
| **L4** | 44.0% (22/50) | 38.0% (19/50) |

## Exact Paired Hypothesis Tests (Holm-Bonferroni Adjusted)

| Comparison | Paired N | Delta (2nd - 1st) | Only 1st | Only 2nd | Exact p-value | Holm p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_vs_C` | 250 | -6.8 pp | 41 | 24 | 0.04635 | 0.04635 |

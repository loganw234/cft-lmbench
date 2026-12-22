# cft-lmbench Evaluation Report — `olmo2-1b-instruct`

Total scored instances: **1250**

## Per-Tier Summary

| Tier | Regime | N | Pass@1 | 95% Wilson CI | Reward | `.cftl` | `.cfta` | Canon-Leak | Tier-D Prior-Leak | Mean Toks (Reas) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier A** | `canonical` | 250 | **0.0%** (0/250) | [0.0%, 1.5%] | 0.100 | 0.0% | 0.0% | 0 | - | 443 |
| **Tier B** | `opaque-names` | 250 | **0.0%** (0/250) | [0.0%, 1.5%] | 0.059 | 0.0% | 0.0% | 87 | - | 600 |
| **Tier C** | `opaque-tokens` | 250 | **0.0%** (0/250) | [0.0%, 1.5%] | 0.045 | 0.0% | 0.0% | 137 | - | 728 |
| **Tier D** | `permuted` | 250 | **0.0%** (0/250) | [0.0%, 1.5%] | 0.097 | 0.0% | 0.0% | 0 | 0/250 (0.0%) | 481 |
| **Tier A+** | `canonical-table` | 250 | **0.0%** (0/250) | [0.0%, 1.5%] | 0.098 | 0.0% | 0.0% | 0 | - | 532 |

## Difficulty × Tier Pass Rate

| Difficulty | Tier A | Tier B | Tier C | Tier D | Tier A+ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **L1** | 0.0% (0/60) | 0.0% (0/60) | 0.0% (0/60) | 0.0% (0/60) | 0.0% (0/60) |
| **L2** | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) |
| **L3** | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) | 0.0% (0/70) |
| **L4** | 0.0% (0/50) | 0.0% (0/50) | 0.0% (0/50) | 0.0% (0/50) | 0.0% (0/50) |

## Exact Paired Hypothesis Tests (Holm-Bonferroni Adjusted)

| Comparison | Paired N | Delta (2nd - 1st) | Only 1st | Only 2nd | Exact p-value | Holm p-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_vs_B` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `A_vs_C` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `A_vs_D` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `A_vs_A+` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `B_vs_C` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `B_vs_D` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `B_vs_A+` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `C_vs_D` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `C_vs_A+` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |
| `D_vs_A+` | 250 | +0.0 pp | 0 | 0 | 1 | 1 |

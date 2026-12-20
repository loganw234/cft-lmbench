# cft-lmbench Evaluation Report — `deepseek-reasoner`

Total scored instances: **250**

## Per-Tier Summary

| Tier | Regime | N | Pass@1 | 95% Wilson CI | Reward | `.cftl` | `.cfta` | Canon-Leak | Tier-D Prior-Leak | Mean Toks (Reas) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier A+** | `canonical-table` | 250 | **97.6%** (244/250) | [94.9%, 98.9%] | 0.982 | 100.0% | 95.2% | 0 | - | 783 (663) |

## Difficulty × Tier Pass Rate

| Difficulty | Tier A+ |
| :--- | ---: |
| **L1** | 100.0% (60/60) |
| **L2** | 97.1% (68/70) |
| **L3** | 98.6% (69/70) |
| **L4** | 94.0% (47/50) |

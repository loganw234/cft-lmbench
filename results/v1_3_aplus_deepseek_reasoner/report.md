# cft-lmbench Evaluation Report — `deepseek-reasoner`

Total scored instances: **250**

## Per-Tier Summary

| Tier | Regime | N | Pass@1 | 95% Wilson CI | Reward | `.cftl` | `.cfta` | Canon-Leak | Tier-D Prior-Leak | Mean Toks (Reas) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier A+** | `canonical-table` | 250 | **98.4%** (246/250) | [96.0%, 99.4%] | 0.987 | 100.0% | 96.8% | 0 | - | 694 (567) |

## Difficulty × Tier Pass Rate

| Difficulty | Tier A+ |
| :--- | ---: |
| **L1** | 100.0% (60/60) |
| **L2** | 100.0% (70/70) |
| **L3** | 97.1% (68/70) |
| **L4** | 96.0% (48/50) |

# cft-lmbench Evaluation Report — `deepseek-chat`

Total scored instances: **250**

## Per-Tier Summary

| Tier | Regime | N | Pass@1 | 95% Wilson CI | Reward | `.cftl` | `.cfta` | Canon-Leak | Tier-D Prior-Leak | Mean Toks (Reas) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier A+** | `canonical-table` | 250 | **88.8%** (222/250) | [84.3%, 92.1%] | 0.926 | 98.4% | 79.2% | 0 | - | 134 |

## Difficulty × Tier Pass Rate

| Difficulty | Tier A+ |
| :--- | ---: |
| **L1** | 95.0% (57/60) |
| **L2** | 94.3% (66/70) |
| **L3** | 87.1% (61/70) |
| **L4** | 76.0% (38/50) |

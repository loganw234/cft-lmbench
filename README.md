# cft-lmbench

**Four-tier semantic-shift benchmark measuring formal-system acquisition vs. pretraining priors against a pinned mechanical compiler and simulator.**

`cft-lmbench` is Chapter 2 of the `cft-fp256` / `cft-llm` research line. Where [`cft-llm`](https://github.com/loganw234/cft-llm) studied what post-training buys small models on an unseen formal grammar with standard mathematical vocabulary, `cft-lmbench` decomposes *why* language models succeed or fail on formal specifications by presenting the **exact same underlying `.cftl` and `.cfta` tasks** across four controlled lexical/semantic regimes (plus a table-format control tier):

| Tier | Name | Transformation | What it measures |
| :--- | :--- | :--- | :--- |
| **Tier A** | `canonical` | Identity (`sin`, `cos`, `rk4`, `add`, `sub`) | Formal-system acquisition on top of strong math and programming priors |
| **Tier B** | `opaque-names` | Builtins & ALU opcodes replaced by neutral tokens (`op_01..`); structural keywords/directives preserved | Structure-only transfer with lexical math priors severed |
| **Tier C** | `opaque-tokens` | Structural keywords/directives/types/rounding/integrators and builtins/opcodes all replaced by neutral tokens (`kw_01..`, `ty_01..`, `rm_01..`, `int_01..`, `ctl_01..`, `.dir_01..`, `op_01..`) | Pure in-context formal grammar learning with near-zero lexical transfer |
| **Tier D** | `permuted` | Fixed-point-free derangement of semantics (`sin ↔ cos`, `exp ↔ log`, `min ↔ max`, `rk4 ↔ euler`, `< ↔ >`, `add ↔ sub`, `abs ↔ neg`, `rdn ↔ rup`, ...) | **False-prior trap**: detects whether a model actually obeys the provided specification or ignores it and falls back to pretraining priors |
| **Tier A+** *(control)* | `canonical-table` | Identity mapping rendered with Tier-C-matched full Markdown lookup tables (`cft_lmbench/tiers.py`, `prompts.py`) | **Prompt-length / lookup-table control**: isolates lookup-table formatting from lexical stripping (plus `build_seeded_tier_spec` for seeded B/C mapping robustness) |

## Mechanical authority & exactness

Every tier is defined as a **strict, invertible token-level bijection** $T_k: \text{Canonical} \leftrightarrow \text{Surface}_k$ (`cft_lmbench/tiers.py`). `cft-lmbench` never reimplements a parser, compiler, or simulator:

1. Model output in Tier $k$ is validated for position-aware surface compliance — in Tiers B and C, writing forbidden canonical keywords/builtins/opcodes (e.g. `sin`, `add`) is refused with code `canonical-token-leak`, while user-defined `.cfta` `.reg`/`.const`/`.slot` aliases and `.cftl` `system <NAME>` identifiers are never falsely flagged.
2. Surface code is mapped back to canonical `.cftl` / `.cfta` via $T_k^{-1}$ and compiled, executed, and numerically verified by the pinned [`cft-fp256`](https://github.com/loganw234/cft-fp256) authority (`commit cc7b5c620af6967309e54cc6b78a1221d272ec1c`, `python/` tree `8f9a480d`, language `v1.4`) under full tree/blob/index/symlink/untracked-binary/bytecode/module-shadowing integrity checks (`cft_lmbench/authority.py`).
3. On **Tier D**, any failed candidate is evaluated *untranslated* against the Tier A oracle to measure **`prior_leakage`** (pure prior fallback), and if `not prior_leakage`, every single present Tier-D swapped pair is individually reverted to detect single-operator **`prior_slip_pair`** (`partial_prior_slip`, e.g. `add <-> sub`, `rdn <-> rup`, `sin <-> cos`, or `"ambiguous"` when multiple single-pair reversions rescue the candidate) without double-counting.
4. Every tier's specification prompt (`cft_lmbench/prompts.py`) is generated directly from the `TierSpec` table (supporting both default tiers and seeded `TierSpec` objects) so the prompt and verifier can never drift out of sync.

## Quick start

Run the full 12/12 stages verification gate (authority pin, bijection proofs, round-trip checks, stress harness, doc-consistency gate, and planted-fault negative controls):

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/verify/run.sh --require-all
```

List available verification stages:

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/verify/run.sh --list
```

## Benchmark suite (`benchmark_lmbench_v1`, revision `lmbench-v1.3`)

`benchmark_lmbench_v1` freezes **250 paired base tasks × 4 tiers = 1,000 paired instances** (125 `.cftl` + 125 `.cfta`, plus 250 matched Tier `A+` control prompts) across ten balanced families (25 tasks each) and four explicit difficulty strata (`L1`: 60, `L2`: 70, `L3`: 70, `L4`: 50), tightening single-seed 95% Wilson CIs to ±6.2 pp (vs ±10.1 pp exact Wilson half-width at $N=90$ in `cft-llm`):

| Language | Family | Tasks | Difficulty (`L1/L2/L3/L4`) | What it exercises |
| :--- | :--- | :---: | :---: | :--- |
| `.cftl` | `cftl-flow-rk4` | 25 | 6 / 7 / 7 / 5 | Nonlinear ODE flows (`rk4`, `fma`, `sqrt`, `sin`/`cos`/`exp`/`log`/`abs`, `fp128`) |
| `.cftl` | `cftl-transcend-map` | 25 | 6 / 7 / 7 / 5 | 1D–3D discrete maps (`sin`, `cos`, `exp`, `log`, `expm1`, `log1p`, `exp2`, `log2`, `asin`, `acos`, `pown`, `rootn`) |
| `.cftl` | `cftl-branch-compare` | 25 | 6 / 7 / 7 / 5 | Piecewise maps & multi-zone decision trees (`select`, `<`/`<=`/`>`/`>=`, `min`/`max`, `minnum`/`maxnum`, `rdn`/`rup`) |
| `.cftl` | `cftl-array-lattice` | 25 | 6 / 7 / 7 / 5 | Indexed & `cyclic` array maps and lattice ODEs (`for i in a..b`, Kuramoto, Toda, Lorenz-96, Gray-Scott, sine-Gordon) |
| `.cftl` | `cftl-multiblock-mixed` | 25 | 6 / 7 / 7 / 5 | Multi-feature DAGs, directed rounding, `fp128` (`1e-18`), and `fp256` (`1e-30`) ultra-precision systems |
| `.cfta` | `cfta-arith-minmax` | 25 | 6 / 7 / 7 / 5 | Float ALU arithmetic, norms, Chebyshev polynomials, directed-rounding intervals, TwoSum EFT, `fp128`/`fp256` |
| `.cfta` | `cfta-compare-branch` | 25 | 6 / 7 / 7 / 5 | `cmplt`/`cmple`, cascaded `select` trees, `setact`/`actall` lane predication, `quiet`..`endquiet` |
| `.cfta` | `cfta-loops-recurrence` | 25 | 6 / 7 / 7 / 5 | Bounded `repeat` loops, nested loops, Horner/geometric series, multi-deposit trajectories, hand-written Euler & RK2 |
| `.cfta` | `cfta-scratch-memory` | 25 | 6 / 7 / 7 / 5 | Static `stl`/`ldl`, indexed `stx`/`ldx` (`+1`/`-1` post-step), prefix sums, 2-pass demean, FIR filter, 2×2 matvec, in-place 3-sort |
| `.cfta` | `cfta-bits-seeds-numerical` | 25 | 6 / 7 / 7 / 5 | Raw integer bit ops (`iand`/`ior`/`ishl`/`ishr`/`iadd`/`isub`), `recip_seed`/`rsqrt_seed` Newton & Halley, vector normalization, quadratic root, `augadd`/`augerr` |

Every single task in the frozen manifest (`cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json`) is mechanically verified to satisfy five contrast invariants:
- Passes Tiers A, A+, B, C, and D bit-exact against an independent `mpmath`/`Fraction` oracle via `cft-fp256` (at 85-digit working precision for `fp128`/`fp256`).
- Fails Tiers B and C with `canonical-token-leak` when submitted untranslated.
- Fails Tier D with `prior_leakage=True` when submitted untranslated (zero self-dual or no-op tasks).
- Has 0% canonical-hash overlap with held-out `cft-fp256/programs/` (0/114 unique canonical hashes from 142 held-out files) and 0 duplicate hashes within the suite.
- Enforces `lmbench-v1.3` audit hardening (combining `cft-llm` Rounds 1–10, our 4-auditor adversarial `cft-lmbench` sweep, and targeted pre-launch R1/R2 prompt/verifier/serving audits): `res.status == 0` on `.cfta`, exact `.cftl` `format`/`round`/`integrator` metadata + required dedicated built-in enforcement (`cftl-missing-required-op` on Tier-D-swapped primitives), bit-exact IEEE-754 deposits on directed-rounding and TwoSum EFT tasks, multi-initial-state non-degenerate `.cftl` maps/flows, `min_loop_depth` / `forbidden_live_ops` (exempting identity `select rd, r, r, r` copies) / register-zeroing ALU `passthrough_ablation` / live-in-`quiet` / loop-contained `augadd`/`augerr` structural guards (`cft_lmbench/requirements.py`), complete `.cftl`/`.cfta` specification prompts (including `.const`/`.reg`/`.slot` unified namespace, decimal vs `0x...` raw integers, `.scratch N`, arities, `setact` polarity, `cyclic` auto-wrap, and seed-aware `prompt_sha256_by_tier`), zero leaked technical canonical tokens or syntax calls across all 250 user prompts, and a fail-closed 250-task adversarial stress gate (`cft_lmbench/benchmark/audit_stress.py`, `2,729` out-of-lane reference checks, `0` shortcuts/mutations).

## Multi-model reasoning-trace hygiene

`cft_lmbench/extract.py` ships a depth-aware, case-insensitive, multi-format fixpoint registry covering 7 auto-detected reasoning formats (`<think>`, `<thought>`, `<reasoning>`, `<|begin_of_thought|>`, `<|think|>`, `[THINK]`, Harmony channels) plus explicit `xml-think-prefilled` (for prompt-prefilled `<think>` templates like `Olmo-3-7B-Think` and `DeepSeek-R1-Distill-Llama-8B`), empty `<think>\n\n</think>` non-think echo stripping, optional `<response>...</response>` envelope unwrapping (Granite-3.3), and structured API `reasoning_content` + `finish_reason`. Unrecognized reasoning wrappers (e.g. `<scratchpad>`, `[thought]`) are refused loudly with `unknown-reasoning-format`, empty fences are refused with `no-code-block`, `finish_reason="length"` fails closed even after closed fences (`truncated-output` when thinking closed, `truncated-thinking` when unclosed/empty), and `probe_reasoning_format(..., expect_reasoning=...)` runs longest-prompt preflight validation on call #1.

## Phase A complete results (`lmbench-v1.3`, 28 arms · 34,250 native BF16 completions)

Executed cleanly on a single RunPod Secure Cloud **48 GB NVIDIA L40S** (`vllm 0.35.0`, `transformers 5.25.1`, `torch 2.14.0+cu130`, raw inline serving with `--generation-config auto`, `results/v1_3_*/`, SHA-256 verified **84/84 `OK`** in [`results/phase_a_l40s_SHA256SUMS.txt`](results/phase_a_l40s_SHA256SUMS.txt)). Full 16-core offline CPU replay across all **34,250** completions ([`docs/phase_a_mechanistic_diagnostics.json`](docs/phase_a_mechanistic_diagnostics.json), [`docs/phase_a_reasoning_friction.json`](docs/phase_a_reasoning_friction.json)) confirmed **`0` `pass → fail` and `0` `fail → pass` flips**.

### Track A-I — Qwen3 scaling ladder, `cft-llm` specialization (`H3`), compute ablation & seed control (`15 / 15`)

| Arm | Model | Tier A | Tier A+ | Tier B | Tier C | Tier D | D `pure_leak` / `slip` / `truncT` | B / C Self-Catch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0` | **`qwen3-0.6b-base`** | 3.6% (9/250) | 5.2% (13/250) | 1.6% (4/250) | 0.0% (0/250) | 0.8% (2/250) | `9 / 2 / 5` | 82.3% / 70.6% |
| `A1` | **`qwen3-1.7b-base`** | 17.2% (43/250) | 20.4% (51/250) | 14.4% (36/250) | 6.0% (15/250) | 2.0% (5/250) | `29 / 11 / 47` | 89.7% / 82.3% |
| `A2` | **`qwen3-1.7b-cft-sft`** | 36.8% (92/250) | 43.6% (109/250) | 16.0% (40/250) | 4.0% (10/250) | 8.0% (20/250) | `69 / 19 / 13` | 44.1% / 42.1% |
| `A3a` | **`qwen3-1.7b-cft-grpo`** | 40.4% (101/250) | 45.6% (114/250) | 21.6% (54/250) | 6.0% (15/250) | 8.8% (22/250) | `65 / 16 / 26` | 50.0% / 45.5% |
| `A3b` | **`qwen3-1.7b-cft-grpo-v2`** | 42.0% (105/250) | 45.6% (114/250) | 19.2% (48/250) | 4.0% (10/250) | 7.2% (18/250) | `72 / 15 / 17` | 45.5% / 52.3% |
| `A4` | **`qwen3-1.7b-cft-star`** | 33.6% (84/250) | 41.2% (103/250) | 13.6% (34/250) | 4.0% (10/250) | 7.2% (18/250) | `60 / 13 / 26` | 44.4% / 45.5% |
| `A5` | **`qwen3-4b-base`** | 58.8% (147/250) | 58.0% (145/250) | 62.0% (155/250) | 57.6% (144/250) | 52.8% (132/250) | `13 / 14 / 12` | **100.0%** / 99.2% |
| `A9` | **`qwen3-4b-seed101`** *(H5)* | — | — | 64.4% (161/250) | **57.6%** (144/250) | — | — | **100.0%** / 99.1% |
| `A6a` | **`qwen3-4b-cft-sft`** | 62.4% (156/250) | 72.0% (180/250) | 54.4% (136/250) | 35.6% (89/250) | 24.4% (61/250) | `61 / 33 / 13` | 92.6% / 88.5% |
| `A6b` | **`qwen3-4b-cft-grpo`** | 60.8% (152/250) | 70.8% (177/250) | 51.6% (129/250) | 34.4% (86/250) | 23.6% (59/250) | `59 / 27 / 23` | 93.3% / 87.3% |
| `A6c` | **`qwen3-4b-cft-grpo-v2`** | 64.0% (160/250) | 73.2% (183/250) | 55.2% (138/250) | 39.6% (99/250) | 27.6% (69/250) | `57 / 29 / 15` | 93.3% / 90.6% |
| `A6d` | **`qwen3-4b-cft-star`** | 62.8% (157/250) | **74.4%** (186/250) | 51.2% (128/250) | 37.2% (93/250) | 20.4% (51/250) | `73 / 21 / 21` | 88.2% / 89.5% |
| `A7` | **`qwen3-8b-base`** | 74.0% (185/250) | 70.0% (175/250) | 80.4% (201/250) | 75.6% (189/250) | 55.2% (138/250) | `9 / 18 / 13` | **100.0%** / 99.6% |
| `A7b` | **`qwen3-8b-nothink`** | 50.8% (127/250) | 52.0% (130/250) | 31.2% (78/250) | 20.0% (50/250) | 7.2% (18/250) | `80 / 24 / 0` | *no `<think>`* |
| `A8` | **`qwen3-14b-base`** | **89.6%** (224/250) | **88.4%** (221/250) | **86.4%** (216/250) | **83.6%** (209/250) | **85.6%** (214/250) | `4 / 3 / 8` | **100.0%** / **100.0%** |

### Track A-II — 100% ungated cross-family & matched-compute controls (`H6`, `13 / 13`)

| Arm | Model | Size / Mode | Tier A | Tier A+ | Tier B | Tier C | Tier D | D `pure_leak` / `slip` / `truncT` | B / C Self-Catch |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `X1` | **`olmo2-1b-instruct`** | 1B no-think | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | `0 / 0 / 0` | *no `<think>`* |
| `X2a` | **`granite-3.3-2b-think`** | 2B think | 4.8% | 3.2% | 2.0% | 0.0% | 1.2% | `5 / 2 / 0` | 66.2% / 50.4% |
| `X2b` | **`granite-3.3-2b-nothink`** | 2B no-think | 5.2% | 3.6% | 0.8% | 0.4% | 0.8% | `8 / 4 / 0` | *no `<think>`* |
| `X3` | **`smollm3-3b-think`** | 3B think | 14.4% | 10.8% | 6.4% | 1.6% | 8.0% | `3 / 4 / 74` | 96.9% / 86.8% |
| `X4a` | **`phi4-mini-instruct`** | 3.8B no-think | 15.2% | 17.6% | 6.4% | 2.0% | 3.6% | `26 / 6 / 0` | *no `<think>`* |
| `X4b` | **`phi4-mini-reasoning`** | 3.8B math-think | 3.6% | 2.8% | 4.0% | 0.0% | 0.0% | `2 / 3 / 114` | 93.0% / 55.9% |
| `X5a` | **`olmo3-7b-instruct`** | 7B no-think | 16.8% | 17.2% | 2.8% | 0.0% | 0.4% | `38 / 0 / 0` | *no `<think>`* |
| `X5b` | **`olmo3-7b-think`** | 7B think | 47.6% | 49.2% | 48.8% | 41.2% | 32.8% | `7 / 16 / 79` | **100.0%** / **100.0%** |
| `X6` | **`qwen2.5-coder-7b-instruct`** | 7B no-think | 46.8% | 50.0% | 36.0% | 25.6% | 8.0% | `89 / 17 / 0` | *no `<think>`* |
| `X7` | **`r1-distill-llama-8b`** | 8B distill-think | 31.2% | 28.4% | 28.0% | 10.8% | 6.0% | `49 / 10 / 10` | 98.3% / 89.3% |
| `X8` | **`granite-3.3-8b-think`** | 8B think | 30.8% | 29.2% | 7.6% | 5.2% | 8.8% | `23 / 4 / 0` | 98.6% / 90.3% |
| `X9a` | **`phi4-14b`** | 14.7B no-think | 58.0% | 59.2% | 41.2% | 33.2% | 24.8% | `50 / 26 / 0` | *no `<think>`* |
| `X9b` | **`phi4-reasoning-plus`** | 14.7B think | **64.8%** | **70.4%** | **62.4%** | **58.8%** | **61.6%** | **`0 / 1 / 69`** | **100.0%** / **100.0%** |

### Headline Phase A findings (`H3`–`H6`) & reasoning-friction / frustration signatures

1. **The Specialization–Rigidity Law (`H3`) replicates cleanly at both `1.7B` and `4B`:** Post-training `Qwen3-4B` on canonical CFT lifts Tier `A+` by **`+12.8` to `+16.4 pp`** (`58.0% → 70.8%–74.4%`, with `4B STaR` beating unspecialized `Qwen3-8B` `70.0%`), yet **crashes Tier C by `−18.0` to `−23.2 pp`** (`57.6% → 34.4%–39.6%`) and **cuts Tier D in half (`52.8% → 20.4%–27.6%`)**, multiplying Tier-D pure prior leakage **4.4×–5.6× (`13 → 57..73`)**, inflating paired `C/A` compute tax from `1.25×` to `1.92×–2.19×`, and collapsing B/C self-catch from `100.0%/99.2%` to `87.3%–93.3%` (`42.1%–52.3%` at `1.7B`). Two-stage `SFT→GRPO v2` (`A6c`) recovers `+4.0 pp` C and `+3.2 pp` D over SFT alone while lifting canonical accuracy; `A9` (`--bijection-seed 101`, `H5`) matches `A5` at **`57.6%` vs `57.6%` (`0.0 pp`)** on Tier C.
2. **Triple cross-family test-time compute replication & small-scale overthinking reversal (`H4`, `H6`):** Across three distinct families (`7B–14.7B`), adding `<think>` produces massive opaque/adversarial gains and collapses Tier-D pure prior leakage: `Qwen3-8B` (`C +55.6 pp`, `D +48.0 pp`, leaks `80 → 9`), `OLMo-3-7B` (`C +41.2 pp`, `D +32.4 pp`, leaks `38 → 7`), and `Phi-4-14B` (`C +25.6 pp`, `D +36.8 pp`, leaks **`50 → 0`** with `69/96 = 72%` of remaining D failures purely `truncated-thinking`). Conversely, at `3.8B`, narrow math-distilled `Phi-4-mini-reasoning` exhausts its 8k budget (`114/250 = 46%` D truncations) and scores *below* non-reasoning `Phi-4-mini-instruct` on every tier (`15.2% → 3.6%` A, `3.6% → 0.0%` D).
3. **Cross-family opaque-`.cfta` relief & `338` single-op slips:** Three independent families (`Qwen3-4B/8B`, `OLMo-3-7B-Think`, `r1-distill-llama-8b`) score *higher* on `.cfta` assembly under opaque Tiers B/C than canonical Tier A (`Qwen3-8B`: `51.2% A → 63.2% B/C`), suggesting opaque opcodes neutralize negative x86/ARM transfer. Across all 34,250 completions, offline replay uncovers **338** single-op partial prior slips (`sin↔cos`: 82, `rk4↔euler`: 48, `exp↔log`: 35, `min↔max`: 34, `add↔sub`: 22, `abs↔neg`: 21, `rdn↔rup`: 21, `<↔>`: 20, plus 55 across 10 pairs).
4. **Distinct `<think>` frustration & metacognitive profiles under Tier-D semantic swaps ([`docs/phase_a_reasoning_friction.json`](docs/phase_a_reasoning_friction.json)):**
   - *Spiraling high-affect distress:* `phi4-mini-reasoning` (`43.6% → 64.8%` explicit affect `A→D`, `48.3` backtracks/trace, `492` `"confusing"`, literal *"This is very frustrating."*), `olmo3-7b-think` (`30.8% → 54.8%` affect, **`64.1` backtracks/trace**, `66` `"oh no/ugh"`), and `smollm3-3b-think` (`13.2% → 44.0%`, `36.4` backtracks).
   - *Tier-D shock spike in unspecialized Qwen3:* low affect on canonical/opaque tiers (`5.3%–13.2%`), spiking **4×–8×** specifically on adversarial Tier D (`4B`: `46.8%`, `8B`: `52.0%`, `14B`: `42.4%`), with higher scale staying calmer (`14B` `23.9` vs `8B` `34.3` backtracks).
   - *Calm surgical table-checking (`phi4-reasoning-plus`):* keeps affect low (`5.2% → 12.4%`, `0` `"oh no/ugh"`) while re-checking the Tier-D permutation table **`19.74` times/trace** (`spec_echo`, ~10× `Qwen3-14B`'s `2.10`) with `308` `"be careful / don't confuse"` reminders — yielding **`0` pure prior leaks**.
   - *Universal "confident blindness" in specialized `cft-llm` adapters:* canonical post-training crushes Tier-D affect **5.6×–9.8×** at `4B` (`46.8% → 4.8%–8.4%`, backtracks `24.7 → 2.9–4.9`) and **16×–∞** at `1.7B` (`26.4% → 0.0%–1.6%`, backtracks `17.2 → 1.9–2.4`) across all 4 methods (`SFT`, `GRPO v1`, `GRPO v2`, `STaR`) — models stop questioning the swapped spec and emit `57–73` pure prior leaks.
   - *Robotic zero-affect planning (`granite-3.3-{2b,8b}-think`):* **`0.0% → 0.0% → 0.0%`** explicit affect and `0.0–0.1` backtracks/trace across all tiers — terse outlines that avoid overthinking but collapse on Tiers C/D (`5.2% / 8.8%` at 8B).

![Phase A Specialization-Rigidity Law (H3) & Seed Control (H5)](docs/figures/phase_a_specialization_rigidity.png)

![Phase A Scaling Ladder (H4) & Cross-Family Causal Test-Time Compute Pairs](docs/figures/phase_a_scaling_and_compute_pairs.png)

![Phase A Complete 27-Arm Cross-Family Leaderboard](docs/figures/phase_a_cross_family_leaderboard.png)

![Phase A Language Asymmetry & Cross-Family Opaque-.cfta Relief](docs/figures/phase_a_opaque_cfta_and_languages.png)

![Phase A Mechanistic Prior-Interference Diagnostics (34,250 Rows)](docs/figures/phase_a_mechanistic_diagnostics.png)

## Completed 1,000-instance (`250 × 4 tiers`) results — `lmbench-v1` (archived baseline)

*Historical `lmbench-v1.0` transcripts and summaries under `results/v1_1k_*/` are preserved immutably without rewriting archived files (note: 7 extreme `v1.0` McNemar p-values in archived `results/v1_1k_*/summary.json` display `0.0` due to pre-v1.1 `round(p, 6)` truncation; exact full-precision + Holm-Bonferroni p-values appear in [`docs/mechanistic_diagnostics.json`](docs/mechanistic_diagnostics.json)).*

| Model | Tier A (`canonical`) | Tier B (`opaque-names`) | Tier C (`opaque-tokens`) | Tier D (`permuted`) | Tier-D Failure Signature | Paired `A → D` McNemar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-reasoner`** | **99.2%** (248/250) | **96.8%** (242/250) | **98.0%** (245/250) | **96.0%** (240/250) | +65% reas. tokens vs B (`1,298` vs `786`) | −3.2 pp ($p = 0.0078$) |
| **`qwen4-35b-a3b`** *(local)* | **90.4%** (226/250) | **87.6%** (219/250) | **88.0%** (220/250) | **81.2%** (203/250) | **37/47 (`78.7%`) `truncated-thinking` @ 8k** (`2,346` avg tok) | **−9.2 pp** ($p = 0.0011$) |
| **`deepseek-chat`** | **89.6%** (224/250) | **79.6%** (199/250) | **76.4%** (191/250) | **57.2%** (143/250) | **44/107 (`41.1%`) pure `prior_leakage`** (`0` trunc) | **−32.4 pp** ($p < 10^{-20}$) |
| **`qwen3-4b-base`** *(local)* | **67.6%** (169/250) | **64.4%** (161/250) | **56.8%** (142/250) | **44.8%** (112/250) | **25/250 (`10.0%`) pure `prior_leakage`** + **24/250 (`9.6%`) `truncated-thinking`** (`3,999` avg tok, +62% vs A) | **−22.8 pp** ($p < 10^{-9}$) |
| **`qwen3-1.7b-base`** *(local)* | **19.6%** (49/250) | **17.2%** (43/250) | **7.2%** (18/250) | **3.2%** (8/250) | **32/250 (`12.8%`) pure `prior_leakage`** + **61/250 (`24.4%`) `truncated-thinking`** (`38` canon leaks on C) | **−16.4 pp** ($p < 10^{-7}$) |

### Offline `lmbench-v1 → lmbench-v1.3` verifier rescore audit

Re-scoring all **5,672** saved `lmbench-v1.0` completions (the 5 completed 1,000-instance models above plus the paused 672-instance `qwen3-1.7b-cft-grpo` probe, holding the 3 tasks whose mathematical specs changed between `v1.0` and `v1.2+` via `--legacy-v1-0-hold-prompt-changed`) under hardened `lmbench-v1.3` produces **59 `pass → fail` flips and 10 `fail → pass` flips** (full per-item record in [`docs/v1_0_vs_v1_3_rescore_delta.json`](docs/v1_0_vs_v1_3_rescore_delta.json); historical `v1.0 → v1.1` and `v1.0 → v1.2` records retained in [`docs/v1_0_vs_v1_1_rescore_delta.json`](docs/v1_0_vs_v1_1_rescore_delta.json) and [`docs/v1_0_vs_v1_2_rescore_delta.json`](docs/v1_0_vs_v1_2_rescore_delta.json)):

| Model | Tier A (`v1 → v1.3`) | Tier B (`v1 → v1.3`) | Tier C (`v1 → v1.3`) | Tier D (`v1 → v1.3`) | Flips (`pass → fail` / `fail → pass`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`deepseek-reasoner`** | 99.2% → 98.8% (−1) | 96.8% → 97.2% (+1) | 98.0% → 97.6% (−1) | 96.0% → 95.2% (−2) | `4` p→f (`2` dir-rnd, `2` dead/non-indexed scratch) / `1` f→p (`.reg` alias) |
| **`qwen4-35b-a3b`** | 90.4% → 89.6% (−2) | 87.6% → 89.2% (+4) | 88.0% → 88.0% (0) | 81.2% → 80.0% (−3) | `6` p→f (`3` live-op, `2` oracle, `1` vacuous op) / `5` f→p (`.reg` aliases) |
| **`deepseek-chat`** | 89.6% → 89.6% (0) | 79.6% → 80.4% (+2) | 76.4% → 76.8% (+1) | 57.2% → 55.2% (−5) | `6` p→f (`4` rounding, `2` oracle) / `4` f→p (`.reg` aliases) |
| **`qwen3-4b-base`** | 67.6% → 66.4% (−3) | 64.4% → 63.2% (−3) | 56.8% → 54.0% (−7) | 44.8% → 43.2% (−4) | `17` p→f (`6` live-op, `5` rounding, `4` `.cftl` req-op, `2` TwoSum) / `0` f→p |
| **`qwen3-1.7b-base`** | 19.6% → 17.6% (−5) | 17.2% → 16.4% (−2) | 7.2% → 5.2% (−5) | 3.2% → 2.4% (−2) | `14` p→f (`4` `.cftl` req-op, `4` fmt, `4` rnd, `1` TwoSum, `1` live-op) / `0` f→p |
| **`qwen3-1.7b-cft-grpo`** *(672/1k)* | 48.0% → 44.4% (−9) | 19.2% → 18.4% (−2) | 5.23% → 4.65% (−1) | — | `12` p→f (`3` `.cftl` req-op, `3` live-op, `2` vacuous, `1` `status-16`, `1` fmt, `1` rnd, `1` oracle) / `0` f→p |

All 10 `fail → pass` flips are legitimate `.cfta` `.reg` user-alias completions rescued by `A1-01` position-aware leak checking; `lmbench-v1.3` (`R1-05`) additionally rescued the 2 valid destination-register-reusing `cfta_num_20_bit_scale_diff` completions (`deepseek-reasoner` Tier A, `qwen4-35b-a3b` Tier B), leaving strictly 59 verified contract/numerical defects (max shift across the 5 completed 1k models is `−2.8 pp` on `qwen3-4b-base` Tier C, and `−3.6 pp` on partial `qwen3-1.7b-cft-grpo` Tier A). All new evaluations run cleanly on **`lmbench-v1.3`**.

### Stage 0 control (`lmbench-v1.2`): Tier `A+` (`canonical-table`) isolates table overhead from lexical stripping

Running our pre-registered Stage 0 control sweep ([`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md), [`docs/aplus_control_deepseek.json`](docs/aplus_control_deepseek.json), `results/v1_2_aplus_deepseek_{chat,reasoner}/`, `N = 250` each on `lmbench-v1.2`) confirms **`H1`** decisively and resolves the `deepseek-reasoner` Tier A vs. B token-count inversion:

| Model | Tier A (`v1.2`) | Tier A+ (`canonical-table`, `v1.2`) | Tier B (`v1.2`) | Tier C (`v1.2`) | Tier D (`v1.2`) | Paired `A → A+` | Paired `A+ → C` | Table-Matched Compute Tax (`over A+`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-reasoner`** | **98.4%** (`1,208` tok) | **97.6%** (244/250, `783` tok) | **97.2%** (`914` tok) | **97.6%** (`1,137` tok) | **95.2%** (`1,422` tok) | −0.8 pp ($p = 0.754$) | 0.0 pp ($p = 1.000$) | `B/A+`: **1.17×** `[1.05, 1.30]` · `C/A+`: **1.45×** `[1.30, 1.62]` · `D/A+`: **1.82×** `[1.61, 2.02]` |
| **`deepseek-chat`** | **89.6%** (`119` tok) | **90.0%** (225/250, `113` tok) | **80.4%** (`123` tok) | **76.8%** (`147` tok) | **55.2%** (`154` tok) | **+0.4 pp** ($p = 1.000$) | **−13.2 pp** ($p_{\text{Holm}} = 5.4 \times 10^{-6}$) | `B/A+`: **1.08×** `[1.05, 1.11]` · `C/A+`: **1.30×** `[1.13, 1.62]` · `D/A+`: **1.36×** `[1.28, 1.45]` |

1. **Zero lookup-table accuracy penalty:** Adding the Tier-C-matched Markdown lookup tables with canonical tokens (**Tier `A → A+`**) has zero negative effect on `deepseek-chat` (`89.6% → 90.0%`, `+0.4 pp`, $p = 1.0$) and a non-significant `−0.8 pp` (`p = 0.754`) on `deepseek-reasoner`. The entire `−9.6 pp` (`A+ → B`), `−13.2 pp` (`A+ → C`), and `−34.8 pp` (`A+ → D`, $p_{\text{Holm}} = 3.4 \times 10^{-20}$) accuracy drop on `deepseek-chat` comes from lexical stripping and semantic permutation, not prompt length.
2. **Table-matched monotonic compute tax on `deepseek-reasoner`:** Supplying the explicit lookup table in `Tier A+` eliminates `.cfta` syntax-recall search (`1,208 → 783` completion tokens, `A+/A = 0.65× [0.55, 0.76]`), exposing a strictly monotonic test-time compute tax across all four table-matched regimes: **`A+` (`783`, `1.00×`) → `B` (`914`, `1.17×`) → `C` (`1,137`, `1.45×`) → `D` (`1,422`, `1.82×`)**.
3. **`lmbench-v1.3` pre-launch sanity verification (`results/v1_3_aplus_deepseek_{chat,reasoner}/`):** After applying all 33 pre-launch R1/R2 prompt, verifier, and runner fixes, a fresh Tier `A+` run on **`deepseek-reasoner`** jumped from `244/250 (97.6%)` (`783.3` mean tok) to **`246/250 (98.4%)` (`[96.0%, 99.4%]`, `.cftl` `100.0%`, `.cfta` `96.8%`, `693.9` mean tok — −11.4% tokens, `0` spec-ambiguity or `requirement-*` failures)**, while **`deepseek-chat`** scored **`222/250 (88.8%)`** (`.cftl` `98.4%`, `.cfta` `79.2%`).

### Key patterns across the five archived models

1. **Four-way mechanistic split on Tier D (the false-prior trap):**
   - *Frontier reasoning (`deepseek-reasoner`, 16k):* avoids pure prior leakage (`0/250`) by paying a **1.82× table-matched `D/A+` compute tax** (`1.18×` `D/A`, `1.56×` `D/B`), losing only −3.2 pp (exclusively in `.cfta`, $p_{\text{Holm}} = 0.231$ within-model).
   - *Mid-size reasoning (`qwen4-35b-a3b`, 8k):* avoids pure prior leakage (`0/250`), but prior-suppression increases token usage **1.81× (+81%)** (`1,297 → 2,346`) and triggers `truncated-thinking` on `36/50` (`72.0%` under `v1.2`; `37/47 = 78.7%` under `v1.0`) of its Tier-D failures.
   - *Frontier non-reasoning (`deepseek-chat`, 4k):* cannot inhibit pretraining priors in-flight — `41` pure prior leaks + `32` single-op slips explain **`65.2%` (`73/112`)** of all Tier-D failures (`90.9%` = `50/55` on `.cftl`!) with `0` truncations, dropping −34.4 pp ($p_{\text{Holm}} = 3.1 \times 10^{-22}$).
   - *Small reasoning (`qwen3-4b-base`, `qwen3-1.7b-base`, 8k):* suffer **both** direct prior leakage (`10.0%` and `12.8%` of all Tier-D tasks) **and** thinking-budget exhaustion (`9.6%` and `23.2%` `truncated-thinking`).
2. **Sharp 1.7B → 4B phase transition on structural opacity (Tier C):** Under `lmbench-v1.2`, `qwen3-4b-base` retains `54.0%` (`135/250`, only `6` canonical-token leaks), whereas `qwen3-1.7b-base` collapses to `5.2%` (`13/250`, `30` canonical-token leaks; paired `B → C = −11.2 pp`, $p_{\text{family-Holm}} = 1.8 \times 10^{-4}$).

### Mechanistic prior-interference, failure-bucket & reasoning-friction diagnostics (`lmbench-v1.3`)

Running:

```bash
python3 -B -m cft_lmbench.eval.mechanistic --runs-root runs --legacy-v1-0-hold-prompt-changed \
  --out-mechanistic docs/mechanistic_diagnostics.json \
  --out-friction docs/reasoning_friction.json \
  --out-delta docs/v1_0_vs_v1_3_rescore_delta.json
```

across all **5,672** archived completions (exact 0-mismatch parity with [`docs/v1_0_vs_v1_3_rescore_delta.json`](docs/v1_0_vs_v1_3_rescore_delta.json)) yields [`docs/mechanistic_diagnostics.json`](docs/mechanistic_diagnostics.json) and [`docs/reasoning_friction.json`](docs/reasoning_friction.json):

| Model | Tier-D Pass (`v1.3`) | Pure Prior Leak | Single-Op Slip (`prior_slip_pair`) | Combined Prior Share of D Fails | Tier-D `truncated_thinking` | Paired Compute Tax (`completion_tokens`, 95% Boot CI) | Strict Tier B / C In-Trace Self-Catch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-reasoner`** | 238/250 (95.2%) | 0 | **3** (`2` `rdn↔rup`, `1` `recip↔rsqrt`) | **25.0%** (3/12) | 0 | `D/A`: **1.18×** `[1.03, 1.33]` (`D/B`: 1.56×; `D/A+`: 1.82×) | **100.0%** / **100.0%** |
| **`qwen4-35b-a3b`** | 200/250 (80.0%) | 0 | **2** (`1` `add↔sub`, `1` `rdn↔rup`) | **4.0%** (2/50) | **36/50 (72.0%)** *(+1 trunc-out)* | `D/A`: **1.81×** `[1.59, 2.05]` | **100.0%** / **99.6%** |
| **`deepseek-chat`** | 138/250 (55.2%) | 41 | **32** (`6` `add↔sub`, `6` `sin↔cos`, `5` `min↔max`, `5` `rdn↔rup`, `1` `ambiguous`, ...) | **65.2%** (73/112; `50/55 = 90.9%` of `.cftl` D fails) | 0 | `D/A`: **1.30×** `[1.23, 1.37]` | *n/a (no `<think>`)* |
| **`qwen3-4b-base`** | 108/250 (43.2%) | 25 | **17** (`3` `sin↔cos`, `2` `add↔sub`, `2` `expm1↔log1p`, `2` `recip↔rsqrt`, ...) | **29.6%** (42/142; `35/49 = 71.4%` of `.cftl` D fails) | 24/142 (16.9%) | `D/A`: **1.62×** `[1.49, 1.78]` | **100.0%** / **97.4%** |
| **`qwen3-1.7b-base`** | 6/250 (2.4%) | 32 | **7** (`5` `rk4↔euler`, `1` `<=↔>=`, `1` `abs↔neg`) | **16.0%** (39/244) | 58/244 (23.8%) *(+3 trunc-out)* | `D/A`: **1.13×** `[1.07, 1.19]` (`C/A`: 1.30×) | **90.0%** / **85.0%** |
| **`qwen3-1.7b-cft-grpo`** *(672)* | — | — | — | — | — | `C/A`: **2.76×** `[2.32, 3.40]` *(cftl `3.65×`, cfta `2.00×`)* | **49.2%** / **34.4%** *(−41 to −51 pp vs base!)* |

*Diagnostic notes: (a) Under `lmbench-v1.2`, `deepseek-chat` Tier-D pure prior leakage shifts `44 → 41` (`3` rows reclassified as failing Tier A under `v1.2` rounding/scratch/req-op checks), and `qwen4-35b-a3b` (`37 → 36 + 1`) / `qwen3-1.7b-base` (`61 → 58 + 3`) separate `truncated_thinking` from post-`</think>` `truncated_output`. (b) Primary `paired_compute_tax` uses `completion_tokens` across all models (with `paired_compute_tax_reasoning_tokens` and `by_language` stratification in `docs/reasoning_friction.json` to guard against Simpson's paradox). (c) Strict `canonical_self_catch_rate` counts only technical/code-formatted canonical mentions in `<think>` and excludes `no-code-emitted` (`truncated-thinking` / `truncated-output`) rows from the denominator.*

1. **Single-operator slips uncover 61 additional Tier-D prior failures (`add <-> sub`: 9, `rdn <-> rup`: 9, `sin <-> cos`: 9, `min <-> max`: 6, `rk4 <-> euler`: 6, `recip_seed <-> rsqrt_seed`: 4, plus 18 across 10 pairs including 1 `ambiguous` multi-rescuer):** on `deepseek-chat`, pure leakage + single-op slips explain **65.2% (`73/112`)** of all Tier-D failures (**90.9%** on `.cftl`); even `deepseek-reasoner` incurs `3/12` (`25.0%`) single-op slips on Tier-D `.cfta`.
2. **Domain specialization collapses in-trace canonical self-catch:** whenever an unspecialized base model references a forbidden technical/code canonical token inside `<think>` on Tiers B/C and emits a code block, it avoids leaking that canonical token `85.0%–100.0%` of the time (`qwen3-1.7b-base`: `90.0%` / `85.0%`). After canonical CFT SFT+GRPO specialization, `qwen3-1.7b-cft-grpo` drops to **`49.2%` (`92/187`, Tier B)** and **`34.4%` (`43/125`, Tier C)** while paying a **2.76×** paired `C/A` compute tax (`3.65×` on `.cftl`, `2.00×` on `.cfta`).

*Regenerate all 10 figures (5 archived baseline + 5 Phase A) directly from `results/*/summary.json` + `docs/*mechanistic_diagnostics.json` + `docs/*reasoning_friction.json` with `python scripts/generate_figures.py`.*

![Four-Tier Semantic-Shift Profiles](docs/figures/tier_profiles.png)

![Difficulty x Tier Heatmaps](docs/figures/difficulty_heatmap.png)

![Tier D False-Prior Trap & Reasoning-Compute Tax](docs/figures/tier_d_prior_trap.png)

![Per-Family Tier A to Tier D Drop](docs/figures/family_breakdown.png)

![Mechanistic Prior-Interference Diagnostics](docs/figures/mechanistic_friction_and_slips.png)

## RO-Crate 1.2 archival packaging & external adversarial audits

`cft-lmbench` ships a dual-profile (`audit` + `full`) RO-Crate 1.2 packager (`cft_lmbench/rocrate/`) modeled after `cft-llm-v1.0.10-audit`, with a two-tier cryptographic manifest (`payload_manifest.json` + `crate_manifest.json`), profile-invariant `core_experiment_sha256`, vendored cold-cache offline `roc-validator` verification (zero network traffic), line-by-line tar secret/host-path scanning, and a machine-enforced adversarial audit protocol (`audits/AUDIT_TEMPLATE.md`, `audits/audit_report.schema.json`, `C-01..C-08`):

```bash
# Build & validate lightweight audit crate on WSL ext4 (never /mnt/c)
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/scripts/build_rocrate.sh --profile audit --version 1.3.1 --zip
```

## Status

- **2026-12-15:** Initial repository scaffold, pinned `cft-fp256` authority loader, bijective 4-tier transform engine (`A`/`B`/`C`/`D`), multi-model reasoning-format registry + preflight probe, frozen **250-task × 4-tier (`1,000`-instance)** difficulty-stratified `benchmark_lmbench_v1` manifest, unified eval runner + paired McNemar/Wilson analyzer, dynamic figure generator (`scripts/generate_figures.py`), and completed 1,000-instance sweeps on `deepseek-chat` and `deepseek-reasoner`.
- **2026-12-16–17:** Completed full 1,000-instance local sweeps on `qwen4-35b-a3b`, `qwen3-4b-base`, and `qwen3-1.7b-base`; refreshed all four 5-model figures and verified all gates pass.
- **2026-12-19:** Cross-audited `cft-lmbench` against all 10 rounds of `cft-llm-v1.0.10-audit`, cut `lmbench-v1.1`, added Tier `A+` / seeded B-C bijections, Tier-D single-op prior slips, 11-bucket failure decomposition, reasoning-friction diagnostics, and dual-profile RO-Crate 1.2 packaging (`12/12` stages in `verify/run.sh`).
- **2026-12-20 (`lmbench-v1.2` 4-auditor remediation, pre-registration & Stage 0 Tier `A+` control):** Executed 4 independent adversarial audits (73 findings across verifier/benchmark, authority/RO-Crate/runners, stats/friction/mechanistic, and claims/docs); fixed all 73 findings with permanent mechanical regression controls (including `tests/test_doc_consistency.py`); re-froze `lmbench-v1.2` (`audit_stress --check`: 250/250 tasks, 2,729 out-of-lane checks, 0 shortcuts/mutations); authored pre-registered [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md); and completed Stage 0 zero-GPU **Tier `A+` (`canonical-table`)** control sweeps on `deepseek-chat` (`90.0%`, `225/250`) and `deepseek-reasoner` (`97.6%`, `244/250`, `783` mean tok), confirming `H1` (`0.0 pp` lookup-table penalty and monotonic `1.00× → 1.17× → 1.45× → 1.82×` table-matched compute tax).
- **2026-12-20 (`lmbench-v1.3` targeted pre-launch R1/R2 rerun-risk audit & cloud runner kit):** Dispatched two targeted pre-launch auditors (`R1` prompt/oracle/verifier, 13 findings; `R2` model-serving/chat-template/extractor/runner across all 17 ungated Phase A HF checkpoints + 46 local `cft-llm` LoRAs, 20 findings) and fixed all 33 findings before renting cloud GPUs: completed `.cftl`/`.cfta` specification prompts (unified case-insensitive namespace, decimal vs `0x...` raw integer constants, `.scratch N`, arities, `setact` polarity, `cyclic` auto-wrap, seed-aware `prompt_sha256_by_tier`), switched ALU ablation to active-lane register zeroing (`R1-05`, rescuing both live `cfta_num_20_bit_scale_diff` false negatives cleanly → `59` verified `pass → fail` / `10` `fail → pass`), exempted identity `select rd, r, r, r` register copies (`R1-08`), added `xml-think-prefilled` + empty-`<think>` / `<response>` extraction hygiene, added `--system-mode user-prefix` / `--label` / `--seed` / `--expect-reasoning` / longest-prompt preflight / HTTP 422 fail-fast / `prompt_tokens` stats, pinned `scripts/templates/smollm3_fixed.jinja`, added reusable RunPod L40S scripts (`scripts/cloud/`), and verified `lmbench-v1.3` live on DeepSeek Tier `A+` (`deepseek-reasoner` **`246/250 = 98.4%`**, `693.9` mean tok; `deepseek-chat` **`222/250 = 88.8%`**).
- **2026-12-21–22 (`lmbench-v1.3` Phase A L40S sweep complete — 28 arms · 34,250 native BF16 completions):** Completed all 15 Track A-I arms (`A0`–`A9`) and all 13 Track A-II ungated cross-family arms (`X1`–`X9b`) on RunPod Secure Cloud 48 GB L40S (`xbel1tzer1q431`, pulled locally to WSL ext4, verified **84/84 `OK`** via `SHA256SUMS.txt`, pod terminated at `$0.00/hr` with `$10.06` balance retained for Phase B). Confirmed **0 flips across all 34,250 rows** on 16-core offline CPU mechanistic replay ([`docs/phase_a_mechanistic_diagnostics.json`](docs/phase_a_mechanistic_diagnostics.json), [`docs/phase_a_reasoning_friction.json`](docs/phase_a_reasoning_friction.json)), generated 5 new Phase A publication figures, documented cross-family `<think>` frustration/affect profiles, and sealed `cft-lmbench-v1.3.1-audit` RO-Crate.
- **Next ([`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md), [`scripts/cloud/`](scripts/cloud/README.md)):**
  - **Phase B (≥80 GB cloud GPU follow-up):** Unquantized BF16 **`qwen4-35b-a3b`** full 5-tier sweep (`A, A+, B, C, D`) with full checkpoint provenance (plus optional `Olmo-3-32B-Think` / `Qwen3-Coder-30B-A3B`; deferred from Phase A because ≥30B models in native BF16 exceed 48 GB VRAM).

## License

MIT — see [LICENSE](LICENSE).

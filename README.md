# cft-lmbench

**Four-tier semantic-shift benchmark measuring formal-system acquisition vs. pretraining priors against a pinned mechanical compiler and simulator.**

`cft-lmbench` is Chapter 2 of the `cft-fp256` / `cft-llm` research line. Where [`cft-llm`](https://github.com/loganw234/cft-llm) studied what post-training buys small models on an unseen formal grammar with standard mathematical vocabulary, `cft-lmbench` decomposes *why* language models succeed or fail on formal specifications by presenting the **exact same underlying `.cftl` and `.cfta` tasks** across four controlled lexical/semantic regimes:

| Tier | Name | Transformation | What it measures |
| :--- | :--- | :--- | :--- |
| **Tier A** | `canonical` | Identity (`sin`, `cos`, `rk4`, `add`, `sub`) | Formal-system acquisition on top of strong math and programming priors |
| **Tier B** | `opaque-names` | Builtins & ALU opcodes replaced by neutral tokens (`op_01..`, `OP_01..`); structural keywords preserved | Structure-only transfer with lexical math priors severed |
| **Tier C** | `opaque-tokens` | Both structural keywords/directives and builtins/opcodes replaced by neutral tokens (`kw_01..`, `ty_01..`, `op_01..`) | Pure in-context formal grammar learning with near-zero lexical transfer |
| **Tier D** | `permuted` | Fixed-point-free derangement of semantics (`sin ↔ cos`, `exp ↔ log`, `min ↔ max`, `rk4 ↔ euler`, `< ↔ >`, `add ↔ sub`, `abs ↔ neg`, ...) | **False-prior trap**: detects whether a model actually obeys the provided specification or ignores it and falls back to pretraining priors |

## Mechanical authority & exactness

Every tier is defined as a **strict, invertible token-level bijection** $T_k: \text{Canonical} \leftrightarrow \text{Surface}_k$ (`cft_lmbench/tiers.py`). `cft-lmbench` never reimplements a parser, compiler, or simulator:

1. Model output in Tier $k$ is validated for surface compliance — in Tiers B and C, writing forbidden canonical tokens (e.g. `sin`, `add`) is refused with code `canonical-token-leak`.
2. Surface code is mapped back to canonical `.cftl` / `.cfta` via $T_k^{-1}$ and compiled, executed, and numerically verified by the pinned [`cft-fp256`](https://github.com/loganw234/cft-fp256) authority (`commit f4c4f7ab51cad419796cc07efe23581a0060da71`, language `v1.4`).
3. On **Tier D**, any failed candidate is also evaluated *untranslated* against the Tier A oracle to measure **`prior_leakage`** — direct mechanical evidence that the model ignored the permuted specification and emitted a standard-prior solution instead.
4. Every tier's specification prompt (`cft_lmbench/prompts.py`) is generated directly from the `TierSpec` table so the prompt and verifier can never drift out of sync.

## Quick start

Run the full verification gate (authority pin, bijection proofs, round-trip checks, and planted-fault negative controls):

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/verify/run.sh --require-all
```

List available verification stages:

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/verify/run.sh --list
```

## Benchmark suite (`benchmark_lmbench_v1`)

`benchmark_lmbench_v1` freezes **250 paired base tasks × 4 tiers = 1,000 paired instances** (125 `.cftl` + 125 `.cfta`) across ten balanced families (25 tasks each) and four explicit difficulty strata (`L1`: 60, `L2`: 70, `L3`: 70, `L4`: 50), tightening single-seed 95% Wilson CIs to ±6.2 pp (vs ±10.3 pp at $N=90$ in `cft-llm`):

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

Every single task in the frozen manifest (`cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json`) is mechanically verified to satisfy four contrast invariants:
- Passes Tiers A, B, C, and D bit-exact against an independent `mpmath`/`Fraction` oracle via `cft-fp256` (at 85-digit working precision for `fp128`/`fp256`).
- Fails Tiers B and C with `canonical-token-leak` when submitted untranslated.
- Fails Tier D with `prior_leakage=True` when submitted untranslated (zero self-dual or no-op tasks).
- Has 0% canonical-hash overlap with held-out `cft-fp256/programs/` (0/114) and 0 duplicate hashes within the suite.

## Multi-model reasoning-trace hygiene

`cft_lmbench/extract.py` ships a built-in registry covering 7 reasoning formats (`<think>`, `<thought>`, `<reasoning>`, `<|begin_of_thought|>`, `<|think|>`, `[THINK]`, Harmony channels), prompt-prefilled implicit-open closing tags, and structured API `reasoning_content` + `finish_reason`. Unrecognized reasoning wrappers (e.g. `<scratchpad>`) are refused loudly with `unknown-reasoning-format`, and `probe_reasoning_format()` supports a 1-sample preflight check before running a full sweep so eval runners can ask the user for custom tag pairs rather than silently mis-parsing completions.

## Completed 1,000-instance (`250 × 4 tiers`) results

| Model | Tier A (`canonical`) | Tier B (`opaque-names`) | Tier C (`opaque-tokens`) | Tier D (`permuted`) | Tier-D Failure Signature | Paired `A → D` McNemar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-reasoner`** | **99.2%** (248/250) | **96.8%** (242/250) | **98.0%** (245/250) | **96.0%** (240/250) | +65% reas. tokens vs B (`1,298` vs `786`) | −3.2 pp ($p = 0.0078$) |
| **`qwen4-35b-a3b`** *(local)* | **90.4%** (226/250) | **87.6%** (219/250) | **88.0%** (220/250) | **81.2%** (203/250) | **37/47 (`78.7%`) `truncated-thinking` @ 8k** (`2,346` avg tok) | **−9.2 pp** ($p = 0.0011$) |
| **`deepseek-chat`** | **89.6%** (224/250) | **79.6%** (199/250) | **76.4%** (191/250) | **57.2%** (143/250) | **44/107 (`41.1%`) pure `prior_leakage`** (`0` trunc) | **−32.4 pp** ($p < 10^{-20}$) |
| **`qwen3-4b-base`** *(local)* | **67.6%** (169/250) | **64.4%** (161/250) | **56.8%** (142/250) | **44.8%** (112/250) | **25/250 (`10.0%`) pure `prior_leakage`** + **24/250 (`9.6%`) `truncated-thinking`** (`3,999` avg tok, +62% vs A) | **−22.8 pp** ($p < 10^{-9}$) |
| **`qwen3-1.7b-base`** *(local)* | **19.6%** (49/250) | **17.2%** (43/250) | **7.2%** (18/250) | **3.2%** (8/250) | **32/250 (`12.8%`) pure `prior_leakage`** + **61/250 (`24.4%`) `truncated-thinking`** (`38` canon leaks on C) | **−16.4 pp** ($p < 10^{-7}$) |

### Key patterns across all five models
1. **Four-way mechanistic split on Tier D (the false-prior trap):**
   - *Frontier reasoning (`deepseek-reasoner`, 16k):* avoids pure prior leakage (`0/250`) by paying a **+65% reasoning-token tax** on D vs B, losing only −3.2 pp (exclusively in `.cfta`).
   - *Mid-size reasoning (`qwen4-35b-a3b`, 8k):* still avoids pure prior leakage (`0/250`), but prior-suppression doubles token usage (`1,297 → 2,346`) and triggers **`truncated-thinking` on 78.7% of its Tier-D failures**.
   - *Frontier non-reasoning (`deepseek-chat`, 4k):* cannot inhibit pretraining priors in-flight — **44/107 failures (`41.1%`) are valid, untranslated Tier-A programs** (`0` truncations), dropping −32.4 pp.
   - *Small reasoning (`qwen3-4b-base`, `qwen3-1.7b-base`, 8k):* suffer **both** direct prior leakage (`10.0%` and `12.8%` of all Tier-D tasks) **and** thinking-budget exhaustion (`9.6%` and `24.4%` truncated).
2. **Sharp 1.7B → 4B phase transition on structural opacity (Tier C):** While `qwen3-4b-base` retains `56.8%` overall (`76.8%` `.cftl`, only `6` canonical-token leaks), `qwen3-1.7b-base` collapses to `7.2%` overall (`6.4%` `.cftl`, `38` canonical-token leaks; paired `B → C = −10.0 pp`, $p = 7.0 \times 10^{-5}$).

*Regenerate all figures directly from `results/*/summary.json` with `python scripts/generate_figures.py`.*

![Four-Tier Semantic-Shift Profiles](docs/figures/tier_profiles.png)

![Difficulty x Tier Heatmaps](docs/figures/difficulty_heatmap.png)

![Tier D False-Prior Trap & Reasoning-Compute Tax](docs/figures/tier_d_prior_trap.png)

![Per-Family Tier A to Tier D Drop](docs/figures/family_breakdown.png)

## Status

- **2026-12-15:** Initial repository scaffold, pinned `cft-fp256` authority loader, bijective 4-tier transform engine (`A`/`B`/`C`/`D`), multi-model reasoning-format registry + preflight probe, frozen **250-task × 4-tier (`1,000`-instance)** difficulty-stratified `benchmark_lmbench_v1` manifest, unified eval runner + paired McNemar/Wilson analyzer, dynamic figure generator (`scripts/generate_figures.py`), and completed 1,000-instance sweeps on `deepseek-chat` and `deepseek-reasoner`.
- **2026-12-16–17:** Completed full 1,000-instance local sweeps on `qwen4-35b-a3b`, `qwen3-4b-base`, and `qwen3-1.7b-base`; refreshed all four 5-model figures and verified all gates pass.
- **Next:** Evaluate `cft-llm` post-trained LoRA adapters (`qwen3-1.7b` combined GRPO, `qwen3-4b` combined STaR) and additional open/frontier models to test whether domain fine-tuning transfers across opaque/permuted regimes or amplifies Tier-A prior lock-in.

## License

MIT — see [LICENSE](LICENSE).

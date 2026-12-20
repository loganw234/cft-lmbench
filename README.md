# cft-lmbench

**Four-tier semantic-shift benchmark measuring formal-system acquisition vs. pretraining priors against a pinned mechanical compiler and simulator.**

`cft-lmbench` is Chapter 2 of the `cft-fp256` / `cft-llm` research line. Where [`cft-llm`](https://github.com/loganw234/cft-llm) studied what post-training buys small models on an unseen formal grammar with standard mathematical vocabulary, `cft-lmbench` decomposes *why* language models succeed or fail on formal specifications by presenting the **exact same underlying `.cftl` and `.cfta` tasks** across four controlled lexical/semantic regimes:

| Tier | Name | Transformation | What it measures |
| :--- | :--- | :--- | :--- |
| **Tier A** | `canonical` | Identity (`sin`, `cos`, `rk4`, `add`, `sub`) | Formal-system acquisition on top of strong math and programming priors |
| **Tier B** | `opaque-names` | Builtins & ALU opcodes replaced by neutral tokens (`op_01..`, `OP_01..`); structural keywords preserved | Structure-only transfer with lexical math priors severed |
| **Tier C** | `opaque-tokens` | Both structural keywords/directives and builtins/opcodes replaced by neutral tokens (`kw_01..`, `ty_01..`, `op_01..`) | Pure in-context formal grammar learning with near-zero lexical transfer |
| **Tier D** | `permuted` | Fixed-point-free derangement of semantics (`sin ↔ cos`, `exp ↔ log`, `min ↔ max`, `rk4 ↔ euler`, `< ↔ >`, `add ↔ sub`, `abs ↔ neg`, ...) | **False-prior trap**: detects whether a model actually obeys the provided specification or ignores it and falls back to pretraining priors |
| **Tier A+** *(control)* | `canonical-table` | Identity mapping rendered with Tier-C-matched full Markdown lookup tables (`cft_lmbench/tiers.py`, `prompts.py`) | **Prompt-length / lookup-table control**: isolates table overhead from lexical stripping (plus `build_seeded_tier_spec` for seeded B/C mapping robustness) |

## Mechanical authority & exactness

Every tier is defined as a **strict, invertible token-level bijection** $T_k: \text{Canonical} \leftrightarrow \text{Surface}_k$ (`cft_lmbench/tiers.py`). `cft-lmbench` never reimplements a parser, compiler, or simulator:

1. Model output in Tier $k$ is validated for surface compliance — in Tiers B and C, writing forbidden canonical tokens (e.g. `sin`, `add`) is refused with code `canonical-token-leak`.
2. Surface code is mapped back to canonical `.cftl` / `.cfta` via $T_k^{-1}$ and compiled, executed, and numerically verified by the pinned [`cft-fp256`](https://github.com/loganw234/cft-fp256) authority (`commit cc7b5c620af6967309e54cc6b78a1221d272ec1c`, `python/` tree `8f9a480d`, language `v1.4`) under full tree/blob/index/bytecode/module-shadowing integrity checks (`cft_lmbench/authority.py`).
3. On **Tier D**, any failed candidate is evaluated *untranslated* against the Tier A oracle to measure **`prior_leakage`** (pure prior fallback), and if `not prior_leakage`, each single present Tier-D swapped pair is individually reverted to detect single-operator **`prior_slip_pair`** (`partial_prior_slip`, e.g. `add<->sub`, `rdn<->rup`, `sin<->cos`) without double-counting.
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

## Benchmark suite (`benchmark_lmbench_v1`, revision `lmbench-v1.1`)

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
- Enforces `lmbench-v1.1` audit hardening (ported from `cft-llm` RO-Crate audit Rounds 1–10): `res.status == 0` on `.cfta`, exact `.cftl` `format`/`round`/`integrator` metadata, bit-exact IEEE-754 deposits on directed-rounding and TwoSum EFT tasks (including reversed `|r0| < |r1|` and odd-mantissa midpoint-tie lanes), 6-lane permutation/sign/all-pos/all-neg `std` coverage, non-dyadic `1e-14` full-precision Newton separation, Kahan odd-tie cancellation lanes, post-fence `finish_reason="length"` refusal, unambiguous Tier-D glosses with zero leaked technical canonical tokens across all 250 user prompts, prompt-aligned backward live-opcode slicing + fail-closed dynamic opcode ablation (`cft_lmbench/requirements.py`), and a permanent 250-task Astra-style adversarial stress check (`cft_lmbench/benchmark/audit_stress.py`).

## Multi-model reasoning-trace hygiene

`cft_lmbench/extract.py` ships a built-in registry covering 7 reasoning formats (`<think>`, `<thought>`, `<reasoning>`, `<|begin_of_thought|>`, `<|think|>`, `[THINK]`, Harmony channels), prompt-prefilled implicit-open closing tags, and structured API `reasoning_content` + `finish_reason`. Unrecognized reasoning wrappers (e.g. `<scratchpad>`) are refused loudly with `unknown-reasoning-format`, and `probe_reasoning_format()` supports a 1-sample preflight check before running a full sweep so eval runners can ask the user for custom tag pairs rather than silently mis-parsing completions.

## Completed 1,000-instance (`250 × 4 tiers`) results — `lmbench-v1` (archived baseline)

| Model | Tier A (`canonical`) | Tier B (`opaque-names`) | Tier C (`opaque-tokens`) | Tier D (`permuted`) | Tier-D Failure Signature | Paired `A → D` McNemar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-reasoner`** | **99.2%** (248/250) | **96.8%** (242/250) | **98.0%** (245/250) | **96.0%** (240/250) | +65% reas. tokens vs B (`1,298` vs `786`) | −3.2 pp ($p = 0.0078$) |
| **`qwen4-35b-a3b`** *(local)* | **90.4%** (226/250) | **87.6%** (219/250) | **88.0%** (220/250) | **81.2%** (203/250) | **37/47 (`78.7%`) `truncated-thinking` @ 8k** (`2,346` avg tok) | **−9.2 pp** ($p = 0.0011$) |
| **`deepseek-chat`** | **89.6%** (224/250) | **79.6%** (199/250) | **76.4%** (191/250) | **57.2%** (143/250) | **44/107 (`41.1%`) pure `prior_leakage`** (`0` trunc) | **−32.4 pp** ($p < 10^{-20}$) |
| **`qwen3-4b-base`** *(local)* | **67.6%** (169/250) | **64.4%** (161/250) | **56.8%** (142/250) | **44.8%** (112/250) | **25/250 (`10.0%`) pure `prior_leakage`** + **24/250 (`9.6%`) `truncated-thinking`** (`3,999` avg tok, +62% vs A) | **−22.8 pp** ($p < 10^{-9}$) |
| **`qwen3-1.7b-base`** *(local)* | **19.6%** (49/250) | **17.2%** (43/250) | **7.2%** (18/250) | **3.2%** (8/250) | **32/250 (`12.8%`) pure `prior_leakage`** + **61/250 (`24.4%`) `truncated-thinking`** (`38` canon leaks on C) | **−16.4 pp** ($p < 10^{-7}$) |

### Offline `lmbench-v1 → lmbench-v1.1` verifier rescore audit

Historical `lmbench-v1` completions are preserved immutably without rewriting archived tables. Re-scoring all **5,672** saved `lmbench-v1` completions (the 5 completed 1,000-instance models above plus the paused 672-instance `qwen3-1.7b-cft-grpo` run) offline under the hardened `lmbench-v1.1` verifier produces **41 `pass → fail` flips and 0 `fail → pass` flips** (full per-item record in [`docs/v1_0_vs_v1_1_rescore_delta.json`](docs/v1_0_vs_v1_1_rescore_delta.json)):

| Model | Tier A (`v1 → v1.1`) | Tier B (`v1 → v1.1`) | Tier C (`v1 → v1.1`) | Tier D (`v1 → v1.1`) | Flips (`pass → fail`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`deepseek-reasoner`** | 99.2% → 98.8% (−1) | 96.8% → 96.8% (0) | 98.0% → 97.6% (−1) | 96.0% → 95.2% (−2) | 4 (`2` bit-exact dir-rnd, `1` dead scratch, `1` non-indexed loop) |
| **`qwen4-35b-a3b`** | 90.4% → 89.6% (−2) | 87.6% → 87.6% (0) | 88.0% → 87.6% (−1) | 81.2% → 80.4% (−2) | 5 (`2` dead scratch, `1` idempotent `repeat`, `1` bit-exact dir-rnd, `1` missing `abs(r2)`) |
| **`deepseek-chat`** | 89.6% → 89.6% (0) | 79.6% → 79.6% (0) | 76.4% → 76.0% (−1) | 57.2% → 55.2% (−5) | 6 (`4` `.cftl` rounding-mismatch, `1` bit-exact dir-rnd, `1` uninit min/max) |
| **`qwen3-4b-base`** | 67.6% → 67.2% (−1) | 64.4% → 64.0% (−1) | 56.8% → 55.2% (−4) | 44.8% → 44.0% (−2) | 8 (`5` `.cftl` rounding-mismatch, `2` FastTwoSum/broken TwoSum, `1` dead scratch) |
| **`qwen3-1.7b-base`** | 19.6% → 18.8% (−2) | 17.2% → 16.8% (−1) | 7.2% → 5.2% (−5) | 3.2% → 2.4% (−2) | 10 (`4` format, `4` rounding, `1` dummy loop, `1` TwoSum `r4=0`) |
| **`qwen3-1.7b-cft-grpo`** *(672/1k)* | 48.0% → 45.6% (−6) | 19.2% → 18.8% (−1) | 5.23% → 4.65% (−1) | — | 8 (`2` idempotent `repeat`, `2` dead scratch, `1` `status-16`, `1` fmt, `1` rnd, `1` backwards `select`) |

Every single flip is a verified defect (zero false negatives; max completed-tier shift −2.0 pp; all headline findings unchanged). All new model runs will be evaluated cleanly on **`lmbench-v1.1`**.

### Key patterns across all five models
1. **Four-way mechanistic split on Tier D (the false-prior trap):**
   - *Frontier reasoning (`deepseek-reasoner`, 16k):* avoids pure prior leakage (`0/250`) by paying a **+65% reasoning-token tax** on D vs B, losing only −3.2 pp (exclusively in `.cfta`).
   - *Mid-size reasoning (`qwen4-35b-a3b`, 8k):* still avoids pure prior leakage (`0/250`), but prior-suppression doubles token usage (`1,297 → 2,346`) and triggers **`truncated-thinking` on 78.7% of its Tier-D failures**.
   - *Frontier non-reasoning (`deepseek-chat`, 4k):* cannot inhibit pretraining priors in-flight — **44/107 failures (`41.1%`) are valid, untranslated Tier-A programs** (`0` truncations), dropping −32.4 pp.
   - *Small reasoning (`qwen3-4b-base`, `qwen3-1.7b-base`, 8k):* suffer **both** direct prior leakage (`10.0%` and `12.8%` of all Tier-D tasks) **and** thinking-budget exhaustion (`9.6%` and `24.4%` truncated).
2. **Sharp 1.7B → 4B phase transition on structural opacity (Tier C):** While `qwen3-4b-base` retains `56.8%` overall (`76.8%` `.cftl`, only `6` canonical-token leaks), `qwen3-1.7b-base` collapses to `7.2%` overall (`6.4%` `.cftl`, `38` canonical-token leaks; paired `B → C = −10.0 pp`, $p = 7.0 \times 10^{-5}$).

### Mechanistic prior-interference, failure-bucket & reasoning-friction diagnostics (`lmbench-v1.1`)

Running `python3 -B -m cft_lmbench.eval.mechanistic` across all **5,672** archived completions (exact 0-mismatch parity with `docs/v1_0_vs_v1_1_rescore_delta.json`) yields [`docs/mechanistic_diagnostics.json`](docs/mechanistic_diagnostics.json) and [`docs/reasoning_friction.json`](docs/reasoning_friction.json):

| Model | Tier-D Pass (`v1.1`) | Pure Prior Leak | Single-Op Slip (`prior_slip_pair`) | Combined Prior Share of D Fails | Tier-D `truncated_thinking` | Paired Compute Tax (95% Boot CI) | Tier B / C In-Trace Self-Catch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`deepseek-reasoner`** | 238/250 (95.2%) | 0 | **3** (`2` `rdn↔rup`, `1` `recip↔rsqrt`) | **25.0%** (3/12) | 0 | `D/B`: **1.65×** `[1.48, 1.82]` | **99.6%** / **100.0%** |
| **`qwen4-35b-a3b`** | 201/250 (80.4%) | 0 | **2** (`1` `add↔sub`, `1` `rdn↔rup`) | **4.1%** (2/49) | **36/49 (73.5%)** | `D/A`: **1.81×** `[1.59, 2.05]` | **98.3%** / **95.2%** |
| **`deepseek-chat`** | 138/250 (55.2%) | 42 | **33** (`8` `add↔sub`, `6` `sin↔cos`, `5` `min↔max`, `5` `rdn↔rup`, ...) | **67.0%** (75/112) | 0 | `D/A`: **1.30×** `[1.23, 1.37]` | *n/a (no `<think>`)* |
| **`qwen3-4b-base`** | 110/250 (44.0%) | 25 | **17** (`35/49 = 71.4%` of `.cftl` D fails!) | **30.0%** (42/140) | 24/140 (17.1%) | `D/A`: **1.62×** `[1.49, 1.78]` | **99.6%** / **97.6%** |
| **`qwen3-1.7b-base`** | 6/250 (2.4%) | 32 | **7** (`5` `rk4↔euler`, ...) | **16.0%** (39/244) | 58/244 (23.8%) | `C/A`: **1.30×** `[1.22, 1.39]` | **91.5%** / **84.8%** |
| **`qwen3-1.7b-cft-grpo`** *(672)* | — | — | — | — | — | `C/A`: **2.76×** `[2.32, 3.41]` | **58.0%** / **47.1%** *(−34 to −38 pp vs base!)* |

1. **Single-operator slips uncover 62 additional Tier-D prior failures (`add↔sub`: 11, `rdn↔rup`: 9, `sin↔cos`: 9, `min↔max`: 6, `rk4↔euler`: 6):** on `deepseek-chat`, pure leakage + single-op slips explain **67.0% (`75/112`)** of all Tier-D failures; even `deepseek-reasoner` incurs `3/12` (`25.0%`) single-op slips on Tier-D `.cfta`.
2. **Domain specialization breaks in-trace canonical self-catch:** whenever an unspecialized base model mentions a forbidden canonical token inside `<think>` on Tiers B/C, it still emits a leak-free code block `84.8%–100.0%` of the time (`qwen3-1.7b-base`: `91.5%` / `84.8%`). After canonical CFT SFT+GRPO specialization, `qwen3-1.7b-cft-grpo` drops to **`58.0%` (Tier B, 102 leaks)** and **`47.1%` (Tier C, 91 leaks)** while paying a **2.76×** paired `C/A` compute tax.

*Regenerate all 5 figures directly from `results/*/summary.json` + `docs/mechanistic_diagnostics.json` + `docs/reasoning_friction.json` with `python scripts/generate_figures.py`.*

![Four-Tier Semantic-Shift Profiles](docs/figures/tier_profiles.png)

![Difficulty x Tier Heatmaps](docs/figures/difficulty_heatmap.png)

![Tier D False-Prior Trap & Reasoning-Compute Tax](docs/figures/tier_d_prior_trap.png)

![Per-Family Tier A to Tier D Drop](docs/figures/family_breakdown.png)

![Mechanistic Prior-Interference Diagnostics](docs/figures/mechanistic_friction_and_slips.png)

## RO-Crate 1.2 archival packaging & external adversarial audits

`cft-lmbench` ships a dual-profile (`audit` + `full`) RO-Crate 1.2 packager (`cft_lmbench/rocrate/`) modeled after `cft-llm-v1.0.10-audit`, with a two-tier cryptographic manifest (`payload_manifest.json` + `crate_manifest.json`), profile-invariant `core_experiment_sha256`, vendored cold-cache offline `roc-validator` verification (zero network traffic), and a machine-enforced adversarial audit protocol (`audits/AUDIT_TEMPLATE.md`, `audits/audit_report.schema.json`, `C-01..C-08`):

```bash
# Build & validate lightweight audit crate on WSL ext4 (never /mnt/c)
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/scripts/build_rocrate.sh --profile audit --zip
```

## Status

- **2026-12-15:** Initial repository scaffold, pinned `cft-fp256` authority loader, bijective 4-tier transform engine (`A`/`B`/`C`/`D`), multi-model reasoning-format registry + preflight probe, frozen **250-task × 4-tier (`1,000`-instance)** difficulty-stratified `benchmark_lmbench_v1` manifest, unified eval runner + paired McNemar/Wilson analyzer, dynamic figure generator (`scripts/generate_figures.py`), and completed 1,000-instance sweeps on `deepseek-chat` and `deepseek-reasoner`.
- **2026-12-16–17:** Completed full 1,000-instance local sweeps on `qwen4-35b-a3b`, `qwen3-4b-base`, and `qwen3-1.7b-base`; refreshed all four 5-model figures and verified all gates pass.
- **2026-12-19:** Cross-audited `cft-lmbench` against all 10 rounds of `cft-llm-v1.0.10-audit` RO-Crate findings (including GPT-6.3 Astra's Round 9–10 closure & out-of-lane stress methodology); cut **`lmbench-v1.1`** (hardening authority integrity, `res.status == 0`, `.cftl` format/round/integrator checks, bit-exact directed rounding & TwoSum EFT with reversed and odd-tie lanes, 6-lane permutation/sign `std` & non-dyadic `pos` grids, post-fence truncation refusal, `exact_mcnemar_p` underflow fix, resume-invariant seeding, CPU-only `runner_local` imports, unambiguous Tier-D glosses, zero leaked technical canonical tokens in user prompts, and prompt-aligned backward live-opcode slicing + fail-closed dynamic opcode ablation); recorded exact offline `v1.0 → v1.1` rescore delta (`41/5,672` `pass → fail`, `0` `fail → pass`) in `docs/v1_0_vs_v1_1_rescore_delta.json`; expanded `verify/run.sh` to 11 permanent nonce-guarded stages including `audit-stress`.
- **2026-12-19 (part 2 — CPU-only mechanistic & RO-Crate 1.2 sprint):** Added Tier `A+` (`canonical-table`) prompt-length control and seeded `B`/`C` bijection builder (`tiers.py`, `prompts.py`), Tier-D single-operator `prior_slip_pair` detection (`verify.py`), authority-backed 11-bucket failure decomposition (`stats.py`), reproducible mechanistic + reasoning-friction analyzers (`eval/mechanistic.py`, `eval/friction.py`), publication figure `docs/figures/mechanistic_friction_and_slips.png`, full dual-profile (`audit` + `full`) RO-Crate 1.2 packaging & external adversarial audit kit (`cft_lmbench/rocrate/`, `audits/`, `scripts/build_rocrate.sh`), and permanent `controls-crate` negative control (12/12 stages in `verify/run.sh`).
- **Next:** Evaluate `cft-llm` post-trained LoRA adapters (`qwen3-1.7b` combined GRPO, `qwen3-4b` combined STaR), Tier `A+` controls, and additional open/frontier models cleanly on **`lmbench-v1.1`** once GPUs are free.

## License

MIT — see [LICENSE](LICENSE).

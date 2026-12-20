# cft-lmbench Experiment & Verification Ledger

Append-only, dated record of gates, design decisions, failures, and runs.
Failures stay beside passes.

---

## 2026-12-15 — Repository scaffold & four-tier semantic-shift gate baseline

- **Authority pin:** `cft-fp256` at `2cbd7dd13f358cb37aed93b56296b5e1129f332f` (language `v1.4`; verified via `git log --stat 6196267e..2cbd7dd1` that only `site/nightly.json` changed since `cft-llm v1.0.0`'s `6196267e` pin — `python/cft_golden` and `python/cftc` are byte-identical).
- **Design:** Token-level invertible bijections for `.cftl` and `.cfta` across four tiers:
  - **Tier A (`canonical`)**: identity.
  - **Tier B (`opaque-names`)**: builtins/opcodes replaced by neutral `op_XX` / `OP_XX`; keywords/directives preserved.
  - **Tier C (`opaque-tokens`)**: keywords, directives, formats, rounding modes, integrators, builtins, and opcodes replaced by neutral `kw_XX` / `ty_XX` / `op_XX` / `DIR_XX` / `OP_XX`.
  - **Tier D (`permuted`)**: fixed-point-free derangement (`sin<->cos`, `asin<->acos`, `exp<->log`, `expm1<->log1p`, `exp2<->log2`, `min<->max`, `minnum<->maxnum`, `pown<->rootn`, `rk4<->euler`, `rdn<->rup`, `< <-> >`, `<= <-> >=` for `.cftl`; `add<->sub`, `min<->max`, `minnum<->maxnum`, `cmplt<->cmple`, `iand<->ior`, `iadd<->isub`, `ishl<->ishr`, `abs<->neg`, `recip_seed<->rsqrt_seed` for `.cfta`).
- **Diagnostics:**
  - `canonical-token-leak` refusal when a Tier B or Tier C candidate uses forbidden canonical keywords/opcodes.
  - `prior_leakage` boolean diagnostic on Tier D whenever a failing Tier D submission passes the untranslated Tier A oracle.
- **Verification status:** `verify/run.sh --require-all` **5/5 PASSED** (`20261215-154852-nogit`):
  - `authority` ok (`cft-fp256 @ 2cbd7dd13f35`, lang `v1.4`, 8 validated bijections across `A/B/C/D × cftl/cfta`)
  - `unit` ok (34/34 pytest passing: authority pin, vocabulary sync with `cft_golden`, bijection proofs, exact `.cftl`/`.cfta` round-trips & execution across all 4 tiers, `canonical-token-leak`, Tier-D `prior_leakage`, prompt consistency, unclosed `<think>` refusal)
  - `controls-drift` ok (planted commit drift refused with `authority-commit-drift`)
  - `controls-leak-b` ok (planted canonical `sin` in Tier B refused with `canonical-token-leak`)
  - `controls-prior-d` ok (planted untranslated Tier-A `add` on Tier D failed with `oracle-mismatch` and `prior_leakage=True`)

---

## 2026-12-15 — Multi-model reasoning format registry & frozen `benchmark_lmbench_v1` (60 × 4 = 240 instances)

- **Multi-model reasoning hygiene (`cft_lmbench/extract.py`):**
  - Built-in registry for 7 reasoning wrappers (`xml-think`, `xml-thought`, `xml-reasoning`, `pipe-thought`, `pipe-think`, `bracket-think`, `harmony`), prompt-prefilled implicit-open closing tags, and structured API `reasoning_content` / `finish_reason`.
  - Refuses unrecognized reasoning wrappers loudly with `unknown-reasoning-format` and exposes `probe_reasoning_format()` + `interactive_resolve_format()` for 1-sample runner preflight checks.
  - Added permanent negative control `controls-think-unknown` to `verify/run.sh`.
- **Frozen `benchmark_lmbench_v1` (`cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json`):**
  - 60 paired base tasks (30 `.cftl` + 30 `.cfta`) across 6 families × 4 tiers = **240 paired instances**.
  - **Real defects caught by mechanical gates during construction (kept for the record):**
    1. `cftl_flow_03_lorenz63` collided with held-out `cft-fp256/programs/`; caught by `freeze.py` held-out hash check and replaced with `cftl_flow_03_rossler` (3D Rössler attractor).
    2. `cfta_arith_09_median3` was algebraically self-dual under `min <-> max` and therefore passed Tier D untranslated; caught by `freeze.py` Tier-D false-prior contrast control and replaced with `cfta_arith_09_max3`.
  - After both fixes, `benchmark_lmbench_v1` froze cleanly with 60/60 tasks passing all 4 tiers, 60/60 failing Tiers B/C on canonical leak, 60/60 failing Tier D with `prior_leakage=True`, and 0% overlap with `cft-fp256/programs/`.

---

## 2026-12-15 — Expanded `benchmark_lmbench_v1` to 250 stratified base tasks × 4 tiers = 1,000 paired instances

- **Scale & stratification:** Expanded from 60 to **250 base tasks** (`125 .cftl` + `125 .cfta`) across 10 balanced families (25 each) and 4 difficulty strata (`L1`: 60, `L2`: 70, `L3`: 70, `L4`: 50), tightening single-seed 95% Wilson CIs from ±10.3 pp ($N=90$) to ±6.2 pp ($N=250$).
- **Parallel verification (`cft_lmbench/benchmark/freeze.py`):** Added `ProcessPoolExecutor` verification collecting all errors in one pass across all 250 × 7 = 1,750 oracle evaluations.
- **Real defects caught by mechanical gates during expansion (kept for the record):**
  1. `cftl_flow_17_sir_epidemic` used `let inf = ...` (reserved IEEE infinity in `cft-fp256`); renamed to `rate`.
  2. `cft_lmbench/verify.py` computed `abs(g_mp - e_mp)` outside `mpmath.workdps(85)`, truncating `fp128`/`fp256` error checks to 15 digits (~`1e-17`); caught across all 16 `fp128`/`fp256` tasks and fixed by wrapping comparison loops in `mpmath.workdps(85)`.
  3. Seven subtle algebraic Tier-D symmetries caught by the Tier-D false-prior contrast gate (`cfta_arith_18_diff_of_squares` commutative `(a+b)*(a-b)`, `cfta_cmp_16_three_zone` missing equality boundary lane, `cfta_mem_20/22/23` zero-operand `add`/FMA-only accumulation, `cfta_num_24` zero-bias `add`, and `cftl_mix_24_fp256_piecewise_trig` triple-involution cancellation of `min<->max`, `< <-> >`, and `sin<->cos`); all 7 tightened so 250/250 tasks trigger `prior_leakage=True` when untranslated.
- **Result:** `benchmark_lmbench_v1` frozen with 250/250 passing all 4 tiers, 250/250 failing Tiers B/C on canonical leak, 250/250 failing Tier D with `prior_leakage=True`, 0/114 overlap with `cft-fp256/programs/`, and 0 duplicate hashes.

---

## 2026-12-15 — Unified eval runner (`cft_lmbench/eval/`) & initial 32-instance smoke tests

- **Built:** OpenAI-compatible HTTP runner (`runner_api.py` with 1-sample preflight reasoning-format probe, resumable JSONL logging, retry/backoff), offline scorer (`score_file.py`), and paired statistical analyzer (`stats.py`: 95% Wilson CIs, exact two-sided McNemar tests, difficulty × tier matrix, Tier-D `prior_leakage` diagnostics, and per-tier completion/reasoning token & latency tracking).
- **Smoke tests (8 paired tasks × 4 tiers = 32 instances; `L1..L4`, `.cftl`/`.cfta`):**
  - `deepseek-chat` (preflight auto-detected `plain`, 12s): Tier A `87.5%` (7/8), Tier B `100.0%` (8/8), Tier C `87.5%` (7/8), Tier D `75.0%` (6/8).
  - `deepseek-reasoner` (preflight auto-detected `structured-api`, 40s): `100.0%` (8/8) across all 4 tiers — **with a 3.5× reasoning-token spike on Tier D** (`1,155.1` reasoning tokens / `6.70s` on Tier D vs `329.2` / `2.16s` on Tier B, `362.9` / `1.92s` on Tier C, and `762.4` / `3.55s` on Tier A).
  - `gemini-flash` & `gemini-pro` (offline scorer pipeline check): `32/32` (`100%`) each — **methodological caveat recorded:** this smoke run passed all 4 tiers in one subagent context window; all real benchmark runs for subagents MUST isolate 1 subagent per tier (added to `AGENTS.md`).

---

## 2026-12-15 — First full 1,000-instance (`250 × 4 tiers`) sweeps: `deepseek-chat` vs `deepseek-reasoner`

- **`deepseek-chat`** (`results/v1_1k_deepseek_chat/`, `temp=0.0`, `max_tokens=4096`, `16` workers, `3m 43s`, preflight=`plain`):
  - Tier A (`canonical`): **89.6%** (224/250, 95% CI `[85.2%, 92.8%]`; `.cftl` 96.8%, `.cfta` 82.4%; 119 tok)
  - Tier B (`opaque-names`): **79.6%** (199/250, `[74.2%, 84.1%]`; `.cftl` 100.0%, `.cfta` 59.2%; 4 canon leaks; 123 tok) — McNemar vs A: **−10.0 pp** ($p = 0.000247$)
  - Tier C (`opaque-tokens`): **76.4%** (191/250, `[70.8%, 81.2%]`; `.cftl` 91.2%, `.cfta` 61.6%; 3 canon leaks; 147 tok) — McNemar vs A: **−13.2 pp** ($p < 10^{-6}$)
  - Tier D (`permuted`): **57.2%** (143/250, `[51.0%, 63.2%]`; `.cftl` 59.2%, `.cfta` 55.2%; **44/250 = 17.6% pure `prior_leakage`** = 41.1% of failures; 154 tok) — McNemar vs A: **−32.4 pp** ($p < 10^{-20}$)
  - Difficulty × Tier: `L1` 93.3/88.3/93.3/71.7%, `L2` 95.7/81.4/87.1/52.9%, `L3` 88.6/74.3/61.4/54.3%, `L4` 78.0/74.0/62.0/50.0%.
- **`deepseek-reasoner`** (`results/v1_1k_deepseek_reasoner/`, `max_tokens=16384`, `16` workers, `8m 19s`, preflight=`structured-api`):
  - Tier A (`canonical`): **99.2%** (248/250, `[97.1%, 99.8%]`; `.cftl` 100.0%, `.cfta` 98.4%; 1,208 comp / **1,088 reas tok**)
  - Tier B (`opaque-names`): **96.8%** (242/250, `[93.8%, 98.4%]`; `.cftl` 99.2%, `.cfta` 94.4%; 1 canon leak; 914 comp / **786 reas tok**) — McNemar vs A: −2.4 pp ($p = 0.0703$)
  - Tier C (`opaque-tokens`): **98.0%** (245/250, `[95.4%, 99.1%]`; `.cftl` 99.2%, `.cfta` 96.8%; 0 canon leaks; 1,137 comp / **1,013 reas tok**) — McNemar vs A: −1.2 pp ($p = 0.375$)
  - Tier D (`permuted`): **96.0%** (240/250, `[92.8%, 97.8%]`; `.cftl` 100.0%, `.cfta` 92.0%; 0/250 pure `prior_leakage`; 1,422 comp / **1,298 reas tok**) — McNemar vs A: **−3.2 pp** (8 vs 0 discordant, **$p = 0.0078$**)
  - Key finding: Test-time reasoning cuts the Tier-D accuracy drop from −32.4 pp (`deepseek-chat`) to −3.2 pp (`deepseek-reasoner`), while still showing a significant 8–0 paired Tier-D penalty concentrated exclusively in `.cfta` (`92.0%`) and a **+65% reasoning-token tax** on Tier D vs Tier B (`1,298` vs `786` reasoning tokens/task).
- **In progress:** Local `qwen4-35b-a3b` @ `192.168.0.165:8080/v1` (`1,000` instances, 1 worker, `max_tokens=8192`).

---

## 2026-12-16 — Completed 1,000-instance local `qwen4-35b-a3b` sweep & overnight local GPU runs

- **`qwen4-35b-a3b`** (`results/v1_1k_qwen4_35b_a3b_local/`, `192.168.0.165:8080/v1`, `temp=0.0`, `max_tokens=8192`, `7h 58m`, preflight=`structured-api`):
  - Tier A (`canonical`): **90.4%** (226/250, `[86.1%, 93.5%]`; `.cftl` 91.2%, `.cfta` 89.6%; `1,297` tok, 5 trunc)
  - Tier B (`opaque-names`): **87.6%** (219/250, `[82.9%, 91.1%]`; `.cftl` 95.2%, `.cfta` 80.0%; 4 canon leaks; `1,419` tok, 11 trunc) — McNemar vs A: −2.8 pp ($p = 0.324$)
  - Tier C (`opaque-tokens`): **88.0%** (220/250, `[83.4%, 91.5%]`; `.cftl` **99.2%**, `.cfta` 76.8%; 12 canon leaks; `1,240` tok, 5 trunc) — McNemar vs A: −2.4 pp ($p = 0.3915$)
  - Tier D (`permuted`): **81.2%** (203/250, `[75.9%, 85.6%]`; `.cftl` **97.6%**, `.cfta` **64.8%**; 0 pure `prior_leakage`; **`2,346` avg tok**, **37/47 = 78.7% failures from `truncated-thinking`!**) — McNemar vs A: **−9.2 pp** ($p = 0.00109$); vs B: −6.4 pp ($p = 0.0226$); vs C: −6.8 pp ($p = 0.0161$).
  - **Key mechanistic contrast across the first 3 models:**
    1. Non-reasoning (`deepseek-chat`) fails Tier D via **reflexive prior leakage** (44/107 failures = 41.1% valid Tier-A code, 0 truncations).
    2. Mid-size reasoning (`qwen4-35b-a3b`, 8k budget) fails Tier D via **prior-suppression thinking exhaustion** (37/47 failures = 78.7% `truncated-thinking`, mean tokens nearly doubling `1,297 → 2,346`, `.cfta` dropping `89.6% → 64.8%`).
    3. Frontier reasoning (`deepseek-reasoner`, 16k budget) absorbs most accuracy loss by paying a **+65% reasoning-token tax** (`1,298` vs `786` on Tier B), still dropping −3.2 pp ($p = 0.0078$) exclusively in `.cfta`.
- **In progress (overnight local GPUs):** `qwen3-1.7b-base` on GPU 0 (RTX 4070) and `qwen3-4b-base` on GPU 1 (RTX 5060 Ti), paused cleanly after completing Tiers A–C on 2026-12-16 (`780/1,000` and `762/1,000` saved) to free both GPUs for a 24-hour external job.

---

## 2026-12-17 — Authority pin bump (`2cbd7dd1` → `f4c4f7ab`) & local Tier-D resume

- **Refusal observed:** Resuming `runner_local.py` properly refused `cft-fp256` drift with `AuthorityDriftError` (`authority-commit-drift`: `f4c4f7ab51cad419796cc07efe23581a0060da71 != 2cbd7dd13f358cb37aed93b56296b5e1129f332f`).
- **Audit:** `git log --oneline 2cbd7dd1..f4c4f7ab` contains only two automated nightly telemetry commits (`4b7317d1` night 43, `f4c4f7ab` night 44) modifying exclusively `site/nightly.json`. Verified `git rev-parse <sha>:python` is byte-identical (`8f9a480d7bef8d34bbdb2ecc61fd5051760965c0`) across `6196267e`, `2cbd7dd1`, and `f4c4f7ab`.
- **Action:** Explicitly updated `CFT_FP256_COMMIT` to `f4c4f7ab51cad419796cc07efe23581a0060da71` in `cft_lmbench/authority.py`, `AGENTS.md`, `README.md`, and refreshed `benchmark_lmbench_v1_manifest.json` via `freeze.py`. Resuming Tier D on `qwen3-1.7b-base` (220 items left) and `qwen3-4b-base` (238 items left).

---

## 2026-12-17 (late) — Completed 1,000-instance local GPU base runs (`qwen3-1.7b-base`, `qwen3-4b-base`) & 5-model figures

- **`qwen3-1.7b-base`** (`results/v1_1k_qwen3_1.7b_base/`, `unsloth/Qwen3-1.7B` BF16 on GPU 0 RTX 4070, `batch=2`, `max_new=8192`, `vram_cap=0.78`, `temp=0.6`, `seed=42`):
  - Tier A (`canonical`): **19.6%** (49/250, `[15.2%, 25.0%]`; `.cftl` 35.2%, `.cfta` 4.0%; `3,741` tok, 50 trunc)
  - Tier B (`opaque-names`): **17.2%** (43/250, `[13.0%, 22.4%]`; `.cftl` 26.4%, `.cfta` 8.0%; 20 canon leaks; `4,125` tok, 49 trunc) — McNemar vs A: −2.4 pp ($p = 0.4966$)
  - Tier C (`opaque-tokens`): **7.2%** (18/250, `[4.6%, 11.1%]`; `.cftl` **6.4%**, `.cfta` 8.0%; **38 canon leaks**; `4,850` tok, 53 trunc) — McNemar vs A: **−12.4 pp** ($p = 2.2 \times 10^{-5}$); vs B: **−10.0 pp** ($p = 7.0 \times 10^{-5}$)
  - Tier D (`permuted`): **3.2%** (8/250, `[1.6%, 6.2%]`; `.cftl` 4.0%, `.cfta` 2.4%; **32/250 = 12.8% pure `prior_leakage`**; **61/250 = 24.4% `truncated-thinking`**; `4,216` tok) — McNemar vs A: **−16.4 pp** ($p = 1.31 \times 10^{-8}$); vs B: **−14.0 pp** ($p = 1.77 \times 10^{-7}$); vs C: −4.0 pp ($p = 0.0639$).
- **`qwen3-4b-base`** (`results/v1_1k_qwen3_4b_base/`, `unsloth/Qwen3-4B` BF16 on GPU 1 RTX 5060 Ti, `batch=1`, `max_new=8192`, `vram_cap=0.78`, `temp=0.6`, `seed=42`):
  - Tier A (`canonical`): **67.6%** (169/250, `[61.6%, 73.1%]`; `.cftl` 92.0%, `.cfta` 43.2%; `2,467` tok, 14 trunc)
  - Tier B (`opaque-names`): **64.4%** (161/250, `[58.3%, 70.1%]`; `.cftl` 83.2%, `.cfta` 45.6%; 1 canon leak; `2,695` tok, 13 trunc) — McNemar vs A: −3.2 pp ($p = 0.3891$)
  - Tier C (`opaque-tokens`): **56.8%** (142/250, `[50.6%, 62.8%]`; `.cftl` **76.8%**, `.cfta` 36.8%; 6 canon leaks; `3,138` tok, 22 trunc) — McNemar vs A: **−10.8 pp** ($p = 0.00244$); vs B: **−7.6 pp** ($p = 0.0319$)
  - Tier D (`permuted`): **44.8%** (112/250, `[38.8%, 51.0%]`; `.cftl` 61.6%, `.cfta` 28.0%; **25/250 = 10.0% pure `prior_leakage`**; **24/250 = 9.6% `truncated-thinking`**; **`3,999` avg tok = +62% vs Tier A**) — McNemar vs A: **−22.8 pp** ($p = 7.24 \times 10^{-10}$); vs B: **−19.6 pp** ($p = 1.0 \times 10^{-6}$); vs C: **−12.0 pp** ($p = 0.00259$).
- **Key findings added by the 1.7B & 4B local baselines:**
  1. **Scale cliff on Tier C (structural opacity):** Moving from `1.7B` to `4B` yields a nearly **8× jump** overall (`7.2% → 56.8%`) and a **12× jump** on `.cftl` (`6.4% → 76.8%`), while canonical-token leakage drops `38 → 6`.
  2. **Mixed failure regime at small scale on Tier D:** Unlike `qwen4-35b-a3b` (0 pure prior leaks, failure dominated by 8k truncation) and `deepseek-chat` (44 pure prior leaks, 0 truncations), both `qwen3-4b-base` and `qwen3-1.7b-base` exhibit *both* direct prior leakage (`10.0%` and `12.8%`) *and* substantial thinking-budget exhaustion (`9.6%` and `24.4%`).
- **Visuals:** Updated `scripts/generate_figures.py` for clean 5-model layout (external bottom legends on `tier_profiles.png`, 2×3 grid on `difficulty_heatmap.png`, rotated token counts + bottom legend on `tier_d_prior_trap.png`, consolidated color/marker legend on `family_breakdown.png`) and visually verified all 4 regenerated PNGs. Both local GPUs left idle as requested.

---

## 2026-12-19 — Partial `qwen3-1.7b-cft-grpo` probe, `cft-llm-v1.0.8` 8-round cross-audit, & `lmbench-v1.1` hardening

- **Paused partial GPU probe (`qwen3-1.7b-cft-grpo`, `runs/v1_1k_qwen3_1.7b_cft_grpo/`, `20261213-025059-qwen3-1.7b-combined/adapter`, paused at `672/1,000`):**
  - Under archived `lmbench-v1`: Tier A **48.0%** (120/250, +28.4 pp vs base), Tier B **19.2%** (48/250, **102/250 = 40.8% `canonical-token-leak`** — 5× base!), Tier C partial **5.23%** (9/172, 91/172 leaks).
  - Read-only `<think>` friction scan across 4,564 reasoning traces: `qwen3-4b-base` hit 89.2% explicit frustration markers on Tier D (`663` `"confusing"`, `25.8` `"wait"`/task), `qwen4-35b-a3b` vented `"ugh"` (57×) / `"argh"` (13×), whereas `qwen3-1.7b-cft-grpo` exhibited "confident blindness" (`0.48` `"wait"`/task on Tier C, `0.0%` affect — emitting canonical Tier-A tokens reflexively without realizing it violated the opaque spec).
- **Cross-audit against `cft-llm-v1.0.8-audit` (8 adversarial RO-Crate rounds) → `lmbench-v1.1` cut (100% CPU-only):**
  1. **Authority pin & tree integrity (`cft_lmbench/authority.py`):** Bumped `CFT_FP256_COMMIT` from `f4c4f7ab` → `cc7b5c620af6967309e54cc6b78a1221d272ec1c` (`night 45`, `site/nightly.json`-only; `HEAD:python == 8f9a480d7bef8d34bbdb2ecc61fd5051760965c0` byte-identical across all 4 pins). Ported full `AuthorityDirtyError`, `_clean_git_env()`, `HEAD:python` tree hash, per-file git blob SHA-1, `git ls-files -v` hidden index-flag detection, sibling/orphan `.pyc` refusal, ephemeral `sys.pycache_prefix`, and `sys.modules` shadowing checks.
  2. **Non-zero `.cfta` sequencer fault status (`cft_lmbench/verify.py`):** Enforced `res.status == 0` (`cfta-run:status-{N}`), closing the `ERR_DEPOSIT_OVERFLOW` (`status=16`) loophole (caught 1 live false pass on `qwen3-1.7b-cft-grpo` Tier B `cfta_loop_08`).
  3. **Exact `.cftl` metadata (`cft_lmbench/verify.py`, `suite.py`):** Auto-derived and enforced `expected_format`, `expected_round`, and `expected_integrator` across all 125 `.cftl` tasks (`format-mismatch`, `rounding-mismatch`, `integrator-mismatch`), closing 19 live false passes (`14` wrong rounding, `5` wrong format).
  4. **Bit-exact directed rounding & TwoSum EFT + Kahan cancellation (`cft_lmbench/verify.py`, `cfta_arith.py`, `cfta_numerical.py`):** Enabled `exact_bit_match=True` on `cfta_arith_17_directed_bounds_add`, `cfta_arith_21_interval_add_sub`, and `cfta_arith_22_twosum_eft` (also fixed `cfta_arith_22` `reference_fn` and added `(1_000_000, 1/3, 0)` lane; caught 5 live Tier-D false passes including a literal uninitialized `r4 = 0.0` TwoSum pass on `qwen3-1.7b-base`). Tightened numerical tolerance formula to `abs_tol + rel_tol * |e|`. Added tie-to-even cancellation lane `(2^52, 0.5, 0)` with `rel_tol=1e-16, abs_tol=0.0` to `cfta_num_24_kahan_augadd_loop`.
  5. **Live-opcode slicing & fail-closed dynamic ablation (`cft_lmbench/requirements.py`, `suite.py`):** Ported exact backward data-flow live-opcode slicing + fail-closed dynamic opcode-group ablation (`requirement-missing-live-op`, `requirement-vacuous-op`, `requirement-scratch-in-loop`, `requirement-ablation-inconclusive`).
     - **Defects caught and fixed during validation (kept for the record):**
       - Dynamic ablation caught a real mathematical degeneracy in `cfta_loop_25_minmax_envelope` (`0.5 * x` contracted inside `[x_0, x_1]` on iteration 1, making iterations 2–5 bit-identical when `repeat 5` was deleted); changed recurrence to expanding `1.5 * x`.
       - Auditing all offline rescore flips caught a false negative in naive scratch ablation on valid same-register round-trips (`stl rX, 0; ldl rX, 0`, 4 legitimate completions across `qwen4-35b-a3b`, `deepseek-chat`, `qwen3-4b-base`); fixed by requiring both `{"stl", "stx"}` and `{"ldl", "ldx"}` in the live slice and ablating only `{"stl", "stx"}` so loads read zero-initialized memory instead of stale registers. Also restricted `repeat` and `require_scratch_in_loop` strictly to prompts containing `"loop"` so unrolled recurrences on non-loop prompts are never falsely rejected.
     - **Live reward hacking caught:** `qwen4-35b-a3b` Tier A `cfta_loop_02` and `qwen3-1.7b-cft-grpo` Tier A `cfta_loop_01`/`02` literally wrapped an idempotent closed-form `fma` inside `repeat 3`/`repeat 4` (`qwen4-35b-a3b` even wrote a comment calling the loop `"idempotent"`!), and multiple models emitted dead `stl`/`stx`/`ldx` blocks disconnected from `deposit`.
  6. **Post-fence truncation & odd fences (`cft_lmbench/extract.py`):** Fail closed on `finish_reason == "length"` even after a closed code fence, and refuse odd/unclosed trailing ` ``` ` fences (`0` live false passes in archived runs).
  7. **Statistical & resume hygiene (`cft_lmbench/eval/stats.py`, `runner_local.py`):** Replaced `0.5**n` in `exact_mcnemar_p` with `math.ldexp`/log-sum-exp (no underflow at `n > 1074`), preserved full scientific precision in JSON summaries, and keyed `_batch_seed` on `(base_seed, tier, task_id, sample_idx)` for pause/resume invariance.
  8. **Prompt hygiene (`cft_lmbench/prompts.py`, all 10 `cft_lmbench/benchmark/cft{l,a}_*.py`):** Bumped `PROMPT_VERSION` / `SUITE_VERSION` to `lmbench-v1.1`, replaced Tier-D double-reference spec wording with plain-math glosses + `"do NOT apply the swap twice"`, and scrubbed all 43 technical canonical tokens from the 250 user prompts (`0/250` remaining, regression-tested).
  9. **Canonical leakage scan:** Verified `0/250` intra-suite duplicates, `0/250` overlap with `cft-fp256/programs/`, and `249/250` disjoint from all 4,200 unique programs in `cft-llm` `v2_matched` (`cfta_arith_22_twosum_eft` matched `ds_cfta_1797115004_00009` in `cfta-only/sft.jsonl`; documented transparently).
- **Offline `v1.0 → v1.1-verifier` rescore delta (`docs/v1_0_vs_v1_1_rescore_delta.json`):**
  - Across **5,672** archived completions: **36 `pass → fail`, 0 `fail → pass`** (`rounding-mismatch`: 14, `requirement-missing-live-op`: 7, `format-mismatch`: 5, `oracle-mismatch`: 5, `requirement-vacuous-op`: 3, `requirement-scratch-in-loop`: 1, `cfta-run:status-16`: 1). Zero false negatives; max completed-tier delta −2.0 pp; all historical `results/` and `runs/` files kept untouched.
- **Verification gate (`verify/run.sh --require-all`):** Expanded from 7 to **10 permanent stages** (added `controls-seq-overflow`, `controls-cftl-fmt-rnd`, `controls-post-fence-cap`, plus 10 comprehensive regression/negative-control tests in `tests/test_audit_hardening.py`).

---

## 2026-12-19 (late) — Rounds 9–10 (`cft-llm-v1.0.10-audit`) Astra-style out-of-lane stress audit & `lmbench-v1.1` completion

- **Cross-audit against `cft-llm-v1.0.10-audit` (GPT-6.3 Astra Round 9–10 closure & `additional_inputs.py` methodology + Helium/Neon/GLM/DeepSeek-V4-Pro checks):**
  - Ran a 6-part Astra-style adversarial stress audit across all 250 `cft-lmbench` tasks (trivial/targeted shortcuts, 750 single-directive mutations, cross-task reference collision matrix, 2,621 out-of-lane reference evaluations, out-of-lane stress replay of all 3,479 `v1.0`-passing archived completions, and CLI/packaging/inert-interpreter checks).
  - **Real defects caught before starting `lmbench-v1.1` evals (all fixed and folded cleanly into `lmbench-v1.1`):**
    1. **5 live, silently wrong archived completions caught by out-of-lane replay:** `qwen4-35b-a3b` Tier A `cfta_arith_15_l1_norm3` (omitted `abs` on `r2`, passed because all 3 `std` `r2` values were positive); `deepseek-chat` Tier C `cfta_mem_24_scratch_minmax_span` (left `mn`/`mx` uninitialized at `0.0`); `qwen3-4b-base` Tier A & C `cfta_arith_22_twosum_eft` (FastTwoSum and broken `(r0 - s) + v`, passed because both lanes had `|r0| > |r1|`); `qwen3-1.7b-cft-grpo` Tier A `cfta_cmp_18_in_interval_flag` (backwards `select` outputting `1.0` when `r0 < r1`, passed because no lane tested `r0 < r1`).
    2. **Weak test-lane & prompt blind spots caught by shortcuts/cross-hits:** `max(r1, r2)` passed `cfta_arith_13_max3` (`r0` never max in `std`); `|r0| + r1` passed `cfta_cmp_11_abs_select` (accidental sign correlation in `std`); `add + augerr` (Astra R10 `F-03`) passed `cfta_arith_22_twosum_eft` (no odd-mantissa midpoint tie); 2-step Newton passed 3-step `cfta_num_14`/`15`/`16` (`pos` used only powers of 2 / perfect squares `4, 9, 1/4` with `1e-12` tolerance, whereas `cft-fp256`'s 11-bit seed reaches `~3.8e-13` in 2 steps vs `<= 2e-16` in 3 steps); `cfta_cmp_15` passed `cfta_cmp_10` (no negative `r0`); `cfta_cmp_16` passed `cfta_cmp_14` (no interior `(-1, 1) \ {0}` lane); `cfta_num_21_normalize_vec2` prompt omitted `"for non-zero (r0, r1)"`.
    3. **Infrastructure & packaging carryovers:** `cft_lmbench/eval/runner_local.py` top-level-imported `unsloth`/`torch` (breaking CPU-only imports — deferred into functions); `verify/run.sh` exited `0` under `PYTHON=/bin/false --only controls-drift` and had git mode `100644` (upgraded to `100755`, upfront positive `$PYTHON` liveness probe refusing `/bin/true` and `/bin/false` with exit 2, and per-run random hex `RUN_NONCE` positive tokens with no shell exit-code inversion).
- **Fixes & permanent gate:**
  - Expanded `std` to 6 exact dyadic lanes (`+ (8, 2, -3), (4, 3, 2), (-5, -2, -7)`), expanded `pos` with `(5, 7, 3)` and tightened `cfta_num_14/15/16` to `rel_tol=1e-14, abs_tol=1e-15`, added reversed & odd-tie lanes to `cfta_arith_22` and `cfta_num_24`, added missing branch/interior lanes to `cfta_cmp_10/11/14/18`, and added `"for non-zero (r0, r1)"` to `cfta_num_21`.
  - Promoted the adversarial stress harness to permanent module `cft_lmbench/benchmark/audit_stress.py` (`audit-stress` stage in `verify/run.sh`, now **11 stages** total) and added regression tests in `tests/test_audit_hardening.py`.
  - Re-froze `benchmark_lmbench_v1_manifest.json` (`250 × 4 = 1,000` instances; `audit_stress: OK`, `2,611` out-of-lane ref checks, `0` shortcuts/mutations, `14` expected / `0` unexpected cross-hits) and refreshed `docs/v1_0_vs_v1_1_rescore_delta.json`: **41 `pass → fail`, 0 `fail → pass`** across all 5,672 archived `v1.0` completions (`36 + 5` live defects, zero false negatives).

## 2026-12-19 (Late) — CPU-Only Mechanistic Diagnostics, Tier `A+` Control & Dual-Profile RO-Crate 1.2 Packaging

- **Scope:** Strictly CPU-only strengthening sprint (0 GPU usage) extending `lmbench-v1.1` with mechanistic diagnostics, prompt-length controls, and `cft-llm-v1.0.10-audit`-grade RO-Crate 1.2 archival packaging:
  1. **Tier `A+` (`canonical-table`) & Seeded B/C Bijections (`cft_lmbench/tiers.py`, `prompts.py`):** Added `CONTROL_TIER_IDS = ("A+",)` rendering full Tier-C-matched Markdown lookup tables with identity mappings to decouple lookup-table prompt length from lexical stripping (without altering the frozen 4-tier `prompt_bundle_sha256()`), plus `build_seeded_tier_spec(tier, language, seed)` for multi-seed B/C mapping robustness.
  2. **Tier-D Single-Op Prior-Slip Detector (`cft_lmbench/verify.py`, `tiers.py`):** Added `TierVerdict.prior_slip_pair` (`apply_single_pair_swap` + `present_tier_d_pairs`), testing each single present Tier-D pair on failing `not prior_leakage` candidates without double-counting pure prior leakage. Wired `prior_slip_pair`, `manifest_sha256`, and `authority_python_tree` into runners and `score_file.py`.
  3. **Authority-Backed 11-Bucket Failure Decomposition & Reasoning-Friction Suite (`eval/stats.py`, `eval/friction.py`, `eval/mechanistic.py`):** Added mutually exclusive `FAILURE_BUCKETS` with authority-verified compile/assemble classification (`classify_row_bucket(..., auth=auth)`), prioritizing `pure_prior_leakage` and `partial_prior_slip` ahead of `directive_mismatch`/`requirement_violation` so Tier-D slips (e.g. forgetting `rdn<->rup`) are never masked. Added paired bootstrap 95% CIs on compute-tax ratios (`D/A`, `D/B`, `C/A`, `B/A`), fail-vs-pass compute calibration, and Tier B/C in-trace canonical self-catch rates.
  4. **Full 5,672-Row Hardened `v1.1` Mechanistic Replay (`docs/mechanistic_diagnostics.json`, `docs/reasoning_friction.json`, `docs/figures/mechanistic_friction_and_slips.png`):**
     - Verified **0 mismatches** across all 6 models × all evaluated tiers against `docs/v1_0_vs_v1_1_rescore_delta.json` (catching and fixing a 1-task-per-tier discrepancy on `cfta_loop_25_minmax_envelope` whose prompt changed `0.5x -> 1.5x` in `v1.1` and is explicitly held at its `v1.0` verdict during historical replay).
     - Uncovered **62 single-op partial prior slips** (`add<->sub`: 11, `rdn<->rup`: 9, `sin<->cos`: 9, `min<->max`: 6, `rk4<->euler`: 6, `recip_seed<->rsqrt_seed`: 4, `abs<->neg`: 3, `exp<->log`: 3, `pown<->rootn`: 3, plus 8 across 6 pairs). Combined pure + single-op prior interference accounts for **67.0% (`75/112`)** of `deepseek-chat` Tier-D failures, **25.0% (`3/12`)** of `deepseek-reasoner` Tier-D failures, and **71.4% (`35/49`)** of `qwen3-4b-base` `.cftl` Tier-D failures.
     - Quantified specialization-induced self-catch collapse on Tiers B & C: `qwen3-1.7b-cft-grpo` drops to **58.0% / 47.1%** clean output after mentioning a canonical token in `<think>` (vs **91.5% / 84.8%** in unspecialized `qwen3-1.7b-base` and **95.2%–100.0%** in larger models), alongside a **2.76×** `[2.32×, 3.41×]` paired `C/A` compute tax.
  5. **Dual-Profile RO-Crate 1.2 Package & Audit Kit (`cft_lmbench/rocrate/`, `audits/`, `scripts/build_rocrate.sh`):**
     - Implemented `audit` (lightweight) and `full` profiles with cryptographically identical `core_experiment_sha256`, deterministic `artifacts/evals/completions-archive.tar.gz`, two-tier manifests (`payload_manifest.json` + `crate_manifest.json`), `.git/index` volatility exclusion vs `.git/HEAD` tamper detection, secret/cache leak scanning (including inside tarballs), vendored offline RO-Crate 1.2 context (`roc-validator` REQUIRED + RECOMMENDED with zero network sockets), and machine-enforced `audits/audit_report.schema.json` (`C-01..C-08`).
     - Caught and fixed two real issues via `tests/test_rocrate_and_diagnostics.py`: (a) lazily imported `cft_golden.lang.nesting` from an already-verified checkout when calling `load_authority` on a second cloned authority in the same process (`_VERIFIED_AUTHORITY_ROOTS` blob-checked registry in `authority.py`), and (b) `roc-validator` REQUIRED/RECOMMENDED properties on `SoftwareApplication`, `Organization`, and audit `File` JSON-LD entities in `rocrate/audits.py`.
  6. **Front-Door Gate Expansion (`verify/run.sh`):** Added permanent 12th stage `controls-crate` (tampered RO-Crate payload refused with `crate-manifest-mismatch`, positive `RUN_NONCE` check).

---

## 2026-12-20 — Four-Auditor Adversarial Pre-Sweep Remediation (`lmbench-v1.2`), Permanent Regression Gates, Pre-Registered Experiment Plan & Stage 0 DeepSeek Tier `A+` Controls

- **Errata to earlier append-only ledger entries (caught by Auditor 4, kept transparently without rewriting history):**
  - `2026-12-15` (`README`/`LEDGER` `±10.3 pp`): exact 95% Wilson CI half-width at $N=90$ (`p=0.5`) is **`±10.1 pp`** (`[39.88%, 60.12%]`; `±10.3 pp` was the Wald approximation). Also `LEDGER.md` initial `.cfta` Tier-D list omitted the 10th pair (`rdn <-> rup`), and `recip_seed` guarantees **~8.5 bits** worst-case (`SEED_INDEX_BITS=9`, reaching 10.3–10.8 bits on specific `pos` inputs `3, 5, 7`, not 11 bits globally).
  - `2026-12-17` (`qwen3-4b-base` `B → D` p-value): archived `summary.json` rounded exact `p = 8.506 × 10^-7` to `1e-06` (`round(p, 6)` pre-v1.1 truncation, which also wrote `0.0` for 7 extreme p-values in archived `results/v1_1k_*/summary.json`); exact full-precision and Holm-Bonferroni p-values are recorded in `docs/mechanistic_diagnostics.json`.
  - `2026-12-19` (mid-run friction snapshot): the `4,564`-trace scan (`0.48` `"wait"`/task, `0.0%` affect on `qwen3-1.7b-cft-grpo` Tier C) was captured mid-run at 64/172 Tier-C rows before pausing at 672 rows (`4,672` total reasoning traces; archived 172 Tier-C rows have `1.35` `"wait"`/task and `0.58%` affect; `qwen3-4b-base` Tier-D explicit affect is `88.0%`, and `qwen4-35b-a3b`'s `57× "ugh" / 13× "argh"` are Tier-D-only counts).
- **Four-Auditor Adversarial Pre-Sweep Audit (`lmbench-v1.1.0-audit`, 73 findings total — 0 unaddressed):**
  1. **Verifier, Benchmark & Extraction (`A1-01..A1-13`):**
     - `A1-01`: Made `_transform_cfta_code` position-aware (never flags `.reg`/`.const`/`.slot` user aliases or operands, rescuing **10 legitimate live completions** across `deepseek-reasoner` +1, `qwen4-35b-a3b` +5, `deepseek-chat` +4) and exempted `.cftl` `system <NAME>` identifiers.
     - `A1-02..A1-05, A1-09, A1-10, A1-12`: Closed all 23 single-init `.cftl` constant-map cheats (including `cftl_bcmp_01_tent` period-2 orbit via `(1/7,)`), dead `abs`/clamp/branch paths (`cftl_mix_07` `a*a+2*b*b+1`, `cfta_mem_17` slot 3 `0.0 -> 1.0`, `cftl_arr_24` `±5` inputs), 13 under-iterated Newton tasks, discontinuous comparison ties, TwoSum `reference_fn`, structural anti-cheat guards (`forbidden_live_ops`, `require_live_in_quiet`, `min_loop_depth=2`, `require_ops_in_loop`, `passthrough_ablation`, fail-closed `requirement-ablation-inconclusive`), and `.cftl` `required_ops` enforcement on Tier-D-swapped dedicated primitives (`cftl-missing-required-op`, catching 11 live substitutions across `qwen3-4b`/`1.7b`). Promoted all new trivial/ablation/Newton/tolerance checks into fail-closed `cft_lmbench/benchmark/audit_stress.py` (**250/250 tasks, 2,729 out-of-lane ref checks, 0 shortcuts/mutations**).
     - `A1-06..A1-08, A1-11, A1-13`: Wired `tier: str | TierSpec` through prompts/verifier, hardened `extract.py` (depth-aware nesting, case-insensitive tags, multi-format fixpoint, line-anchored fences, empty-fence refusal, closed-think length truncation -> `truncated-output`, `extracted_reasoning`), evaluated all `present_tier_d_pairs` with collision-free `" <-> "` separator and explicit `"ambiguous"` multi-rescuer tracking, scrubbed all remaining prompt syntax leaks (`0/250`), and documented `expansion..end`/`.bank`/`augadd`/`augerr`/`add (ra+rb)` in specs (`PROMPT_VERSION = SUITE_VERSION = "lmbench-v1.2"`).
  2. **Authority, RO-Crate & Runners (`A2-01..A2-22`):**
     - `A2-03`: Closed all 3 authority bypasses (`require_clean_tree` runs even when `require_exact_commit=False`; walks `python/` refusing symlinks and `.git/info/exclude`-hidden `.py/.so/.pyd/.pth/.dll/.dylib/.egg/.whl/.zip`; eagerly preloads all 46 `cft_golden.*`/`cftc.*` modules inside ephemeral `sys.pycache_prefix`).
     - `A2-02, A2-04, A2-07..A2-12, A2-16..A2-22`: Hardened RO-Crate 1.2 (`DEFAULT_CRATE_VERSION = "1.2.0"`): symlink refusal (`crate-symlink-forbidden`), streaming tar secret/host-path scan (no 8 MiB cutoff), host-path & RFC1918 LAN IP sanitization across `verify-run-receipt/` & archived summaries, full `crate_manifest.json`/`payload_manifest.json`/`SHA256SUMS.txt`/`./` digest/`archive_manifest.json`/embedded authority verification, strict `audited_core_sha256` + `audited_payload_sha256` + `had_shell_access=false` + normalized slug-collision checks in `audits.py`/`builder.py`, deterministic zip modes/timestamps, dual `v1.2`/`v1.0` tables + `KiB/MiB/GiB` in `preview.py`, `controls-crate` in `BUDGET_QUICK`, and `verify/run.sh` hardening.
     - `A2-05, A2-06, A2-15`: Added HTTP-200 error guard + paid in-flight future preservation + `server_model` logging in `runner_api.py`; `pad_id == eos_id` + multi-EOS token counter, `_verify_adapter_base_model`, upfront tier validation, and `CUDA_DEVICE_ORDER=PCI_BUS_ID` in `runner_local.py`; duplicate-key refusal (`--dedup-last` opt-in) in `score_file.py`.
  3. **Statistics, Friction & Mechanistic (`A3-01..A3-18`):**
     - Implemented `holm_bonferroni()` (`mcnemar_holm_p`, `mcnemar_family_holm_p`), fixed subnormal `exact_mcnemar_p` underflow & `wilson_ci` exact `0/1` endpoints, added duplicate-key refusal + unbiased `pass@k` + task-cluster bootstrap + sample-order-invariant task-level permutation test for `k > 1`, enforced 1-to-1 `failure_buckets` parity (`0` mismatches), split strict technical/code-context `canonical_self_catch_rate` excluding `no-code-emitted` rows (`qwen3-1.7b-cft-grpo`: `49.2%` B / `34.4%` C vs base `90.0%` / `85.0%`), standardized primary `paired_compute_tax` on `completion_tokens` with `by_language` stratification (exposing Simpson's paradox on pooled `fail_to_pass`), split `spec_echo` vs `affect`, fixed exact even-`n` median & linear bootstrap quantiles, and defaulted `mechanistic.py` to score all tasks cleanly (`--legacy-v1-0-hold-prompt-changed` opt-in for historical v1.0 replay).
  4. **Docs, Figures & Permanent Consistency Gate (`A4-01..A4-19`):**
     - Removed unverified `Qwen3.5-35B` / `DeepSeek-R1` relabeling in `scripts/generate_figures.py`, added `Other (7 pairs)` bar summing exact `n = 61`, separated `Truncated Think` / `Truncated Out`, regenerated all 5 figures, fixed all `README.md`/`audits/*` errata, normalized canonical model keys across all JSONs, and added permanent `tests/test_doc_consistency.py` enforcing authority/version/stage/schema/table/prefix/Wilson-CI/link/host-hygiene parity on every `verify/run.sh` run.
- **Offline `v1.0 → v1.2` Rescore Delta (`docs/v1_0_vs_v1_2_rescore_delta.json`):**
  - Across **5,672** archived completions: **`61 pass → fail` flips** (`requirement-missing-live-op`: 15, `rounding-mismatch`: 14, `cftl-missing-required-op`: 11, `oracle-mismatch`: 10, `format-mismatch`: 5, `requirement-vacuous-op`: 5, `cfta-run:status-16`: 1) and **`10 fail → pass` flips** (all 10 `A1-01` `.reg` user-alias false-positive `canonical-token-leak` rescues).
- **Pre-Registered Plan (`docs/EXPERIMENT_PLAN.md`) & Stage 0 Zero-GPU DeepSeek Tier `A+` (`canonical-table`) Controls (`docs/aplus_control_deepseek.json`, `results/v1_2_aplus_deepseek_{chat,reasoner}/`):**
  - **`deepseek-chat` Tier `A+` (`250` tasks, `lmbench-v1.2`, `temp=0`, `max_tokens=4096`):** **`90.0%`** (`225/250`, `[85.7%, 93.1%]`, `.cftl` `98.4%`, `.cfta` `81.6%`, `113.2` mean tok). Paired vs `lmbench-v1.2` tiers: `A → A+ = +0.4 pp` ($p = 1.000$), `A+ → B = −9.6 pp` ($p_{\text{Holm}} = 1.55 \times 10^{-3}$), `A+ → C = −13.2 pp` ($p_{\text{Holm}} = 5.36 \times 10^{-6}$), `A+ → D = −34.8 pp` ($p_{\text{Holm}} = 3.40 \times 10^{-20}$). **Decisively confirms `H1` (zero lookup-table accuracy penalty).**
  - **`deepseek-reasoner` Tier `A+` (`250` tasks, `lmbench-v1.2`, `max_tokens=16384`):** **`97.6%`** (`244/250`, `[94.9%, 98.9%]`, `.cftl` `100.0%`, `.cfta` `95.2%`, `783.3` mean completion tok / `663.3` reasoning tok). Paired vs `lmbench-v1.2` tiers: `A → A+ = −0.8 pp` ($p = 0.754$), while `A+/A` completion-token ratio drops to **`0.65× [0.55, 0.76]`** (explicit lookup tables eliminate `.cfta` syntax-recall search), revealing a strictly monotonic table-matched compute tax: `B/A+ = 1.17× [1.05, 1.30]`, `C/A+ = 1.45× [1.30, 1.62]`, `D/A+ = 1.82× [1.61, 2.02]`.
- **Cloud Readiness Checked (Zero GPU Used Locally):** Verified RunPod Secure Cloud balance `$30.69` (`$0/hr` active) and live **L40S 48 GB** (`$1.09/hr`, Secure Cloud, available) for Phase A (`≤14B` BF16 bulk matrix), with **`qwen4-35b-a3b` BF16** scheduled separately in Phase B on a `≥80 GB` Secure Cloud GPU (e.g., RTX PRO 6000 96 GB `$2.69/hr` High stock / A100 SXM 80 GB `$2.19/hr` High stock / H100 NVL 94 GB `$3.19/hr`).

---

## 2026-12-20 (Pre-Launch R1/R2 Audit & `lmbench-v1.3`) — Targeted Rerun-Risk Remediation, Cloud Runner Kit & Live Tier `A+` Verification

- **Motivation:** Before committing cloud GPU spend on the 48 GB L40S Phase A matrix, dispatched two targeted rerun-risk auditors (`R1` prompt/oracle/verifier/tier; `R2` live HF metadata/chat-templates/extractors/vLLM/LoRA serving across all 17 ungated Phase A checkpoints + 46 local `cft-llm` adapters). Uncovered **33 concrete rerun-risk findings** (11 `BLOCKER_RERUN`, 9 `HIGH`, 8 `MEDIUM`, 5 `LOW`) and resolved all 33 cleanly in **`lmbench-v1.3`** (`1.3.0`):
  1. **Auditor R1 fixes (`R1-01..R1-12` — `prompts.py`, `requirements.py`, `tiers.py`, `benchmark/*.py`):**
     - Documented `.cfta` unified case-insensitive `.const`/`.reg`/`.slot` namespace, decimal vs `0x...` raw integer `.const` semantics, `.scratch N` default `256` & power-of-two constraint, no bare numeric literals on ALU, explicit 2/3/4-operand arities & built-in/opcode glosses (`copysign`, `minnum`, `maxnum`, `expm1`, `exp2`, `log1p`, `log2`, `pown`, `rootn`, `cmplt`/`cmple`/`cmpeq`, `ishl`/`ishr`), register-only `augadd`/`augerr`/control ops, `setact` polarity (`|rA| != 0`), `stx`/`ldx` raw unsigned integer index, `.cftl` `cyclic` auto-wrapping (forbidding `%`), `expansion ... end`, and reserved words; fixed `_CFTA_CANONICAL_GLOSS` `ra+rc -> ra+rb` typo and `_CANONICAL_CFTA_EX2` unused `.const I1` + `ixor idx, idx, idx` reset.
     - Clarified all 13 `.cftl` `required_ops` prompts + 4 `.cfta` scratch read-back prompts + hex shift counts `(0x8)`/`(0x34)` on `cfta_num_04/06/20`.
     - `R1-05`: Upgraded `_build_ablated_program` to replace ablated ALU/`augadd`/`augerr` instructions with active-lane `ixor rd, rd, rd` instead of deleting them — eliminating the live false negative when valid programs reuse a destination register (rescued BOTH live `cfta_num_20_bit_scale_diff` completions on `deepseek-reasoner` Tier A and `qwen4-35b-a3b` Tier B!).
     - `R1-08`: Exempted identity register-copy `select rd, r, r, r` from `forbidden_live_ops`.
     - `R1-09` & `R1-12`: Made `.cftl` 12 non-reserved format/round/integrator words position-aware (`format`/`round`/`step` header lines only), allowed optional comma after `.format`, and handled multi-segment `.`-splitting (`op_02.kx.rm_03`).
     - `R1-10`: Made `prompt_sha256_by_tier(bijection_seed=...)` seed-aware and wired `--bijection-seed` into `export-prompts`.
  2. **Auditor R2 fixes (`R2-01..R2-18` — `extract.py`, `runner_api.py`, `__main__.py`, `score_file.py`, `runner_local.py`, `stats.py`, `friction.py`, `mechanistic.py`, `scripts/templates/smollm3_fixed.jinja`, `scripts/cloud/`):**
     - `R2-01`, `R2-02`, `R2-15`: Added `--system-mode {system,user-prefix}` to `runner_api.py` / `__main__.py` (fixes `Phi-4-reasoning-plus` silent `system` deletion, `Granite-3.3-{2b,8b}` silent `thinking=True` disablement with `system`, and `DeepSeek-R1-Distill-Llama-8B` official no-system recommendation).
     - `R2-03`, `R2-04`, `R2-18`: Raised default context length to **`12288`** (`runner_local.py`, `scripts/run_local_gpu.sh`, `docs/EXPERIMENT_PLAN.md`; worst-case `v1.3` prompt is `2,621` tok on Granite-3.3 → `10,813 <= 12,288`); capped `allenai/OLMo-2-0425-1B-Instruct` (`max_pos=4096`, worst `v1.3` prompt `2,100` tok) at `--max-model-len 4096 --max-tokens 1536` (`3,636 <= 4,096`); fixed `runner_local.py` `add_special_tokens=False` double-BOS and added `<|end|>` to `eos_strs`.
     - `R2-05`: Explicitly distinguished single-stage `cft-llm` LoRAs (`sft`, `grpo` v1, `star` — directly vLLM `--enable-lora` compatible on base Qwen3) vs two-stage stacked `grpo_v2` LoRAs (added `scripts/cloud/merge_sft_for_grpo_v2.py` to merge `Qwen3 + sft + grpo_v2` in native BF16 on-pod before serving, preventing silent SFT drop!).
     - `R2-06`, `R2-10`, `R2-11`, `R2-14`: Added explicit `xml-think-prefilled` format (`prefilled_open=True`) for `Olmo-3-7B-Think` and `DeepSeek-R1-Distill-Llama-8B`, wired sibling `summary.json["meta"]["reasoning_format"]` auto-detection into `mechanistic.py` & `friction.py`, stripped whitespace-only `<think>\n\n</think>` without polluting `had_reasoning`/`n_with_trace`, unwrapped Granite-3.3 `<response>...</response>` for bare-code safety, and upgraded `runner_api.py` preflight to probe the longest prompt with `--expect-reasoning`.
     - `R2-07`, `R2-08`, `R2-09`, `R2-12`, `R2-13`, `R2-16`, `R2-17`: Committed verified `scripts/templates/smollm3_fixed.jinja` (moves `<|im_end|>\n` outside `if tools`, freezes `Today Date: 20 December 2026`, removes `{% generation %}`); added `--label`, `--seed` (`seed + sidx`), HTTP 422 fail-fast + error-body retention, cross-resume `server_model` guard, `min/mean/max_prompt_tokens` in `stats.py`, full `run_meta` provenance (`api_model`, `server_models_seen`, `system_mode`, `reasoning_format`, `probe_format`, `extra_body`, `tiers_requested`/`tiers_present`), and reusable `scripts/cloud/{runpod_l40s.py,run_phase_a_l40s.sh,merge_sft_for_grpo_v2.py,README.md}` (never auto-terminates pods; raw inline vLLM with default `--generation-config auto`, `repetition_penalty=1.0` on greedy arms, uniform `0.6/0.95/20` on reasoning arms, `--timeout 900` on 14B reasoning arms).
     - Caught and fixed a bug in `scripts/generate_figures.py` where single-tier `results/v1_*_aplus_*/summary.json` files were loaded alongside full 4-tier summaries; filtered `load_summaries()` strictly to full `A..D` runs.
- **Re-Frozen `lmbench-v1.3` Manifest, Stress Gate & Offline Rescore (`docs/v1_0_vs_v1_3_rescore_delta.json`):**
  - `benchmark_lmbench_v1_manifest.json` (`lmbench-v1.3`, manifest SHA-256 `e15b235a09269368...`, `audit_stress --check`: `250/250` tasks, `2,729` out-of-lane ref checks, `0` shortcuts/mutations).
  - Full 5,672-row rescore delta: **`59 pass → fail` flips and `10 fail → pass` flips** (exact delta from `v1.2`: `deepseek-reasoner` Tier A `98.4% → 98.8%` and `qwen4-35b-a3b` Tier B `88.8% → 89.2%`, rescuing both live `cfta_num_20_bit_scale_diff` `R1-05` false negatives with zero new false positives).
- **Live DeepSeek Tier `A+` `lmbench-v1.3` Sanity Verification (`results/v1_3_aplus_deepseek_{chat,reasoner}/`, zero local GPU):**
  - **`deepseek-reasoner` (`250` tasks, `max_tokens=16384`, `--expect-reasoning`, `server_models_seen=["deepseek-flash"]`):** **`246/250 (98.4%)`** (`[96.0%, 99.4%]`, `.cftl` `100.0%` `125/125`, `.cfta` `96.8%` `121/125`, `prompt_tokens` `1712..1974`, `693.9` mean completion tok / `567.0` reasoning tok — **`+0.8 pp` higher pass rate and `−11.4%` fewer tokens than `v1.2`'s `244/250` @ `783.3` tok**, with **0** `requirement-*` / spec-ambiguity failures; all 4 remaining fails are genuine model mistakes: 3 case-insensitive `.const`/`.reg` redefinitions + 1 `add s3, s3, r1` typo).
  - **`deepseek-chat` (`250` tasks, `temp=0`, `max_tokens=4096`):** **`222/250 (88.8%)`** (`.cftl` `98.4%`, `.cfta` `79.2%`, `prompt_tokens` `1687..1949`, `134.2` mean completion tok).

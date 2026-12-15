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

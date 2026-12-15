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
2. Surface code is mapped back to canonical `.cftl` / `.cfta` via $T_k^{-1}$ and compiled, executed, and numerically verified by the pinned [`cft-fp256`](https://github.com/loganw234/cft-fp256) authority (`commit 2cbd7dd13f358cb37aed93b56296b5e1129f332f`, language `v1.4`).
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

`benchmark_lmbench_v1` freezes **60 paired base tasks × 4 tiers = 240 paired instances** (30 `.cftl` + 30 `.cfta`) across six balanced families (10 tasks each):

| Language | Family | Tasks | What it exercises |
| :--- | :--- | :---: | :--- |
| `.cftl` | `cftl-flow-rk4` | 10 | Nonlinear ODE flows (`rk4` + `fma`/`sqrt`/`sin`/`cos`/`exp`/`log`/`abs`) |
| `.cftl` | `cftl-transcend-map` | 10 | Discrete maps (`sin`, `cos`, `exp`, `log`, `expm1`, `log1p`, `exp2`, `log2`, `asin`, `acos`, `pown`, `rootn`) |
| `.cftl` | `cftl-branch-compare` | 10 | Piecewise maps (`select`, `<`, `<=`, `>`, `>=`, `min`, `max`, `minnum`, `maxnum`, `rdn`) |
| `.cfta` | `cfta-arith-minmax` | 10 | Float ALU arithmetic, sign, extrema, and directed rounding (`.rdn`/`.rup`) |
| `.cfta` | `cfta-compare-branch` | 10 | Comparisons (`cmplt`, `cmple`), predicated `select`, clamping, thresholding |
| `.cfta` | `cfta-bit-loop-scratch` | 10 | Bounded `repeat` loops, static/indexed scratch (`stl`/`ldl`/`stx`/`ldx`), raw integer bit ops, hardware `recip_seed`/`rsqrt_seed` Newton refinement |

Every single task in the frozen manifest (`cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json`) is mechanically verified to satisfy four contrast invariants:
- Passes Tiers A, B, C, and D bit-exact against an independent `mpmath`/`Fraction` oracle via `cft-fp256`.
- Fails Tiers B and C with `canonical-token-leak` when submitted untranslated.
- Fails Tier D with `prior_leakage=True` when submitted untranslated (zero self-dual or no-op tasks).
- Has 0% canonical-hash overlap with held-out `cft-fp256/programs/`.

## Multi-model reasoning-trace hygiene

`cft_lmbench/extract.py` ships a built-in registry covering 7 reasoning formats (`<think>`, `<thought>`, `<reasoning>`, `<|begin_of_thought|>`, `<|think|>`, `[THINK]`, Harmony channels), prompt-prefilled implicit-open closing tags, and structured API `reasoning_content` + `finish_reason`. Unrecognized reasoning wrappers (e.g. `<scratchpad>`) are refused loudly with `unknown-reasoning-format`, and `probe_reasoning_format()` supports a 1-sample preflight check before running a full sweep so eval runners can ask the user for custom tag pairs rather than silently mis-parsing completions.

## Status

- **2026-12-15:** Initial repository scaffold, pinned `cft-fp256` authority loader, bijective 4-tier transform engine (`A`/`B`/`C`/`D`), multi-model reasoning-format registry + preflight probe, frozen 60-task × 4-tier (`240`-instance) `benchmark_lmbench_v1` manifest, and 7-stage `verify/run.sh --require-all` gate suite.
- Next: build the unified evaluation runner (local vLLM/OpenAI-compatible + frontier APIs with preflight format probe) and run the first cross-model 4-tier evaluation matrix.

## License

MIT — see [LICENSE](LICENSE).

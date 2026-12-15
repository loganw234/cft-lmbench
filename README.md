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

## Status

- **2026-12-15:** Initial repository scaffold, pinned `cft-fp256` authority loader, bijective 4-tier transform engine (`A`/`B`/`C`/`D`) for `.cftl` and `.cfta`, mechanically generated tier prompts, tier-aware verifier with Tier-D `prior_leakage` diagnostic, and permanent negative-control gate suite.
- Next: freeze the paired 4-tier benchmark suite (`benchmark_lmbench_v1`), calibrate across open-weight and frontier models, and analyze per-tier drop-off and Tier-D prior-leakage profiles.

## License

MIT — see [LICENSE](LICENSE).

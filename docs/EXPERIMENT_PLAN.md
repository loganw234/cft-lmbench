# Pre-Registered Experiment Plan — `cft-lmbench` (`lmbench-v1.2`)

**Status:** Pre-registered before running any `lmbench-v1.2` cloud GPU evaluations (Stage 0 zero-GPU DeepSeek API `A+` controls completed 2026-12-20; Phase A cross-family ungated arms locked prior to L40S launch).  
**Suite & Authority Pin:** `benchmark_lmbench_v1` revision **`lmbench-v1.2`**, pinned to `cft-fp256` commit `cc7b5c620af6967309e54cc6b78a1221d272ec1c` (`python/` tree `8f9a480d7bef8d34bbdb2ecc61fd5051760965c0`, language `v1.4`).  
**Prior Baseline:** Archived `lmbench-v1.0` sweeps (5 completed 1,000-instance models + 1 paused 672-instance `qwen3-1.7b-cft-grpo` probe, 5,672 total transcripts) remain immutable and are treated strictly as hypothesis-generating exploratory evidence; all confirmatory tests below run fresh on hardened `lmbench-v1.2`.

---

## 1. Research Questions & Pre-Registered Confirmatory Hypotheses

`cft-lmbench` evaluates the exact same 250 formal specification tasks (125 `.cftl` declarative ODE/map systems + 125 `.cfta` vector-ALU assembly kernels; 10 families × 25 tasks; `L1:60 / L2:70 / L3:70 / L4:50`) across four semantic-shift tiers (**A** `canonical`, **B** `opaque-names`, **C** `opaque-tokens`, **D** `permuted`) plus a prompt-length control tier (**A+** `canonical-table`).

### Confirmatory Hypothesis Family (Holm-Bonferroni Controlled at $\alpha_{\text{FWER}} = 0.05$)

All confirmatory p-values use exact two-sided paired McNemar tests (for $k = 1$) or sample-order-invariant two-sided paired task-level sign-flip permutation tests (for $k > 1$, `cft_lmbench.eval.stats.summarize_records`), adjusted via step-down Holm-Bonferroni (`holm_bonferroni`) within each primary model-family claim:

- **`H1` (Prompt-length vs. lexical-stripping separation — Tier `A+` control):**
  - On models with strong Tier-A accuracy (`deepseek-chat`, `deepseek-reasoner`, `Qwen3-4B/8B/14B`), adding the Tier-C-matched Markdown lookup table without changing token semantics (**Tier `A → A+`**) causes substantially smaller accuracy loss than replacing tokens with opaque symbols (**Tier `A+ → C`**), i.e. $|\Delta_{A \to A+}| \ll |\Delta_{A+ \to C}|$ and paired `A+_vs_C` remains significantly negative ($p_{\text{Holm}} < 0.05$) on non-reasoning and small-scale models.
- **`H2` (False-prior trap — Tier `A → D` and Tier `B → D`):**
  - Permuting operator semantics (**Tier D**) incurs a statistically significant paired accuracy penalty relative to **Tier A** (and relative to **Tier B** opaque names, ruling out mere unfamiliarity) on non-reasoning and ≤14B reasoning models ($p_{\text{Holm}} < 0.05$), accompanied by a paired `completion_tokens` compute tax (`D_over_A` bootstrap 95% CI strictly $> 1.0$) on reasoning models.
- **`H3` (Domain specialization vs. prior rigidity — `cft-llm` LoRA adapters vs. unspecialized base):**
  - Post-training small models (`Qwen3-1.7B`, `Qwen3-4B`) on canonical CFT (`SFT`, `GRPO`, `STaR` adapters from `cft-llm`) **increases** Tier-A pass rate ($\Delta_{\text{base} \to \text{adapter}}(A) > 0$, $p_{\text{Holm}} < 0.05$), **but decreases** in-trace canonical self-catch rate on Tiers B & C (`canonical_self_catch_rate`, strict technical/code-context mentions among emitted-code rows) and increases `canonical-token-leak` rate relative to the matched unspecialized base model.
  - Furthermore, we test whether RL/STaR specialization transfers to Tier D (`permuted`) or suffers disproportionate pure `prior_leakage` / single-op `partial_prior_slip` relative to base on the exact matched task set.
- **`H4` (Scaling phase transition across `1.7B → 4B → 8B → 14B`):**
  - Across the unspecialized `Qwen3` BF16 scaling ladder (`1.7B`, `4B`, `8B`, `14B`), Tier-C (`opaque-tokens`) and Tier-D (`permuted`) pass rates increase monotonically with parameter count, while the Tier-D failure mode transitions from combined `pure_prior_leakage + frontend_refusal` (`1.7B`) → mixed leakage + truncation (`4B`) → predominantly `truncated_thinking` / compute-bound (`8B–14B`).
- **`H5` (Bijection-seed invariance):**
  - Resampling the opaque identifier assignment via `build_seeded_tier_spec(..., seed=s)` (`--bijection-seed 101` vs default Tier B/C) produces paired pass-rate differences within sampling noise ($|\Delta| < 5$ pp, non-significant after Holm-Bonferroni), verifying that Tier B/C drops reflect semantic opacity rather than arbitrary token strings.
- **`H6` (Cross-family generalization & causal thinking-mode contrast — 100% ungated open weights):**
  - The Tier-D false-prior penalty (`A → D` and `B → D`) and the mechanistic failure split between non-reasoning models (elevated `pure_prior_leakage + partial_prior_slip`, low/zero truncation) vs. matched-scale reasoning models (lower pure prior leakage, positive `D_over_A` compute tax) replicate across independent ungated model families (`Microsoft Phi-4`, `AllenAI Olmo-3`, `Llama-3 / R1-Distill`, `HuggingFace SmolLM3`, `IBM Granite-3.3`) and within-checkpoint thinking-ON vs. thinking-OFF ablations (`Qwen3-8B`, `Phi-4` vs `Phi-4-reasoning-plus`, `Phi-4-mini-instruct` vs `Phi-4-mini-reasoning`, `Olmo-3-7B-Instruct` vs `Olmo-3-7B-Think`).

### Secondary / Exploratory Analyses (Clearly Labeled Exploratory, Not Part of Confirmatory FWER)

1. Per-pair Tier-D single-operator `prior_slip_pair` taxonomy (`add <-> sub`, `rdn <-> rup`, `sin <-> cos`, `min <-> max`, `rk4 <-> euler`, plus explicit `"ambiguous"` multi-rescuer tracking).
2. Language-stratified (`.cftl` vs `.cfta`) fail-to-pass token calibration and Simpson's-paradox diagnostics (`by_language` in `docs/reasoning_friction.json`).
3. Split exploratory discourse markers (`mean_spec_echo_hits_per_trace` vs `mean_affect_hits_per_trace` and `mean_backtracks_per_trace`).
4. Cross-family (`10` families) and difficulty-stratum (`L1..L4`) breakdowns.

---

## 2. Staged Execution & Cloud Compute Matrix

To match hardware memory and hourly cost cleanly to model footprint without quantization confounds, evaluations are divided into three explicit stages:

### Stage 0 — Zero-GPU API Control Sweep (Immediate, CPU-Only)

- **Targets:** `deepseek-chat` (`--temperature 0 --think-format none --max-tokens 4096`) and `deepseek-reasoner` (`--max-tokens 16384`).
- **Tiers:** **Tier `A+` (`canonical-table`)**, full `N = 250` tasks each (`500` new API completions total), stored in dedicated `runs/v1_2_aplus_deepseek_{chat,reasoner}/` directories (never overwriting archived `v1_1k_*` transcripts).
- **Goal:** Directly test `H1` (`A → A+ → B → C` separation on frontier non-reasoning vs. frontier reasoning models) before spending GPU hours.

### Phase A — RunPod Secure Cloud **L40S (48 GB VRAM, ~$1.09/hr)** Bulk ≤14B Native BF16 Matrix (100% Ungated)

Selected because 48 GB VRAM fits every ≤14.8B model + LoRA adapter + 10,240-token KV cache cleanly in **native BF16** (zero 4-bit quantization confounds) with Ada Lovelace FP16/BF16 throughput, vLLM continuous batching, and strong Secure Cloud reliability. Every checkpoint below is verified **`gated=False`** (MIT or Apache-2.0) on HuggingFace so any external researcher can reproduce the entire sweep without gate approvals:

#### Track A-I — Qwen3 Scaling Ladder & `cft-llm` Specialization Arms (`H1`–`H5`)

| Arm | HuggingFace Checkpoint / Adapter | Params (BF16) | Mode | Tiers | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `A0` | `Qwen/Qwen3-0.6B` | 0.75B | Think | `A, A+, B, C, D` | Sub-1B lower bound of Qwen3 scaling curve (`H4`) |
| `A1` | `Qwen/Qwen3-1.7B` (`base`) | 2.03B | Think | `A, A+, B, C, D` | Unspecialized 1.7B baseline on `lmbench-v1.2` (`H3`/`H4`) |
| `A2` | `Qwen/Qwen3-1.7B` + `cft-llm` SFT adapter | 2.03B | Think | `A, A+, B, C, D` | Tests SFT-only lexical specialization (`H3`) |
| `A3` | `Qwen/Qwen3-1.7B` + `cft-llm` GRPO adapter | 2.03B | Think | `A, A+, B, C, D` | Completes paused 1.7B GRPO probe across all 5 tiers (`H3`) |
| `A4` | `Qwen/Qwen3-1.7B` + `cft-llm` STaR adapter | 2.03B | Think | `A, A+, B, C, D` | Compares STaR vs GRPO self-catch & prior rigidity (`H3`) |
| `A5` | `Qwen/Qwen3-4B` (`base`) | 4.02B | Think | `A, A+, B, C, D` | Unspecialized 4B baseline on `lmbench-v1.2` (`H3`/`H4`) |
| `A6` | `Qwen/Qwen3-4B` + `cft-llm` SFT / GRPO / STaR adapters | 4.02B | Think | `A, A+, B, C, D` | Mid-small adapter rigidity comparison (`H3`) |
| `A7` | `Qwen/Qwen3-8B` (`base`, thinking ON) | 8.19B | Think | `A, A+, B, C, D` | Mid-scale unspecialized scaling point (`H4`/`H6`) |
| `A7b` | `Qwen/Qwen3-8B` (`base`, thinking OFF) | 8.19B | Non-think | `A, A+, B, C, D` | Same-checkpoint causal thinking ON vs OFF ablation (`H6`) |
| `A8` | `Qwen/Qwen3-14B` (`base`) | 14.77B | Think | `A, A+, B, C, D` | Upper ≤14B BF16 Qwen3 scaling point (`H4`) |
| `A9` | Seeded B/C control (`Qwen/Qwen3-4B`, `--bijection-seed 101`) | 4.02B | Think | `B, C` | Verifies bijection-seed invariance (`H5`) |

#### Track A-II — Ungated Cross-Family & Small/Mid Controls (`H6`)

| Arm | HuggingFace Checkpoint | Family / License | Params (BF16) | Mode | Tiers | Contrast Paired With |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `X1` | `allenai/OLMo-2-0425-1B-Instruct` | OLMo-2 (Apache-2.0) | 1.48B | Non-think | `A, A+, B, C, D` | 1B–2B cross-family floor vs `Qwen3-1.7B` |
| `X2` | `ibm-granite/granite-3.3-2b-instruct` | Granite-3.3 (Apache-2.0) | 2.53B | Think / Non-think | `A, A+, B, C, D` | 2B-class cross-family control vs `Qwen3-1.7B` |
| `X3` | `HuggingFaceTB/SmolLM3-3B` | SmolLM3 (Apache-2.0) | 3.08B | Think | `A, A+, B, C, D` | 3B cross-family reasoning control |
| `X4a` | `microsoft/Phi-4-mini-instruct` | Phi-4 (MIT) | 3.84B | Non-think | `A, A+, B, C, D` | 4B-class within-family non-think vs `X4b` & `Qwen3-4B` |
| `X4b` | `microsoft/Phi-4-mini-reasoning` | Phi-4 (MIT) | 3.84B | Think | `A, A+, B, C, D` | 4B-class within-family reasoning vs `X4a` & `Qwen3-4B` |
| `X5a` | `allenai/Olmo-3-7B-Instruct` | Olmo-3 (Apache-2.0) | 7.30B | Non-think | `A, A+, B, C, D` | 7B fully-open within-family non-think vs `X5b` |
| `X5b` | `allenai/Olmo-3-7B-Think` | Olmo-3 (Apache-2.0) | 7.30B | Think | `A, A+, B, C, D` | 7B fully-open within-family think vs `X5a` & `Qwen3-8B` |
| `X6` | `Qwen/Qwen2.5-Coder-7B-Instruct` | Qwen2.5-Coder (Apache-2.0) | 7.62B | Non-think | `A, A+, B, C, D` | Code-specialized non-reasoning prior-leakage test |
| `X7` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Llama-3 / R1 (MIT) | 8.03B | Think | `A, A+, B, C, D` | Llama-3 architecture reasoning control vs `Qwen3-8B` |
| `X8` | `ibm-granite/granite-3.3-8b-instruct` | Granite-3.3 (Apache-2.0) | 8.17B | Think | `A, A+, B, C, D` | 8B-class cross-family reasoning control |
| `X9a` | `microsoft/phi-4` | Phi-4 (MIT) | 14.66B | Non-think | `A, A+, B, C, D` | 14B within-family non-think vs `X9b` & `Qwen3-14B` |
| `X9b` | `microsoft/Phi-4-reasoning-plus` | Phi-4 (MIT) | 14.66B | Think | `A, A+, B, C, D` | 14B within-family reasoning vs `X9a` & `Qwen3-14B` |

- **Inference settings:** Native BF16 via local vLLM OpenAI-compatible server on the L40S (continuous batching across concurrent workers; HuggingFace + PEFT fallback for LoRA adapter arms if needed), `max_new_tokens=8192` for reasoning arms / `4096` for non-reasoning arms, `max_seq_length=10240`, `temperature=0.0` (non-reasoning) or `0.6, top_p=0.95, top_k=20` (reasoning), `seed=42`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, 1-sample `probe_reasoning_format()` preflight on every new model family, and resumable JSONL checkpointing with `server_model` / `prompt_sha256_by_tier` / `manifest_sha256` recorded on every run.
- **Pod discipline:** Never auto-terminate the pod before pulling all `completions.jsonl`, `summary.json`, and `report.md` artifacts locally and verifying SHA-256 + row counts.

### Phase B — Larger Cloud GPU (≥80 GB VRAM, e.g. RTX PRO 6000 96 GB / A100 SXM 80 GB / H100 NVL 94 GB) Planned Follow-Up

- **Primary target:** **`qwen4-35b-a3b`** in native **BF16** (35B MoE exceeds 48 GB VRAM in unquantized BF16 + 10k KV cache, so it is explicitly excluded from the 48 GB L40S Phase A run and scheduled on a larger ≥80 GB card afterward).
- **Optional cross-family ≥30B ungated targets (budget-permitting):** `allenai/Olmo-3-32B-Think` (32.2B BF16, Apache-2.0) and `Qwen/Qwen3-Coder-30B-A3B-Instruct` (30.5B MoE BF16, Apache-2.0).
- **Tiers:** Full `A, A+, B, C, D` (`1,250` instances) on `lmbench-v1.2` with exact HuggingFace checkpoint ID and BF16 precision provenance logged in `run_meta` (replacing the earlier local quantized llama.cpp server probe with an unquantized, fully provenance-pinned BF16 evaluation).
- **Optional extension (budget-permitting):** 16k-token Tier-D budget ablation on `qwen4-35b-a3b` (8k vs 16k `max_new_tokens`) to test whether removing thinking-budget exhaustion recovers the −9.2 pp Tier-D drop.

---

## 3. Methodological & Statistical Safeguards

1. **Zero leakage & frozen authority:** Every run executes against the frozen `lmbench-v1.2` manifest verified by `verify/run.sh --require-all` (12/12 stages, `0/114` held-out overlap with `cft-fp256/programs/`, `audit_stress --check` passing 250/250 tasks with 0 shortcuts, 0 dead ops, 0 under-iterated Newtons, 0 constant-map cheats).
2. **Matched-subset discipline:** If any run is paused or budget-capped before completing all 250 tasks in a tier, cross-model comparisons MUST be evaluated on the exact matched `task_id` intersection (`partial_tier_skew_warning` checked) and stratified by language (`.cftl` vs `.cfta`).
3. **Apples-to-apples compute tax:** Primary `paired_compute_tax` is ALWAYS computed on `completion_tokens` across all models, with `paired_compute_tax_reasoning_tokens` reported separately where API-provided (never silently mixing `reasoning_tokens` on one model with `completion_tokens` on another), and right-censoring (`censored_pair_count`) disclosed beside every ratio.
4. **Strict self-catch definition:** `canonical_self_catch_rate` on Tiers B & C counts ONLY traces referencing technical or explicitly code-formatted (`backticked` / call / asm-operand) forbidden canonical tokens AND excludes rows that emitted no code (`truncated-thinking`, `truncated-output`, `no-code-block`, `empty-response`) from both numerator and denominator (`canonical_mention_no_code_emitted_count` reported separately).
5. **Immutable archival & RO-Crate sealing:** Historical `v1.0` transcripts are never overwritten. Post-sweep results will be packaged into a sealed dual-profile (`audit` + `full`) RO-Crate 1.2 archive verified offline via `bash validate.sh`.

# Pre-Registered Experiment Plan — `cft-lmbench` (`lmbench-v1.2`)

**Status:** Pre-registered before running any `lmbench-v1.2` live evaluations (API or cloud GPU).  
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

### Phase A — RunPod Secure Cloud **L40S (48 GB VRAM, ~$1.09/hr)** Bulk ≤14B BF16 Matrix

Selected because 48 GB VRAM fits every ≤14B model + LoRA adapter + 10,240-token KV cache cleanly in **native BF16** (zero 4-bit quantization confounds) with Ada Lovelace FP16/BF16 throughput and strong Secure Cloud reliability:

| Arm | Model / Checkpoint | Precision | Tiers | Samples ($k$) | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `A1` | `Qwen3-1.7B` (`base`) | BF16 | `A, A+, B, C, D` | `1` (opt. `5` on `A/C/D`) | Unspecialized 1.7B baseline on `lmbench-v1.2` |
| `A2` | `Qwen3-1.7B` + `cft-llm` SFT adapter | BF16 | `A, A+, B, C, D` | `1` | Tests SFT-only lexical specialization (`H3`) |
| `A3` | `Qwen3-1.7B` + `cft-llm` GRPO adapter | BF16 | `A, A+, B, C, D` | `1` | Completes paused 1.7B GRPO probe cleanly across all 5 tiers (`H3`) |
| `A4` | `Qwen3-1.7B` + `cft-llm` STaR adapter | BF16 | `A, A+, B, C, D` | `1` | Compares STaR vs GRPO self-catch & prior rigidity (`H3`) |
| `A5` | `Qwen3-4B` (`base`) | BF16 | `A, A+, B, C, D` | `1` | Unspecialized 4B baseline on `lmbench-v1.2` (`H4`) |
| `A6` | `Qwen3-4B` + `cft-llm` SFT / GRPO / STaR adapters | BF16 | `A, A+, B, C, D` | `1` | Mid-small adapter rigidity comparison (`H3`) |
| `A7` | `Qwen3-8B` (`base`) | BF16 | `A, A+, B, C, D` | `1` | Mid-scale unspecialized scaling point (`H4`) |
| `A8` | `Qwen3-14B` (`base`) | BF16 | `A, A+, B, C, D` | `1` | Upper ≤14B BF16 scaling point (`H4`) |
| `A9` | Seeded B/C control (`Qwen3-4B base`, `--bijection-seed 101`) | BF16 | `B, C` | `1` | Verifies bijection-seed invariance (`H5`) |

- **Inference settings:** `max_new_tokens=8192`, `max_seq_length=10240`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `seed=42`, `enable_thinking=True`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, resumable JSONL checkpointing with `server_model` / `prompt_sha256_by_tier` / `manifest_sha256` recorded on every run.
- **Pod discipline:** Never auto-terminate the pod before pulling all `completions.jsonl`, `summary.json`, and `report.md` artifacts locally and verifying SHA-256 + row counts.

### Phase B — Larger Cloud GPU (≥80 GB VRAM, e.g. H100 / H200 / A100-80GB) Planned Follow-Up

- **Target:** **`qwen4-35b-a3b`** in native **BF16** (35B MoE exceeds 48 GB VRAM in unquantized BF16 + 10k KV cache, so it is explicitly excluded from the 48 GB L40S Phase A run and scheduled on a larger ≥80 GB card afterward).
- **Tiers:** Full `A, A+, B, C, D` (`1,250` instances) on `lmbench-v1.2` with exact HuggingFace checkpoint ID and BF16 precision provenance logged in `run_meta` (replacing the earlier local quantized llama.cpp server probe with an unquantized, fully provenance-pinned BF16 evaluation).
- **Optional extension (budget-permitting):** 16k-token Tier-D budget ablation on `qwen4-35b-a3b` (8k vs 16k `max_new_tokens`) to test whether removing thinking-budget exhaustion recovers the −9.2 pp Tier-D drop.

---

## 3. Methodological & Statistical Safeguards

1. **Zero leakage & frozen authority:** Every run executes against the frozen `lmbench-v1.2` manifest verified by `verify/run.sh --require-all` (12/12 stages, `0/114` held-out overlap with `cft-fp256/programs/`, `audit_stress --check` passing 250/250 tasks with 0 shortcuts, 0 dead ops, 0 under-iterated Newtons, 0 constant-map cheats).
2. **Matched-subset discipline:** If any run is paused or budget-capped before completing all 250 tasks in a tier, cross-model comparisons MUST be evaluated on the exact matched `task_id` intersection (`partial_tier_skew_warning` checked) and stratified by language (`.cftl` vs `.cfta`).
3. **Apples-to-apples compute tax:** Primary `paired_compute_tax` is ALWAYS computed on `completion_tokens` across all models, with `paired_compute_tax_reasoning_tokens` reported separately where API-provided (never silently mixing `reasoning_tokens` on one model with `completion_tokens` on another), and right-censoring (`censored_pair_count`) disclosed beside every ratio.
4. **Strict self-catch definition:** `canonical_self_catch_rate` on Tiers B & C counts ONLY traces referencing technical or explicitly code-formatted (`backticked` / call / asm-operand) forbidden canonical tokens AND excludes rows that emitted no code (`truncated-thinking`, `truncated-output`, `no-code-block`, `empty-response`) from both numerator and denominator (`canonical_mention_no_code_emitted_count` reported separately).
5. **Immutable archival & RO-Crate sealing:** Historical `v1.0` transcripts are never overwritten. Post-sweep results will be packaged into a sealed dual-profile (`audit` + `full`) RO-Crate 1.2 archive verified offline via `bash validate.sh`.

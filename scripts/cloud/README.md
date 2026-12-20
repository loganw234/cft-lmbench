# Cloud Evaluation Scripts (`cft-lmbench` Phase A L40S & Phase B >=80 GB)

Reusable, zero-secret remote evaluation tooling for reproducing the pre-registered `lmbench-v1.3` cloud sweep (`docs/EXPERIMENT_PLAN.md`) on RunPod Secure Cloud (or any single-GPU CUDA box with `vllm` and `transformers >= 4.57.1`).

## Files

- `runpod_l40s.py`: RunPod GraphQL Secure Cloud helper (`availability`, `create`, `status`, `stop`, `terminate`). Reads `RUNPOD_API_KEY` from the environment or `--env-file`. **Never auto-terminates a pod** — teardown is strictly manual after local artifact verification.
- `run_phase_a_l40s.sh`: Resumable, idempotent Phase A (48 GB L40S, 100% ungated ≤14.8B native BF16) runner implementing all pre-launch serving, chat-template, extraction, context-length, and timeout invariants audited in `lmbench-v1.3`.
- `merge_sft_for_grpo_v2.py`: On-pod native BF16 PEFT merger required for two-stage `cft-llm` `grpo_v2` LoRA adapters (merges `Qwen3 + sft/adapter + grpo_v2/adapter` in ~15 s so SFT weights are never silently dropped by vLLM `--enable-lora`).
- `../templates/smollm3_fixed.jinja`: Pinned `HuggingFaceTB/SmolLM3-3B` chat template fixing the upstream missing `<|im_end|>\n` after the system turn, freezing `Today Date: 20 December 2026`, and stripping `{% generation %}`.

## Quick Reproduction Workflow

1. **Check live Secure Cloud availability:**
   ```bash
   python3 scripts/cloud/runpod_l40s.py availability
   ```
2. **Create a 48 GB L40S Secure Cloud pod (140 GB persistent volume):**
   ```bash
   python3 scripts/cloud/runpod_l40s.py create --name cft-lmbench-phase-a-l40s --gpu-type "NVIDIA L40S" --volume-gb 140 --ssh-pubkey ~/.ssh/id_ed25519.pub
   python3 scripts/cloud/runpod_l40s.py status
   ```
3. **Sync `cft-lmbench`, pinned `cft-fp256`, and optional `cft-llm` LoRA adapters to `/workspace` on the pod**, install `vllm` + `transformers>=4.57.1` + `peft` + `mpmath`, and run inside `tmux`:
   ```bash
   # Run full Phase A matrix (or subset with --arms / --track track1 / --track track2)
   CLEAN_HF_CACHE=1 bash /workspace/cft-lmbench/scripts/cloud/run_phase_a_l40s.sh --track all
   ```
4. **Pull artifacts locally & verify SHA-256 BEFORE terminating the pod:**
   ```bash
   rsync -avz -e "ssh -p <PORT>" root@<IP>:/workspace/lmbench_runs/ ./runs_phase_a/
   (cd ./runs_phase_a && sha256sum -c SHA256SUMS.txt)
   python3 scripts/cloud/runpod_l40s.py terminate --pod-id <POD_ID>
   ```

## Phase B Follow-Up (`>=80 GB` Secure Cloud GPU)

Native BF16 **`qwen4-35b-a3b`** (plus optional ungated `allenai/Olmo-3-32B-Think` and `Qwen/Qwen3-Coder-30B-A3B-Instruct`) exceeds 48 GB VRAM in unquantized BF16 + 12k KV cache and is intentionally deferred to a separate `>=80 GB` Secure Cloud pod (`RTX PRO 6000 96 GB`, `A100-SXM4-80GB`, or `H100 NVL 94 GB`).

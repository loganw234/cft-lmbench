#!/usr/bin/env bash
# Reproducible Phase A (48 GB L40S Native BF16) evaluation suite runner for cft-lmbench (lmbench-v1.3).
#
# Implements every Auditor R1 & R2 pre-launch safeguard:
#   - Raw inline vLLM (NO --reasoning-parser, NO --trust-remote-code, default --generation-config auto)
#   - --max-model-len 12288 for all >=16k models; --max-model-len 4096 + --max-tokens 1536 for OLMo-2-1B
#   - --system-mode user-prefix for Phi-4-reasoning-plus, Granite-3.3-{2b,8b}, and DeepSeek-R1-Distill-Llama-8B
#   - --think-format xml-think-prefilled for Olmo-3-7B-Think and DeepSeek-R1-Distill-Llama-8B
#   - Pinned scripts/templates/smollm3_fixed.jinja for HuggingFaceTB/SmolLM3-3B
#   - Explicit repetition_penalty=1.0 on greedy non-thinking arms (overrides Qwen2.5-Coder 1.1 default)
#   - On-pod BF16 SFT merge (merge_sft_for_grpo_v2.py) before serving two-stage grpo_v2 LoRAs (never on base!)
#   - Longest-prompt preflight + --expect-reasoning on every thinking arm; --timeout 900 on 14B reasoning arms
#   - Resumable per-arm checkpointing + SHA-256 manifest; NEVER auto-terminates the pod!
#
# Usage:
#   bash scripts/cloud/run_phase_a_l40s.sh [--arms A0,A1,... | --track all|track1|track2] [--tiers A,A+,B,C,D]
#
# Environment overrides:
#   WORKSPACE_DIR=/workspace               Base workspace on pod
#   OUT_ROOT=/workspace/lmbench_runs       Where per-arm directories are written
#   ADAPTERS_DIR=/workspace/cft_adapters   Uploaded cft-llm LoRA adapters root
#   VLLM_PORT=8000                         Local vLLM OpenAI port
#   CLEAN_HF_CACHE=1                       Clear each HF model from cache after finishing its arms (saves disk)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
OUT_ROOT="${OUT_ROOT:-$WORKSPACE_DIR/lmbench_runs}"
ADAPTERS_DIR="${ADAPTERS_DIR:-$WORKSPACE_DIR/cft_adapters}"
HF_HOME="${HF_HOME:-$WORKSPACE_DIR/hf-cache}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
CLEAN_HF_CACHE="${CLEAN_HF_CACHE:-0}"
TIERS="A,A+,B,C,D"
TRACK="all"
SELECTED_ARMS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arms)   SELECTED_ARMS="$2"; shift 2 ;;
    --track)  TRACK="$2"; shift 2 ;;
    --tiers)  TIERS="$2"; shift 2 ;;
    --out-root) OUT_ROOT="$2"; shift 2 ;;
    --adapters-dir) ADAPTERS_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CFT_FP256_DIR="${CFT_FP256_DIR:-$WORKSPACE_DIR/cft-fp256}"

mkdir -p "$OUT_ROOT" "$HF_HOME" "$OUT_ROOT/_logs"

VLLM_PID=""
stop_vllm() {
  if [[ -n "${VLLM_PID:-}" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[vllm] stopping server (pid=$VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$VLLM_PID" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  VLLM_PID=""
}
trap stop_vllm EXIT

# Software & GPU preflight (R2-13)
echo "=== [preflight] Checking GPU, vLLM, transformers >= 4.57.1, and pinned authority ==="
python3 -u -c '
import importlib.metadata, torch, transformers, vllm
from packaging.version import Version
from cft_lmbench.authority import CFT_FP256_PYTHON_TREE, load_authority
tv = transformers.__version__
print(f"gpu={torch.cuda.get_device_name(0)} vram_gb={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} vllm={vllm.__version__} transformers={tv}")
assert Version(tv) >= Version("4.57.1"), f"transformers {tv} < 4.57.1 (needed for Olmo3ForCausalLM & SmolLM3ForCausalLM)"
auth = load_authority()
print(f"authority OK: commit={auth.commit[:12]} tree={CFT_FP256_PYTHON_TREE[:12]}")
'

want_arm() {
  local arm="$1"
  if [[ -n "$SELECTED_ARMS" ]]; then
    [[ ",$SELECTED_ARMS," == *",$arm,"* ]]
    return $?
  fi
  case "$TRACK" in
    all)    return 0 ;;
    track1) [[ "$arm" == A* ]] ;;
    track2) [[ "$arm" == X* ]] ;;
    *) echo "Unknown --track $TRACK" >&2; exit 2 ;;
  esac
}

any_wanted() {
  local a
  for a in "$@"; do
    if want_arm "$a"; then return 0; fi
  done
  return 1
}

arm_done() {
  [[ -f "$OUT_ROOT/$1/.done" ]]
}

start_vllm() {
  local tag="$1"
  local model="$2"
  local max_len="$3"
  shift 3
  stop_vllm
  local logf="$OUT_ROOT/_logs/vllm_${tag}.log"
  echo "[vllm] starting $tag: model=$model max_model_len=$max_len extra=($*)"
  vllm serve "$model" \
    --host 127.0.0.1 \
    --port "$VLLM_PORT" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --max-model-len "$max_len" \
    --generation-config auto \
    "$@" \
    >"$logf" 2>&1 &
  VLLM_PID=$!

  for i in $(seq 1 180); do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "FATAL: vLLM exited early for $tag. Last 60 log lines:" >&2
      tail -n 60 "$logf" >&2 || true
      exit 1
    fi
    if curl -sf "${VLLM_BASE_URL}/models" >/dev/null 2>&1; then
      echo "[vllm] ready ($tag) in ${i}s"
      return 0
    fi
    sleep 1
  done
  echo "FATAL: vLLM timed out waiting for health on $tag. Last 60 log lines:" >&2
  tail -n 60 "$logf" >&2 || true
  exit 1
}

run_arm() {
  local arm="$1"
  local label="$2"
  local api_model="$3"
  shift 3
  if ! want_arm "$arm"; then return 0; fi
  local dir_name="v1_3_${arm}_${label}"
  if arm_done "$dir_name"; then
    echo "[skip] $arm ($dir_name) already marked .done"
    return 0
  fi
  echo "=== [arm $arm] $label (api_model=$api_model) ==="
  python3 -u -m cft_lmbench.eval run \
    --base-url "$VLLM_BASE_URL" \
    --api-key-env "" \
    --model "$api_model" \
    --label "$label" \
    --out-dir "$OUT_ROOT/$dir_name" \
    --seed 42 \
    "$@"
  touch "$OUT_ROOT/$dir_name/.done"
  echo "[done] $arm ($dir_name)"
}

maybe_clean_cache() {
  local repo="$1"
  if [[ "$CLEAN_HF_CACHE" == "1" ]]; then
    local slug="models--${repo//\//--}"
    rm -rf "$HF_HOME/hub/$slug" || true
    # huggingface_hub >= 2.8 stores weights in a shared content-addressed
    # $HF_HOME/hub/blobs/<xx>/<sha256> store; prune unreferenced blobs after
    # removing the repo symlink directory so disk actually frees up.
    python3 - "$HF_HOME/hub" <<'PY' || true
import os, pathlib, sys
hub = pathlib.Path(sys.argv[1])
blobs_dir = hub / "blobs"
if not blobs_dir.is_dir():
    sys.exit(0)
referenced = set()
for root, _, files in os.walk(hub):
    p = pathlib.Path(root)
    if p == blobs_dir or blobs_dir in p.parents:
        continue
    for name in files:
        fp = p / name
        if fp.is_symlink():
            referenced.add(fp.resolve())
for root, _, files in os.walk(blobs_dir):
    for name in files:
        if name.startswith("."):
            continue
        fp = pathlib.Path(root) / name
        if fp.resolve() not in referenced:
            fp.unlink(missing_ok=True)
for root, _, _ in os.walk(blobs_dir, topdown=False):
    p = pathlib.Path(root)
    if p != blobs_dir and not any(p.iterdir()):
        p.rmdir()
PY
  fi
}

THINK_EXTRA='{"top_p": 0.95, "top_k": 20}'
NOTHINK_EXTRA='{"repetition_penalty": 1.0}'

# =============================================================================
# TRACK A-I: Qwen3 Scaling Ladder & cft-llm Specialization Arms (H1-H5)
# =============================================================================

# A0: Qwen3-0.6B
if any_wanted A0; then
  start_vllm "qwen3_0.6b" "Qwen/Qwen3-0.6B" 12288
  run_arm A0 "qwen3-0.6b-base" "Qwen/Qwen3-0.6B" \
    --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 \
    --think-format xml-think --expect-reasoning --workers 24 --timeout 450 \
    --extra-body "$THINK_EXTRA"
  stop_vllm
  maybe_clean_cache "Qwen/Qwen3-0.6B"
fi

# A1, A2, A3a, A4: Qwen3-1.7B base + single-stage LoRAs (sft, grpo v1, star)
if any_wanted A1 A2 A3a A4; then
  LORA_ARGS=()
  if any_wanted A2 A3a A4; then
    LORA_ARGS+=(--enable-lora --max-lora-rank 16 --lora-modules)
    want_arm A2  && LORA_ARGS+=("sft_17b=$ADAPTERS_DIR/qwen3-1.7b-sft")
    want_arm A3a && LORA_ARGS+=("grpo_v1_17b=$ADAPTERS_DIR/qwen3-1.7b-grpo-v1")
    want_arm A4  && LORA_ARGS+=("star_17b=$ADAPTERS_DIR/qwen3-1.7b-star")
  fi
  start_vllm "qwen3_1.7b" "Qwen/Qwen3-1.7B" 12288 "${LORA_ARGS[@]}"
  run_arm A1  "qwen3-1.7b-base"      "Qwen/Qwen3-1.7B" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 20 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A2  "qwen3-1.7b-cft-sft"   "sft_17b"         --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 20 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A3a "qwen3-1.7b-cft-grpo"  "grpo_v1_17b"     --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 20 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A4  "qwen3-1.7b-cft-star"  "star_17b"        --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 20 --timeout 600 --extra-body "$THINK_EXTRA"
  stop_vllm
fi

# A3b: Qwen3-1.7B two-stage SFT-merged + grpo_v2 (R2-05 safe merge!)
if any_wanted A3b; then
  MERGED_17B="$WORKSPACE_DIR/tmp_merged_qwen3_1.7b_sft_grpo_v2"
  if [[ ! -f "$MERGED_17B/merge_provenance.json" ]]; then
    python3 "$SCRIPT_DIR/merge_sft_for_grpo_v2.py" \
      --base-model "Qwen/Qwen3-1.7B" \
      --sft-adapter "$ADAPTERS_DIR/qwen3-1.7b-sft" \
      --grpo-v2-adapter "$ADAPTERS_DIR/qwen3-1.7b-grpo-v2" \
      --merge-second \
      --out-dir "$MERGED_17B"
  fi
  start_vllm "qwen3_1.7b_grpo_v2" "$MERGED_17B" 12288
  run_arm A3b "qwen3-1.7b-cft-grpo-v2" "$MERGED_17B" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 20 --timeout 600 --extra-body "$THINK_EXTRA"
  stop_vllm
  rm -rf "$MERGED_17B"
fi
any_wanted A1 A2 A3a A3b A4 && maybe_clean_cache "Qwen/Qwen3-1.7B"

# A5, A6a, A6b, A6d, A9: Qwen3-4B base + single-stage LoRAs + Seeded B/C control (H5)
if any_wanted A5 A6a A6b A6d A9; then
  LORA_ARGS=()
  if any_wanted A6a A6b A6d; then
    LORA_ARGS+=(--enable-lora --max-lora-rank 16 --lora-modules)
    want_arm A6a && LORA_ARGS+=("sft_4b=$ADAPTERS_DIR/qwen3-4b-sft")
    want_arm A6b && LORA_ARGS+=("grpo_v1_4b=$ADAPTERS_DIR/qwen3-4b-grpo-v1")
    want_arm A6d && LORA_ARGS+=("star_4b=$ADAPTERS_DIR/qwen3-4b-star")
  fi
  start_vllm "qwen3_4b" "Qwen/Qwen3-4B" 12288 "${LORA_ARGS[@]}"
  run_arm A5  "qwen3-4b-base"      "Qwen/Qwen3-4B" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A9  "qwen3-4b-seed101"   "Qwen/Qwen3-4B" --tiers "B,C" --bijection-seed 101 --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A6a "qwen3-4b-cft-sft"   "sft_4b"        --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A6b "qwen3-4b-cft-grpo"  "grpo_v1_4b"    --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A6d "qwen3-4b-cft-star"  "star_4b"       --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  stop_vllm
fi

# A6c: Qwen3-4B two-stage SFT-merged + grpo_v2 (R2-05 safe merge!)
if any_wanted A6c; then
  MERGED_4B="$WORKSPACE_DIR/tmp_merged_qwen3_4b_sft_grpo_v2"
  if [[ ! -f "$MERGED_4B/merge_provenance.json" ]]; then
    python3 "$SCRIPT_DIR/merge_sft_for_grpo_v2.py" \
      --base-model "Qwen/Qwen3-4B" \
      --sft-adapter "$ADAPTERS_DIR/qwen3-4b-sft" \
      --grpo-v2-adapter "$ADAPTERS_DIR/qwen3-4b-grpo-v2" \
      --merge-second \
      --out-dir "$MERGED_4B"
  fi
  start_vllm "qwen3_4b_grpo_v2" "$MERGED_4B" 12288
  run_arm A6c "qwen3-4b-cft-grpo-v2" "$MERGED_4B" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  stop_vllm
  rm -rf "$MERGED_4B"
fi
any_wanted A5 A6a A6b A6c A6d A9 && maybe_clean_cache "Qwen/Qwen3-4B"

# A7, A7b: Qwen3-8B (Think ON + Think OFF ablation)
if any_wanted A7 A7b; then
  start_vllm "qwen3_8b" "Qwen/Qwen3-8B" 12288
  run_arm A7  "qwen3-8b-base"    "Qwen/Qwen3-8B" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  run_arm A7b "qwen3-8b-nothink" "Qwen/Qwen3-8B" --tiers "$TIERS" --max-tokens 4096 --temperature 0.0 --think-format none --workers 16 --timeout 300 --extra-body '{"repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": false}}'
  stop_vllm
  maybe_clean_cache "Qwen/Qwen3-8B"
fi

# A8: Qwen3-14B
if any_wanted A8; then
  start_vllm "qwen3_14b" "Qwen/Qwen3-14B" 12288
  run_arm A8 "qwen3-14b-base" "Qwen/Qwen3-14B" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 8 --timeout 900 --extra-body "$THINK_EXTRA"
  stop_vllm
  maybe_clean_cache "Qwen/Qwen3-14B"
fi

# =============================================================================
# TRACK A-II: 100% Ungated Cross-Family & Small/Mid Controls (H6)
# =============================================================================

# X1: OLMo-2-0425-1B-Instruct (max_pos=4096 -> max-model-len 4096, max-tokens 1536, R2-04!)
if any_wanted X1; then
  start_vllm "olmo2_1b" "allenai/OLMo-2-0425-1B-Instruct" 4096
  run_arm X1 "olmo2-1b-instruct" "allenai/OLMo-2-0425-1B-Instruct" --tiers "$TIERS" --max-tokens 1536 --temperature 0.0 --think-format none --workers 24 --timeout 300 --extra-body "$NOTHINK_EXTRA"
  stop_vllm
  maybe_clean_cache "allenai/OLMo-2-0425-1B-Instruct"
fi

# X2a, X2b: IBM Granite-3.3-2B-Instruct (R2-02: --system-mode user-prefix required for thinking=True!;
# omit --expect-reasoning because Granite-3.3 does not prefill <think> and 2B occasionally skips it stochastically)
if any_wanted X2a X2b; then
  start_vllm "granite33_2b" "ibm-granite/granite-3.3-2b-instruct" 12288
  run_arm X2a "granite-3.3-2b-think"   "ibm-granite/granite-3.3-2b-instruct" --tiers "$TIERS" --system-mode user-prefix --max-tokens 8192 --temperature 0.6 --think-format xml-think --workers 16 --timeout 600 --extra-body '{"top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"thinking": true}}'
  run_arm X2b "granite-3.3-2b-nothink" "ibm-granite/granite-3.3-2b-instruct" --tiers "$TIERS" --system-mode user-prefix --max-tokens 4096 --temperature 0.0 --think-format none --workers 24 --timeout 300 --extra-body '{"repetition_penalty": 1.0, "chat_template_kwargs": {"thinking": false}}'
  stop_vllm
  maybe_clean_cache "ibm-granite/granite-3.3-2b-instruct"
fi

# X3: HuggingFace SmolLM3-3B (R2-07: pinned smollm3_fixed.jinja + --system-mode user-prefix so SmolLM3 retains its trained <think> instruction!)
if any_wanted X3; then
  start_vllm "smollm3_3b" "HuggingFaceTB/SmolLM3-3B" 12288 --chat-template "$REPO_ROOT/scripts/templates/smollm3_fixed.jinja"
  run_arm X3 "smollm3-3b-think" "HuggingFaceTB/SmolLM3-3B" --tiers "$TIERS" --system-mode user-prefix --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body '{"top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"enable_thinking": true}}'
  stop_vllm
  maybe_clean_cache "HuggingFaceTB/SmolLM3-3B"
fi

# X4a: Phi-4-mini-instruct (NO --trust-remote-code!)
if any_wanted X4a; then
  start_vllm "phi4_mini_inst" "microsoft/Phi-4-mini-instruct" 12288
  run_arm X4a "phi4-mini-instruct" "microsoft/Phi-4-mini-instruct" --tiers "$TIERS" --max-tokens 4096 --temperature 0.0 --think-format none --workers 16 --timeout 300 --extra-body "$NOTHINK_EXTRA"
  stop_vllm
  maybe_clean_cache "microsoft/Phi-4-mini-instruct"
fi

# X4b: Phi-4-mini-reasoning
if any_wanted X4b; then
  start_vllm "phi4_mini_reas" "microsoft/Phi-4-mini-reasoning" 12288
  run_arm X4b "phi4-mini-reasoning" "microsoft/Phi-4-mini-reasoning" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 16 --timeout 600 --extra-body "$THINK_EXTRA"
  stop_vllm
  maybe_clean_cache "microsoft/Phi-4-mini-reasoning"
fi

# X5a: Olmo-3-7B-Instruct
if any_wanted X5a; then
  start_vllm "olmo3_7b_inst" "allenai/Olmo-3-7B-Instruct" 12288
  run_arm X5a "olmo3-7b-instruct" "allenai/Olmo-3-7B-Instruct" --tiers "$TIERS" --max-tokens 4096 --temperature 0.0 --think-format none --workers 12 --timeout 300 --extra-body "$NOTHINK_EXTRA"
  stop_vllm
  maybe_clean_cache "allenai/Olmo-3-7B-Instruct"
fi

# X5b: Olmo-3-7B-Think (R2-06: --think-format xml-think-prefilled!)
if any_wanted X5b; then
  start_vllm "olmo3_7b_think" "allenai/Olmo-3-7B-Think" 12288
  run_arm X5b "olmo3-7b-think" "allenai/Olmo-3-7B-Think" --tiers "$TIERS" --max-tokens 8192 --temperature 0.6 --think-format xml-think-prefilled --expect-reasoning --workers 12 --timeout 600 --extra-body "$THINK_EXTRA"
  stop_vllm
  maybe_clean_cache "allenai/Olmo-3-7B-Think"
fi

# X6: Qwen2.5-Coder-7B-Instruct (R2-12: repetition_penalty=1.0 overrides generation_config 1.1!)
if any_wanted X6; then
  start_vllm "qwen25_coder_7b" "Qwen/Qwen2.5-Coder-7B-Instruct" 12288
  run_arm X6 "qwen2.5-coder-7b-instruct" "Qwen/Qwen2.5-Coder-7B-Instruct" --tiers "$TIERS" --max-tokens 4096 --temperature 0.0 --think-format none --workers 16 --timeout 300 --extra-body "$NOTHINK_EXTRA"
  stop_vllm
  maybe_clean_cache "Qwen/Qwen2.5-Coder-7B-Instruct"
fi

# X7: DeepSeek-R1-Distill-Llama-8B (R2-06 + R2-15: --system-mode user-prefix + xml-think-prefilled!)
if any_wanted X7; then
  start_vllm "r1_distill_llama8b" "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" 12288
  run_arm X7 "r1-distill-llama-8b" "deepseek-ai/DeepSeek-R1-Distill-Llama-8B" --tiers "$TIERS" --system-mode user-prefix --max-tokens 8192 --temperature 0.6 --think-format xml-think-prefilled --expect-reasoning --workers 12 --timeout 600 --extra-body "$THINK_EXTRA"
  stop_vllm
  maybe_clean_cache "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
fi

# X8: IBM Granite-3.3-8B-Instruct (R2-02: --system-mode user-prefix + thinking=True!)
if any_wanted X8; then
  start_vllm "granite33_8b" "ibm-granite/granite-3.3-8b-instruct" 12288
  run_arm X8 "granite-3.3-8b-think" "ibm-granite/granite-3.3-8b-instruct" --tiers "$TIERS" --system-mode user-prefix --max-tokens 8192 --temperature 0.6 --think-format xml-think --workers 12 --timeout 600 --extra-body '{"top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"thinking": true}}'
  stop_vllm
  maybe_clean_cache "ibm-granite/granite-3.3-8b-instruct"
fi

# X9a: Microsoft Phi-4 (14.66B Non-think)
if any_wanted X9a; then
  start_vllm "phi4_14b" "microsoft/phi-4" 12288
  run_arm X9a "phi4-14b" "microsoft/phi-4" --tiers "$TIERS" --max-tokens 4096 --temperature 0.0 --think-format none --workers 8 --timeout 450 --extra-body "$NOTHINK_EXTRA"
  stop_vllm
  maybe_clean_cache "microsoft/phi-4"
fi

# X9b: Microsoft Phi-4-reasoning-plus (R2-01 + R2-08: --system-mode user-prefix + uniform 0.6/0.95/20 + --timeout 900!)
if any_wanted X9b; then
  start_vllm "phi4_reas_plus" "microsoft/Phi-4-reasoning-plus" 12288
  run_arm X9b "phi4-reasoning-plus" "microsoft/Phi-4-reasoning-plus" --tiers "$TIERS" --system-mode user-prefix --max-tokens 8192 --temperature 0.6 --think-format xml-think --expect-reasoning --workers 8 --timeout 900 --extra-body "$THINK_EXTRA"
  stop_vllm
  maybe_clean_cache "microsoft/Phi-4-reasoning-plus"
fi

echo "=== Generating SHA-256 manifest of completed runs ==="
(cd "$OUT_ROOT" && find . -maxdepth 2 -type f \( -name "completions.jsonl" -o -name "summary.json" -o -name "report.md" \) | sort | xargs -r sha256sum > SHA256SUMS.txt)
echo "=== Phase A run finished cleanly. Pod is NOT auto-terminated; pull $OUT_ROOT and verify SHA256SUMS.txt before terminating! ==="

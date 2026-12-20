#!/usr/bin/env bash
# Launch a single local GPU 1,000-instance cft-lmbench run with WDDM-safe env settings.
# Usage: bash scripts/run_local_gpu.sh <gpu_idx> <hf_model> <label> <out_dir> <batch_size> [extra_args...]
set -euo pipefail

GPU_IDX=$1
HF_MODEL=$2
LABEL=$3
OUT_DIR=$4
BATCH_SIZE=$5
shift 5

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDX"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

exec "$WORK_DIR/venv/bin/python" -u -m cft_lmbench.eval.runner_local \
  --model "$HF_MODEL" \
  --label "$LABEL" \
  --out-dir "$OUT_DIR" \
  --batch-size "$BATCH_SIZE" \
  --max-seq-length 12288 \
  --max-new-tokens 8192 \
  --vram-fraction 0.78 \
  "$@"

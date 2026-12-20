#!/usr/bin/env python3
"""Merge a cft-llm SFT LoRA adapter into base Qwen3 BF16 weights before serving grpo_v2.

Auditor R2-05 safeguard:
`cft-llm` `grpo_v2` LoRA adapters were trained on top of SFT `merged_bf16` weights
(NOT untrained base Qwen3). Because vLLM `--enable-lora` does not validate
`adapter_config.json['base_model_name_or_path']`, attaching `grpo_v2` directly to
`Qwen/Qwen3-{1.7B,4B}` silently drops the entire SFT stage!

This helper merges `base_model + sft_adapter` in native BF16 (~15s on an L40S) into
`--out-dir` so vLLM can serve the merged SFT weights with `--enable-lora --lora-modules grpo_v2=...`
(or optionally merge `grpo_v2` as well via `--grpo-v2-adapter --merge-second`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def _check_adapter_base(adapter_dir: Path, expected_substring: str) -> dict:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing adapter_config.json in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = str(cfg.get("base_model_name_or_path") or "")
    if expected_substring.lower() not in base.lower():
        raise ValueError(
            f"adapter {adapter_dir} has base_model_name_or_path={base!r}, "
            f"expected to contain {expected_substring!r}"
        )
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge SFT LoRA into base BF16 model for grpo_v2 serving")
    ap.add_argument("--base-model", required=True, help="HF base repo (e.g. Qwen/Qwen3-1.7B)")
    ap.add_argument("--sft-adapter", type=Path, required=True, help="Path to SFT LoRA adapter directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for merged BF16 model")
    ap.add_argument("--grpo-v2-adapter", type=Path, default=None, help="Optional grpo_v2 LoRA to validate (or also merge)")
    ap.add_argument("--merge-second", action="store_true", help="Also merge --grpo-v2-adapter into --out-dir")
    args = ap.parse_args(argv)

    t0 = time.time()
    base_leaf = args.base_model.rstrip("/").split("/")[-1]
    _check_adapter_base(args.sft_adapter, base_leaf)
    if args.grpo_v2_adapter is not None:
        gcfg = json.loads((args.grpo_v2_adapter / "adapter_config.json").read_text(encoding="utf-8"))
        gbase = str(gcfg.get("base_model_name_or_path") or "")
        if "merged_bf16" not in gbase and "sft" not in gbase.lower():
            raise ValueError(
                f"grpo_v2 adapter {args.grpo_v2_adapter} base_model_name_or_path={gbase!r} "
                f"does not look like an SFT merged_bf16 checkpoint!"
            )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    device_map = "auto" if torch.cuda.is_available() else "cpu"
    print(f"[merge] loading {args.base_model} in bfloat16 (device_map={device_map})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=False,
    )

    print(f"[merge] applying & merging SFT adapter {args.sft_adapter}...", flush=True)
    model = PeftModel.from_pretrained(model, str(args.sft_adapter), is_trainable=False)
    model = model.merge_and_unload()

    if args.merge_second:
        if args.grpo_v2_adapter is None:
            raise ValueError("--merge-second requires --grpo-v2-adapter")
        print(f"[merge] applying & merging grpo_v2 adapter {args.grpo_v2_adapter}...", flush=True)
        model = PeftModel.from_pretrained(model, str(args.grpo_v2_adapter), is_trainable=False)
        model = model.merge_and_unload()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] saving merged BF16 weights + base tokenizer to {args.out_dir}...", flush=True)
    model.save_pretrained(str(args.out_dir), safe_serialization=True)
    tok.save_pretrained(str(args.out_dir))

    provenance = {
        "base_model": args.base_model,
        "sft_adapter": str(args.sft_adapter),
        "grpo_v2_adapter": str(args.grpo_v2_adapter) if args.grpo_v2_adapter else None,
        "merged_second": bool(args.merge_second),
        "dtype": "bfloat16",
        "elapsed_s": round(time.time() - t0, 2),
    }
    (args.out_dir / "merge_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[merge] DONE in {provenance['elapsed_s']}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

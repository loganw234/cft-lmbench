"""Local CUDA evaluation runner for HuggingFace / Unsloth models (base or LoRA).

Carries all battle-tested Windows-WSL / WDDM VRAM safety guards from cft-llm:
- Enforces `torch.cuda.set_per_process_memory_fraction(vram_fraction, 0)` so
  exceeding physical VRAM fails loudly instead of silently paging over PCIe.
- Enforces 100% CUDA parameter residency (`_assert_all_cuda`).
- Decodes with `skip_special_tokens=False` so `<think>...</think>` tags are
  preserved intact for `extract_program` (fixing the silent-strip trap).
- Exact `finish_reason` detection (`"length"` vs `"stop"`) + token counts +
  resumable line-by-line `completions.jsonl` checkpointing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from ..authority import CFT_FP256_COMMIT, CFT_FP256_PYTHON_TREE, TIER_IDS, load_authority
from ..benchmark.freeze import MANIFEST_PATH
from ..benchmark.suite import SUITE_VERSION, BenchmarkTask
from ..benchmark.types import DIFFICULTIES
from ..extract import ReasoningFormat, probe_reasoning_format, resolve_reasoning_format
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256, prompt_sha256_by_tier
from ..tiers import ALL_TIER_IDS, TierSpec, build_seeded_tier_spec
from .runner_api import select_tasks
from .stats import format_markdown_report, summarize_records


def _normalize_eos_ids(*sources: Any) -> set[int]:
    """Collect scalar or list EOS token IDs from tokenizer / generation_config (A2-06)."""
    ids: set[int] = set()
    for src in sources:
        if src is None:
            continue
        if isinstance(src, (list, tuple, set)):
            for x in src:
                if x is not None:
                    ids.add(int(x))
        else:
            ids.add(int(src))
    return ids


def _count_generated_tokens(
    gen_ids: list[int],
    *,
    eos_ids: set[int],
    pad_id: int | None,
) -> tuple[int, bool]:
    """Accurately count generated tokens & EOS termination even when pad_id == eos_id (A2-06)."""
    if not gen_ids:
        return 0, False
    # If any EOS token appears, generation stopped at the FIRST EOS token (inclusive).
    for idx, tok in enumerate(gen_ids):
        if tok in eos_ids:
            return idx + 1, True
    # Otherwise, strip pad tokens only when pad_id is distinct from eos_ids.
    if pad_id is not None and pad_id not in eos_ids:
        non_pad = [t for t in gen_ids if t != pad_id]
        return len(non_pad), False
    return len(gen_ids), False


def _verify_adapter_base_model(adapter: str, expected_model: str) -> None:
    """Refuse silent --model mismatch when loading a local LoRA adapter directory (A2-06)."""
    cfg_path = Path(adapter) / "adapter_config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return
    base = str(cfg.get("base_model_name_or_path") or "").strip()
    if not base:
        return
    exp_norm = expected_model.strip().rstrip("/").lower()
    base_norm = base.rstrip("/").lower()
    exp_leaf = exp_norm.split("/")[-1]
    base_leaf = base_norm.split("/")[-1]
    if base_norm != exp_norm and base_leaf != exp_leaf:
        raise ValueError(
            f"adapter base_model_name_or_path={base!r} does not match --model={expected_model!r}"
        )


def _set_seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _assert_all_cuda(model: Any) -> dict[str, Any]:
    """Verify every model parameter and active buffer lives in CUDA VRAM."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("vram-offload-detected: CUDA is not available")
    off_gpu: list[str] = []
    param_devices: set[str] = set()
    for name, p in model.named_parameters():
        param_devices.add(str(p.device))
        if p.device.type != "cuda":
            off_gpu.append(f"param:{name}@{p.device}")
    for name, b in model.named_buffers():
        if b.device.type != "cuda" and not name.endswith("rotary_emb.inv_freq"):
            off_gpu.append(f"buf:{name}@{b.device}")
    if off_gpu:
        raise RuntimeError(
            f"vram-offload-detected: {len(off_gpu)} tensors not on CUDA (first 5: {off_gpu[:5]})"
        )
    return {"all_params_on_cuda": True, "param_devices": sorted(param_devices)}


def _strip_trailing_special(text: str, eos_tokens: list[str]) -> str:
    """Strip trailing EOS / pad tokens while preserving `<think>` and `</think>`."""
    out = text
    changed = True
    while changed:
        changed = False
        for tok in eos_tokens:
            if tok and out.endswith(tok):
                out = out[: -len(tok)]
                changed = True
    return out


def _batch_seed(base_seed: int, batch: list[tuple[str, Any, int]]) -> int:
    """Derive a pause/resume-invariant deterministic seed from the batch's first item key."""
    tier, task, sidx = batch[0]
    digest = hashlib.sha256(f"{base_seed}:{tier}:{task.task_id}:{sidx}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def run_local_eval(
    *,
    model_name: str,
    out_dir: Path,
    adapter: str | None = None,
    label: str | None = None,
    tiers: tuple[str, ...] = TIER_IDS,
    difficulties: tuple[str, ...] | None = None,
    languages: tuple[str, ...] | None = None,
    families: tuple[str, ...] | None = None,
    limit_per_tier: int | None = None,
    samples_per_task: int = 1,
    load_in_4bit: bool = False,
    max_seq_length: int = 12288,
    max_new_tokens: int = 8192,
    batch_size: int = 1,
    vram_fraction: float = 0.78,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
    enable_thinking: bool = True,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    skip_probe: bool = False,
    bijection_seed: int | None = None,
) -> dict[str, Any]:
    """Run resumable batched local GPU evaluation across requested tiers."""
    # Validate inputs BEFORE touching CUDA or loading weights (A2-06).
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    resolved_fmt = resolve_reasoning_format(reasoning_format)
    work_items = select_tasks(
        tiers=tiers,
        difficulties=difficulties,
        languages=languages,
        families=families,
        limit_per_tier=limit_per_tier,
    )
    if not work_items:
        raise ValueError("no benchmark tasks matched the requested filters")
    if adapter:
        _verify_adapter_base_model(adapter, model_name)

    # Unsloth MUST be imported before transformers/peft/trl (deferred so module imports on CPU-only machines).
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch

    auth = load_authority()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "completions.jsonl"

    model_label = label or model_name

    def _tier_arg(tier_id: str, lang: str) -> str | TierSpec:
        if bijection_seed is not None and tier_id in ("B", "C"):
            return build_seeded_tier_spec(tier_id, lang, seed=bijection_seed)
        return tier_id

    existing: dict[tuple[str, str, int], dict[str, Any]] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            norm_t = str(rec["tier"]).upper()
            rec["tier"] = norm_t
            key = (norm_t, str(rec["task_id"]), int(rec.get("sample_idx", 0)))
            existing[key] = rec

    pending: list[tuple[str, BenchmarkTask, int]] = [
        (tier, task, sidx)
        for tier, task in work_items
        for sidx in range(samples_per_task)
        if (tier, task.task_id, sidx) not in existing
    ]

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and 0.0 < vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(vram_fraction, 0)

    total = len(work_items) * samples_per_task
    done_count = total - len(pending)
    print(
        f"== Local Eval: model={model_label} load={adapter or model_name} gpu={gpu_name} "
        f"4bit={load_in_4bit} batch={batch_size} max_new={max_new_tokens} vram_cap={vram_fraction:.2f}\n"
        f"   total={total} cached={done_count} pending={len(pending)} out_dir={out_dir}",
        flush=True,
    )

    if pending:
        t_load0 = time.time()
        load_target = adapter if adapter else model_name
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_target,
            max_seq_length=max_seq_length,
            dtype=torch.bfloat16,
            load_in_4bit=load_in_4bit,
            device_map={"": 0},
        )
        FastLanguageModel.for_inference(model)
        vram_check = _assert_all_cuda(model)

        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None

        eos_ids = _normalize_eos_ids(
            tokenizer.eos_token_id,
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        )
        gen_eos_arg: int | list[int] | None = (
            sorted(eos_ids)[0] if len(eos_ids) == 1 else (sorted(eos_ids) if eos_ids else None)
        )
        eos_strs = [t for t in (tokenizer.eos_token, tokenizer.pad_token, "<|im_end|>", "<|endoftext|>", "<|end|>") if t]
        alloc_mib = int(torch.cuda.memory_allocated(0) // (1024 * 1024))
        print(
            f"   loaded in {time.time() - t_load0:.1f}s | {vram_check} | weights_vram={alloc_mib} MiB",
            flush=True,
        )

        probed = skip_probe or bool(existing) or resolved_fmt != "auto"
        bs = max(1, batch_size)
        for batch_start in range(0, len(pending), bs):
            batch = pending[batch_start : batch_start + bs]
            _set_seed(_batch_seed(seed, batch))

            prompt_texts: list[str] = []
            for tier, task, _sidx in batch:
                t_spec = _tier_arg(tier, task.language)
                messages = [
                    {"role": "system", "content": task.system_prompt(t_spec)},
                    {"role": "user", "content": task.prompt},
                ]
                try:
                    ptxt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                except TypeError:
                    ptxt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                prompt_texts.append(ptxt)

            inputs = tokenizer(
                prompt_texts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            padded_in_len = int(inputs["input_ids"].shape[1])
            actual_in_lens = [int(mask.sum().item()) for mask in inputs["attention_mask"]]

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": gen_eos_arg,
            }
            if temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
            else:
                gen_kwargs["do_sample"] = False

            t0 = time.monotonic()
            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)
            batch_elapsed = time.monotonic() - t0
            per_item_lat = round(batch_elapsed / len(batch), 3)

            with open(jsonl_path, "a", encoding="utf-8", newline="\n") as fh:
                for i, (tier, task, sidx) in enumerate(batch):
                    gen_ids = out_ids[i, padded_in_len:]
                    gen_list = [int(x) for x in gen_ids.tolist()]
                    n_gen, hit_eos = _count_generated_tokens(
                        gen_list, eos_ids=eos_ids, pad_id=tokenizer.pad_token_id
                    )
                    finish_reason = "length" if (n_gen >= max_new_tokens and not hit_eos) else "stop"

                    raw_text = tokenizer.decode(gen_ids[:n_gen], skip_special_tokens=False)
                    content = _strip_trailing_special(raw_text, eos_strs)

                    if not probed:
                        pr = probe_reasoning_format(
                            content,
                            expected_lang=task.language,
                            finish_reason=finish_reason,
                        )
                        print(f"[preflight] {pr.message}", flush=True)
                        probed = True
                        if pr.status == "needs_user_input":
                            raise RuntimeError(
                                f"Preflight stopped: {pr.message} "
                                f"(re-run with --think-format <name|none> or --think-tags <open> <close> or --skip-probe)"
                            )

                    t_spec = _tier_arg(tier, task.language)
                    v = task.score(
                        auth,
                        content,
                        tier=t_spec,
                        reasoning_format=resolved_fmt,
                        finish_reason=finish_reason,
                    )
                    rec = {
                        "tier": tier,
                        "task_id": task.task_id,
                        "language": task.language,
                        "family": task.family,
                        "difficulty": task.difficulty,
                        "sample_idx": sidx,
                        "passed": v.passed,
                        "reward": v.reward,
                        "failure_code": v.failure_code,
                        "failure_detail": v.failure_detail,
                        "canonical_hash": v.canonical_hash,
                        "prior_leakage": v.prior_leakage,
                        "prior_slip_pair": v.prior_slip_pair,
                        "prior_slip_pairs": list(v.prior_slip_pairs),
                        "detected_format": v.detected_format,
                        "metrics": v.metrics,
                        "content": content,
                        "reasoning_content": None,
                        "finish_reason": finish_reason,
                        "usage": {
                            "prompt_tokens": actual_in_lens[i],
                            "completion_tokens": n_gen,
                        },
                        "latency_s": per_item_lat,
                        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    existing[(tier, task.task_id, sidx)] = rec
                    done_count += 1
                    status = "PASS" if rec["passed"] else f"FAIL({rec['failure_code']}{',PRIOR' if rec['prior_leakage'] else ''})"
                    print(
                        f"  [{done_count:4d}/{total:4d}] Tier {tier} {task.task_id} ({task.difficulty}): "
                        f"{status} ({n_gen} tok, {per_item_lat}s)",
                        flush=True,
                    )

    ordered_keys = [
        (tier, task.task_id, sidx)
        for tier, task in work_items
        for sidx in range(samples_per_task)
    ]
    seen_ordered = set(ordered_keys)
    extra_keys = sorted(k for k in existing if k not in seen_ordered)
    ordered_recs = [existing[k] for k in ordered_keys if k in existing] + [existing[k] for k in extra_keys]
    manifest_sha = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest() if MANIFEST_PATH.is_file() else None
    resolved_fmt_label = (
        resolved_fmt.name if isinstance(resolved_fmt, ReasoningFormat) else str(resolved_fmt)
    )
    tiers_present = [t for t in ALL_TIER_IDS if any(str(r.get("tier")) == t for r in ordered_recs)]
    run_meta = {
        "suite_version": SUITE_VERSION,
        "manifest_sha256": manifest_sha,
        "authority_commit": CFT_FP256_COMMIT,
        "authority_python_tree": CFT_FP256_PYTHON_TREE,
        "prompt_version": PROMPT_VERSION,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "prompt_sha256_by_tier": prompt_sha256_by_tier(bijection_seed=bijection_seed),
        "bijection_seed": bijection_seed,
        "model_name": model_name,
        "adapter": adapter,
        "load_in_4bit": load_in_4bit,
        "gpu": gpu_name,
        "max_new_tokens": max_new_tokens,
        "max_seq_length": max_seq_length,
        "batch_size": batch_size,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "enable_thinking": enable_thinking,
        "reasoning_format": resolved_fmt_label,
        "tiers": tiers_present,
        "tiers_requested": list(tiers),
        "difficulties": list(difficulties) if difficulties else list(DIFFICULTIES),
        "limit_per_tier": limit_per_tier,
        "samples_per_task": samples_per_task,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    summary = summarize_records(
        ordered_recs,
        model_name=model_label,
        run_meta=run_meta,
        auth=auth,
        reasoning_format=resolved_fmt,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "report.md").write_text(format_markdown_report(summary), encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local CUDA evaluation runner for cft-lmbench")
    ap.add_argument("--model", required=True, help="HF repo or local path (e.g. unsloth/Qwen3-1.7B)")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    ap.add_argument("--label", default=None, help="Display model name in summary/report")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tiers", default="A,B,C,D")
    ap.add_argument("--difficulties", default=None)
    ap.add_argument("--languages", default=None)
    ap.add_argument("--families", default=None)
    ap.add_argument("--limit-per-tier", type=int, default=None)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--max-seq-length", type=int, default=12288)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--vram-fraction", type=float, default=0.78)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--think-format", default="auto")
    ap.add_argument("--think-tags", nargs=2, metavar=("OPEN", "CLOSE"), default=None)
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--bijection-seed", type=int, default=None)
    args = ap.parse_args(argv)

    tiers = tuple(t.strip().upper() for t in args.tiers.split(",") if t.strip())
    diffs = tuple(d.strip() for d in args.difficulties.split(",") if d.strip()) if args.difficulties else None
    langs = tuple(l.strip() for l in args.languages.split(",") if l.strip()) if args.languages else None
    fams = tuple(f.strip() for f in args.families.split(",") if f.strip()) if args.families else None
    rf = tuple(args.think_tags) if args.think_tags else args.think_format

    summary = run_local_eval(
        model_name=args.model,
        out_dir=Path(args.out_dir),
        adapter=args.adapter,
        label=args.label,
        tiers=tiers,
        difficulties=diffs,
        languages=langs,
        families=fams,
        limit_per_tier=args.limit_per_tier,
        samples_per_task=args.samples,
        load_in_4bit=args.load_in_4bit,
        max_seq_length=args.max_seq_length,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        vram_fraction=args.vram_fraction,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        enable_thinking=not args.no_thinking,
        reasoning_format=rf,
        skip_probe=args.skip_probe,
        bijection_seed=args.bijection_seed,
    )
    print("\n" + format_markdown_report(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

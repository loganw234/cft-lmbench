"""Offline scorer & summarizer for raw completion JSONL files (subagents, vLLM dumps, re-scoring)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from ..authority import CFT_FP256_COMMIT, CFT_FP256_PYTHON_TREE, load_authority
from ..benchmark.freeze import MANIFEST_PATH
from ..benchmark.suite import SUITE_VERSION, build_benchmark_v1
from ..extract import ReasoningFormat, resolve_reasoning_format
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256, prompt_sha256_by_tier
from ..tiers import ALL_TIER_IDS, build_seeded_tier_spec
from .stats import format_markdown_report, summarize_records


def _safe_source_label(p: Path) -> str:
    parts = p.as_posix().split("/")
    for anchor in ("runs", "results", "artifacts"):
        if anchor in parts:
            return "/".join(parts[parts.index(anchor) :])
    return p.name


def score_completions_file(
    input_jsonl: Path,
    *,
    out_dir: Path,
    model_name: str,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    dedup_last: bool = False,
    bijection_seed: int | None = None,
) -> dict[str, Any]:
    """Score a JSONL of `{tier, task_id, content, [reasoning_content, finish_reason, sample_idx]}`."""
    auth = load_authority()
    tasks = {t.task_id: t for t in build_benchmark_v1()}
    fmt = resolve_reasoning_format(reasoning_format)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, str, int]] = []

    for line in Path(input_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        tid = str(raw["task_id"])
        tier = str(raw["tier"]).upper()
        if tier not in ALL_TIER_IDS:
            raise ValueError(f"unknown tier {tier!r} in {input_jsonl}")
        if tid not in tasks:
            raise ValueError(f"unknown task_id {tid!r} in {input_jsonl}")
        sidx = int(raw.get("sample_idx", 0))
        key = (tier, tid, sidx)
        if key in scored_by_key and not dedup_last:
            raise ValueError(
                f"duplicate (tier, task_id, sample_idx) key {key} in {input_jsonl} "
                f"(pass dedup_last=True / --dedup-last to keep last entry)"
            )
        task = tasks[tid]
        t_arg = build_seeded_tier_spec(tier, task.language, seed=bijection_seed) if (bijection_seed is not None and tier in ("B", "C")) else tier
        v = task.score(
            auth,
            str(raw.get("content", "")),
            tier=t_arg,
            reasoning_format=fmt,
            reasoning_text=raw.get("reasoning_content") or raw.get("reasoning"),
            finish_reason=raw.get("finish_reason"),
        )
        rec = dict(raw)
        rec.update({
            "tier": tier,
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
        })
        if key not in scored_by_key:
            ordered_keys.append(key)
        scored_by_key[key] = rec

    scored = [scored_by_key[k] for k in ordered_keys]

    scored_path = out_dir / "scored.jsonl"
    scored_path.write_text(
        "\n".join(json.dumps(r) for r in scored) + ("\n" if scored else ""),
        encoding="utf-8",
        newline="\n",
    )

    fmt_label = fmt.name if isinstance(fmt, ReasoningFormat) else str(fmt)
    summary = summarize_records(
        scored,
        model_name=model_name,
        run_meta={
            "suite_version": SUITE_VERSION,
            "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest() if MANIFEST_PATH.is_file() else None,
            "authority_commit": CFT_FP256_COMMIT,
            "authority_python_tree": CFT_FP256_PYTHON_TREE,
            "prompt_version": PROMPT_VERSION,
            "prompt_bundle_sha256": prompt_bundle_sha256(),
            "prompt_sha256_by_tier": prompt_sha256_by_tier(bijection_seed=bijection_seed),
            "bijection_seed": bijection_seed,
            "reasoning_format": fmt_label,
            "source_file": _safe_source_label(Path(input_jsonl)),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        auth=auth,
        reasoning_format=fmt,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "report.md").write_text(format_markdown_report(summary), encoding="utf-8", newline="\n")
    return summary

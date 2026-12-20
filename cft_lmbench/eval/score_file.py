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
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256
from .stats import format_markdown_report, summarize_records


def score_completions_file(
    input_jsonl: Path,
    *,
    out_dir: Path,
    model_name: str,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
) -> dict[str, Any]:
    """Score a JSONL of `{tier, task_id, content, [reasoning_content, finish_reason, sample_idx]}`."""
    auth = load_authority()
    tasks = {t.task_id: t for t in build_benchmark_v1()}
    fmt = resolve_reasoning_format(reasoning_format)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored: list[dict[str, Any]] = []

    for line in Path(input_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        tid = str(raw["task_id"])
        tier = str(raw["tier"]).upper()
        if tid not in tasks:
            raise ValueError(f"unknown task_id {tid!r} in {input_jsonl}")
        task = tasks[tid]
        v = task.score(
            auth,
            str(raw.get("content", "")),
            tier=tier,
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
            "sample_idx": int(raw.get("sample_idx", 0)),
            "passed": v.passed,
            "reward": v.reward,
            "failure_code": v.failure_code,
            "failure_detail": v.failure_detail,
            "canonical_hash": v.canonical_hash,
            "prior_leakage": v.prior_leakage,
            "prior_slip_pair": v.prior_slip_pair,
            "detected_format": v.detected_format,
            "metrics": v.metrics,
        })
        scored.append(rec)

    scored_path = out_dir / "scored.jsonl"
    scored_path.write_text(
        "\n".join(json.dumps(r) for r in scored) + ("\n" if scored else ""),
        encoding="utf-8",
        newline="\n",
    )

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
            "source_file": str(input_jsonl),
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "report.md").write_text(format_markdown_report(summary), encoding="utf-8", newline="\n")
    return summary

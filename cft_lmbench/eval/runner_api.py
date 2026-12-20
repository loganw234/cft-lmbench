"""OpenAI-compatible unified evaluation runner with 1-sample preflight format probe.

Works identically with:
- DeepSeek API (`https://api.deepseek.com/v1`, model `deepseek-reasoner` / `deepseek-chat`)
- Local llama.cpp / vLLM servers (e.g. `http://p40-box.local:8080/v1`, `http://localhost:8000/v1`)
- OpenAI / OpenRouter / Gemini OpenAI-compat endpoints

Features:
- 1-sample preflight reasoning-format probe (`probe_reasoning_format`) before launching
  the full sweep; stops cleanly (or prompts interactively if TTY) if an unrecognized
  reasoning tag wrapper is encountered.
- Resumable JSONL logging (`completions.jsonl`) keyed by `(tier, task_id, sample_idx)`.
- Exact capture of `content`, `reasoning_content`, `finish_reason`, token counts, and latency.
- Mechanical scoring via pinned `cft-fp256` authority + full Wilson/McNemar summary report.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from ..authority import CFT_FP256_COMMIT, CFT_FP256_PYTHON_TREE, TIER_IDS, load_authority
from ..benchmark.freeze import MANIFEST_PATH
from ..benchmark.suite import SUITE_VERSION, BenchmarkTask, build_benchmark_v1
from ..benchmark.types import DIFFICULTIES
from ..extract import (
    ReasoningFormat,
    interactive_resolve_format,
    probe_reasoning_format,
    resolve_reasoning_format,
)
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256, prompt_sha256_by_tier
from ..tiers import ALL_TIER_IDS, TierSpec, build_seeded_tier_spec
from .stats import format_markdown_report, summarize_records


def _chat_completion_http(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float | None,
    timeout_s: float = 300.0,
    extra_body: dict[str, Any] | None = None,
    system_mode: str = "system",
) -> dict[str, Any]:
    """Zero-dependency OpenAI-compatible /chat/completions POST via urllib."""
    if system_mode == "system":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    elif system_mode == "user-prefix":
        messages = [
            {"role": "user", "content": f"{system_prompt}\n\n---\n\n{user_prompt}"},
        ]
    else:
        raise ValueError(f"unknown system_mode {system_mode!r}; expected 'system' or 'user-prefix'")

    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if extra_body:
        payload.update(extra_body)

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "cft-lmbench/1.3",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    elapsed = time.monotonic() - t0
    data = json.loads(raw)

    if not isinstance(data, dict):
        raise RuntimeError(f"unexpected non-object API response: {raw[:200]}")
    if data.get("error"):
        raise RuntimeError(f"API error payload in HTTP 200 response: {data['error']}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"API response missing choices: {raw[:300]}")

    choice = choices[0] or {}
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or None
    finish_reason = choice.get("finish_reason")
    usage = data.get("usage") or {}
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": finish_reason,
        "usage": usage,
        "server_model": data.get("model"),
        "latency_s": round(elapsed, 3),
    }


def _call_with_retry(fn, *, max_retries: int = 4, base_delay: float = 2.0) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            http_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            last_exc = http_err
            # Don't retry 400/401/403/404/422 client/schema errors (R2-16)
            if exc.code in (400, 401, 403, 404, 422):
                raise http_err from exc
        except Exception as exc:
            last_exc = exc
        if attempt + 1 < max_retries:
            time.sleep(base_delay * (2 ** attempt))
    raise RuntimeError(f"API call failed after {max_retries} attempts: {last_exc}") from last_exc


def select_tasks(
    *,
    tiers: tuple[str, ...] = TIER_IDS,
    difficulties: tuple[str, ...] | None = None,
    languages: tuple[str, ...] | None = None,
    families: tuple[str, ...] | None = None,
    limit_per_tier: int | None = None,
) -> list[tuple[str, BenchmarkTask]]:
    """Select balanced paired `(tier, task)` instances.

    When `limit_per_tier` is set (e.g. smoke testing), selects evenly across
    languages and difficulties so every tier gets the EXACT same task subset!
    """
    norm_tiers = tuple(str(t).strip().upper() for t in tiers)
    invalid_tiers = [t for t in norm_tiers if t not in ALL_TIER_IDS]
    if invalid_tiers:
        raise ValueError(f"unknown tier(s): {invalid_tiers} (valid: {ALL_TIER_IDS})")
    all_tasks = build_benchmark_v1()
    filtered = [
        t for t in all_tasks
        if (not difficulties or t.difficulty in difficulties)
        and (not languages or t.language in languages)
        and (not families or t.family in families)
    ]

    if limit_per_tier is not None and limit_per_tier < len(filtered):
        # Stratified round-robin across (difficulty, language) while interleaving
        # families inside each stratum so small smoke cuts cover all difficulties,
        # both languages, and maximum family diversity.
        buckets: dict[tuple[str, str], list[BenchmarkTask]] = {}
        for t in filtered:
            buckets.setdefault((t.difficulty, t.language), []).append(t)
        # Interleave families within each (difficulty, language) bucket
        for k, btasks in buckets.items():
            by_fam: dict[str, list[BenchmarkTask]] = {}
            for t in btasks:
                by_fam.setdefault(t.family, []).append(t)
            fkeys = sorted(by_fam.keys())
            interleaved: list[BenchmarkTask] = []
            fidx = 0
            while any(by_fam.values()):
                fk = fkeys[fidx % len(fkeys)]
                if by_fam[fk]:
                    interleaved.append(by_fam[fk].pop(0))
                fidx += 1
            buckets[k] = interleaved
        keys = sorted(buckets.keys())
        chosen: list[BenchmarkTask] = []
        idx = 0
        while len(chosen) < limit_per_tier and any(buckets.values()):
            k = keys[idx % len(keys)]
            if buckets[k]:
                chosen.append(buckets[k].pop(0))
            idx += 1
        filtered = chosen

    return [(tier, t) for tier in norm_tiers for t in filtered]


def run_api_eval(
    *,
    base_url: str,
    model: str,
    out_dir: Path,
    api_key: str = "",
    label: str | None = None,
    tiers: tuple[str, ...] = TIER_IDS,
    difficulties: tuple[str, ...] | None = None,
    languages: tuple[str, ...] | None = None,
    families: tuple[str, ...] | None = None,
    limit_per_tier: int | None = None,
    samples_per_task: int = 1,
    max_tokens: int = 8192,
    temperature: float | None = 0.0,
    workers: int = 4,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    skip_probe: bool = False,
    interactive: bool = False,
    expect_reasoning: bool = False,
    system_mode: str = "system",
    seed: int | None = None,
    timeout_s: float = 300.0,
    extra_body: dict[str, Any] | None = None,
    bijection_seed: int | None = None,
) -> dict[str, Any]:
    """Execute a resumable OpenAI-compatible evaluation and emit reports."""
    if system_mode not in ("system", "user-prefix"):
        raise ValueError(f"unknown system_mode {system_mode!r}; expected 'system' or 'user-prefix'")
    auth = load_authority()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "completions.jsonl"

    model_label = label or model
    norm_tiers = tuple(str(t).strip().upper() for t in tiers)
    resolved_fmt = resolve_reasoning_format(reasoning_format)
    req_fmt_label = (
        reasoning_format.name
        if isinstance(reasoning_format, ReasoningFormat)
        else (f"{reasoning_format[0]}|{reasoning_format[1]}" if isinstance(reasoning_format, tuple) else str(reasoning_format or "auto"))
    )
    work_items = select_tasks(
        tiers=norm_tiers,
        difficulties=difficulties,
        languages=languages,
        families=families,
        limit_per_tier=limit_per_tier,
    )
    if not work_items:
        raise ValueError("no benchmark tasks matched the requested filters")

    def _tier_arg(tier_id: str, lang: str) -> str | TierSpec:
        if bijection_seed is not None and tier_id in ("B", "C"):
            return build_seeded_tier_spec(tier_id, lang, seed=bijection_seed)
        return tier_id

    def _body_for_sample(sidx: int) -> dict[str, Any] | None:
        eb = dict(extra_body) if extra_body else {}
        if seed is not None:
            eb["seed"] = int(seed) + sidx
        elif "seed" in eb and isinstance(eb["seed"], int) and sidx > 0:
            eb["seed"] = int(eb["seed"]) + sidx
        return eb or None

    # Load existing completed records for exact resume.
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

    existing_server_models: set[str] = {
        str(r["server_model"]) for r in existing.values() if r.get("server_model")
    }
    probe_format_seen: str | None = None

    # 1-sample preflight probe on the LONGEST selected (tier, task) prompt so both
    # reasoning-format AND context-length admission are validated on call #1 (R2-14).
    if not skip_probe and not existing:
        p_tier, p_task = max(
            work_items,
            key=lambda it: len(it[1].system_prompt(_tier_arg(it[0], it[1].language))) + len(it[1].prompt),
        )
        p_spec = _tier_arg(p_tier, p_task.language)
        print(
            f"[preflight] probing {model_label} ({model}) on longest prompt ({p_tier}, {p_task.task_id}) "
            f"[system_mode={system_mode}, fmt={req_fmt_label}, expect_reasoning={expect_reasoning}]...",
            flush=True,
        )
        resp = _call_with_retry(
            lambda: _chat_completion_http(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=p_task.system_prompt(p_spec),
                user_prompt=p_task.prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
                extra_body=_body_for_sample(0),
                system_mode=system_mode,
            )
        )
        probe = probe_reasoning_format(
            resp["content"],
            expected_lang=p_task.language,
            reasoning_format=resolved_fmt,
            reasoning_text=resp["reasoning_content"],
            finish_reason=resp["finish_reason"],
            expect_reasoning=expect_reasoning,
        )
        probe_format_seen = probe.format_name
        print(f"[preflight] {probe.message}", flush=True)
        if probe.status == "needs_user_input":
            if interactive and sys.stdin.isatty():
                resolved_fmt = interactive_resolve_format(probe)
            else:
                raise RuntimeError(
                    f"Preflight stopped: {probe.message} "
                    f"(re-run with --think-format <name|none> or --think-tags <open> <close>)"
                )
        # Keep the probe completion as sample 0 of the probed task so zero tokens are wasted!
        v = p_task.score(
            auth,
            resp["content"],
            tier=p_spec,
            reasoning_format=resolved_fmt,
            reasoning_text=resp["reasoning_content"],
            finish_reason=resp["finish_reason"],
        )
        rec = {
            "tier": p_tier,
            "task_id": p_task.task_id,
            "language": p_task.language,
            "family": p_task.family,
            "difficulty": p_task.difficulty,
            "sample_idx": 0,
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
            "content": resp["content"],
            "reasoning_content": resp["reasoning_content"],
            "finish_reason": resp["finish_reason"],
            "usage": resp["usage"],
            "server_model": resp.get("server_model"),
            "latency_s": resp["latency_s"],
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with open(jsonl_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        existing[(p_tier, p_task.task_id, 0)] = rec
        if resp.get("server_model"):
            existing_server_models.add(str(resp["server_model"]))

    pending = [
        (tier, task, sidx)
        for tier, task in work_items
        for sidx in range(samples_per_task)
        if (tier, task.task_id, sidx) not in existing
    ]

    total = len(work_items) * samples_per_task
    done_count = total - len(pending)
    print(f"[eval] model={model_label} api_model={model} total={total} cached={done_count} pending={len(pending)} workers={workers}", flush=True)

    write_lock = threading.Lock()
    score_lock = threading.Lock()
    cancel_ev = threading.Event()

    def _run_one(item: tuple[str, BenchmarkTask, int]) -> dict[str, Any] | None:
        if cancel_ev.is_set():
            return None
        tier, task, sidx = item
        t_spec = _tier_arg(tier, task.language)
        resp = _call_with_retry(
            lambda: _chat_completion_http(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=task.system_prompt(t_spec),
                user_prompt=task.prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_s=timeout_s,
                extra_body=_body_for_sample(sidx),
                system_mode=system_mode,
            )
        )
        srv_mod = resp.get("server_model")
        if existing_server_models and srv_mod and str(srv_mod) not in existing_server_models:
            raise RuntimeError(
                f"resume server_model mismatch: existing={sorted(existing_server_models)}, got={srv_mod!r}"
            )
        with score_lock:
            v = task.score(
                auth,
                resp["content"],
                tier=t_spec,
                reasoning_format=resolved_fmt,
                reasoning_text=resp["reasoning_content"],
                finish_reason=resp["finish_reason"],
            )
        return {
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
            "content": resp["content"],
            "reasoning_content": resp["reasoning_content"],
            "finish_reason": resp["finish_reason"],
            "usage": resp["usage"],
            "server_model": srv_mod,
            "latency_s": resp["latency_s"],
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    first_exc: Exception | None = None
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_run_one, it) for it in pending]
            for fut in as_completed(futs):
                if fut.cancelled():
                    continue
                try:
                    rec = fut.result()
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
                        cancel_ev.set()
                        for other in futs:
                            other.cancel()
                    continue
                if rec is None:
                    continue
                key = (str(rec["tier"]), str(rec["task_id"]), int(rec["sample_idx"]))
                with write_lock:
                    with open(jsonl_path, "a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    existing[key] = rec
                    done_count += 1
                    status = "PASS" if rec["passed"] else f"FAIL({rec['failure_code']}{',PRIOR' if rec['prior_leakage'] else ''})"
                    print(
                        f"  [{done_count:4d}/{total:4d}] Tier {rec['tier']} {rec['task_id']} ({rec['difficulty']}): "
                        f"{status} ({rec['latency_s']}s)",
                        flush=True,
                    )

    if first_exc is not None:
        raise first_exc

    # Preserve deterministic ordering across all records present in this out_dir (A2-19)
    ordered_keys = [
        (tier, task.task_id, sidx)
        for tier, task in work_items
        for sidx in range(samples_per_task)
    ]
    seen_ordered = set(ordered_keys)
    extra_keys = sorted(k for k in existing if k not in seen_ordered)
    ordered_recs = [existing[k] for k in ordered_keys if k in existing] + [existing[k] for k in extra_keys]

    import hashlib as _hl
    manifest_sha = _hl.sha256(MANIFEST_PATH.read_bytes()).hexdigest() if MANIFEST_PATH.is_file() else None
    tiers_present = [t for t in ALL_TIER_IDS if any(str(r.get("tier")) == t for r in ordered_recs)]
    server_models_seen = sorted({str(r["server_model"]) for r in ordered_recs if r.get("server_model")})
    resolved_fmt_label = (
        resolved_fmt.name if isinstance(resolved_fmt, ReasoningFormat) else str(resolved_fmt)
    )
    run_meta = {
        "suite_version": SUITE_VERSION,
        "manifest_sha256": manifest_sha,
        "authority_commit": CFT_FP256_COMMIT,
        "authority_python_tree": CFT_FP256_PYTHON_TREE,
        "prompt_version": PROMPT_VERSION,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "prompt_sha256_by_tier": prompt_sha256_by_tier(bijection_seed=bijection_seed),
        "bijection_seed": bijection_seed,
        "label": model_label,
        "api_model": model,
        "server_models_seen": server_models_seen,
        "base_url": base_url,
        "system_mode": system_mode,
        "reasoning_format_requested": req_fmt_label,
        "reasoning_format": resolved_fmt_label,
        "probe_format": probe_format_seen,
        "expect_reasoning": expect_reasoning,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "extra_body": extra_body,
        "tiers": tiers_present,
        "tiers_requested": list(norm_tiers),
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

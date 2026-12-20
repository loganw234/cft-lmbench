"""Paired statistical analysis for 4-tier semantic-shift benchmark runs.

Computes:
- Exact 95% Wilson score confidence intervals per tier, language, difficulty, and family.
- Exact two-sided paired McNemar p-values across every tier pair (A/B/C/D).
- Tier-D false-prior trap diagnostics (`prior_leakage_rate`, `prior_leakage_among_failures`,
  stratified by difficulty L1..L4).
- Failure-code taxonomy per tier.
- Clean Markdown + machine-readable JSON summaries compatible with StoryDocs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Any, Iterable

from ..authority import Authority, LANGUAGES, TIER_IDS, TIER_NAMES
from ..benchmark.types import DIFFICULTIES
from ..extract import extract_program
from ..tiers import ALL_TIER_IDS, ALL_TIER_NAMES, CanonicalTokenLeakError, surface_to_canonical

FAILURE_BUCKETS: tuple[str, ...] = (
    "passed",
    "truncated_thinking",
    "truncated_output",
    "extraction_refusal",
    "canonical_token_leak",
    "frontend_compile_or_asm_refusal",
    "directive_mismatch",
    "requirement_violation",
    "pure_prior_leakage",
    "partial_prior_slip",
    "runtime_or_semantic_error",
)
_FAILURE_BUCKET_SET: frozenset[str] = frozenset(FAILURE_BUCKETS)


def classify_row_bucket(
    row: dict[str, Any],
    *,
    auth: Authority | None = None,
    reasoning_format: Any = "auto",
) -> str:
    """Assign a mutually exclusive failure-mode bucket (authority-verified when `auth` is provided).

    Mirrors cft-llm Round 9 F-03: never relies on a fragile allowlist to separate front-end
    compile/assemble refusals from semantic/runtime failures when `auth` is supplied.
    """
    if row.get("passed"):
        return "passed"
    code = str(row.get("failure_code") or "")
    if code == "truncated-thinking":
        return "truncated_thinking"
    if code == "truncated-output":
        return "truncated_output"
    if code in ("empty-response", "no-code-block", "unknown-reasoning-format"):
        return "extraction_refusal"
    if code == "canonical-token-leak":
        return "canonical_token_leak"
    if row.get("prior_leakage"):
        return "pure_prior_leakage"
    if row.get("prior_slip_pair"):
        return "partial_prior_slip"
    if code in ("format-mismatch", "rounding-mismatch", "integrator-mismatch"):
        return "directive_mismatch"
    if code.startswith("requirement-") or code == "cftl-missing-required-op":
        return "requirement_violation"

    if auth is not None and row.get("content") is not None:
        lang = str(row.get("language") or "")
        tier = str(row.get("tier") or "A")
        ext = extract_program(
            str(row.get("content", "")),
            expected_lang=lang,
            reasoning_format=reasoning_format,
            reasoning_text=row.get("reasoning_content") or row.get("reasoning"),
            finish_reason=row.get("finish_reason"),
        )
        if not ext.ok:
            if ext.failure_code == "truncated-thinking":
                return "truncated_thinking"
            if ext.failure_code == "truncated-output":
                return "truncated_output"
            return "extraction_refusal"
        try:
            canon = surface_to_canonical(ext.source, tier, lang)
        except CanonicalTokenLeakError:
            return "canonical_token_leak"
        if lang == "cftl":
            try:
                sys_obj = auth.lang.compile_text(canon, "<classify.cftl>")
                auth.cftc.compile_graph(
                    sys_obj.graph,
                    steps=1,
                    target="sw",
                    stem=sys_obj.graph.system,
                    source="<classify.cftl>",
                    source_bytes=canon.encode("utf-8"),
                )
            except Exception:
                return "frontend_compile_or_asm_refusal"
        elif lang == "cfta":
            try:
                img = auth.asm.assemble_image(canon, "<classify.cfta>")
                auth.seq.Program.from_bytes(img.to_bytes(), scratch_depth=img.scratch_depth)
            except Exception:
                return "frontend_compile_or_asm_refusal"
        return "runtime_or_semantic_error"

    precomputed = row.get("bucket")
    if isinstance(precomputed, str) and precomputed in _FAILURE_BUCKET_SET and precomputed != "passed":
        return precomputed
    if code.startswith(("cftl-check:", "cftl-parse:", "cftl-compile:", "cfta-asm:")):
        return "frontend_compile_or_asm_refusal"
    return "runtime_or_semantic_error"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (rate, lo, hi) in [0, 1] using the Wilson score interval."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid Wilson CI counts: k={k}, n={n}")
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return p, lo, hi


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. pass@k estimator for n samples with c passes."""
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def exact_mcnemar_log10_p(n10: int, n01: int) -> float:
    """Base-10 log of exact two-sided paired McNemar p-value (never underflows to -inf)."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"McNemar discordant counts must be non-negative: n10={n10}, n01={n01}")
    n = n10 + n01
    if n == 0:
        return 0.0
    k = min(n10, n01)
    log2 = math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - (n - 1) * log2
        for i in range(k + 1)
    ]
    m = max(log_terms)
    ln_p = min(0.0, m + math.log(sum(math.exp(lt - m) for lt in log_terms)))
    return ln_p / math.log(10.0)


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided paired McNemar p-value via symmetric Binomial(n10+n01, 0.5).

    Uses log-space summation (`exp(m + log(sum))`) so large paired counts neither
    overflow float conversion nor annihilate representable subnormal p-values.
    """
    if n10 < 0 or n01 < 0:
        raise ValueError(f"McNemar discordant counts must be non-negative: n10={n10}, n01={n01}")
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1))
        return float(min(1.0, math.ldexp(tail, 1 - n)))
    log2 = math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - (n - 1) * log2
        for i in range(k + 1)
    ]
    m = max(log_terms)
    ln_total = m + math.log(sum(math.exp(lt - m) for lt in log_terms))
    return float(min(1.0, math.exp(ln_total)))


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni family-wise error-rate adjustment."""
    m = len(pvals)
    if m == 0:
        return {}
    ordered = sorted(pvals.items(), key=lambda kv: (float(kv[1]), kv[0]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, raw_p) in enumerate(ordered):
        p_adj = min(1.0, max(running_max, (m - idx) * float(raw_p)))
        running_max = p_adj
        adjusted[key] = p_adj
    return {k: adjusted[k] for k in pvals}


def _paired_task_permutation_p(
    diffs: list[float],
    *,
    n_perm: int = 10000,
    seed: int = 20261219,
) -> float:
    """Two-sided paired sign-flip permutation test over per-task pass-rate differences."""
    nz = [d for d in diffs if d != 0.0]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.getrandbits(1) else -d for d in nz)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def _task_cluster_bootstrap_ci(
    task_rates: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> tuple[float, float]:
    """Deterministic task-cluster bootstrap 95% CI on mean per-task rate (for k > 1)."""
    n = len(task_rates)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        r = task_rates[0]
        return r, r
    rng = random.Random(seed)
    draws = [
        sum(task_rates[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    ]
    draws.sort()
    def _q(q: float) -> float:
        pos = q * (len(draws) - 1)
        lo_i = int(math.floor(pos))
        hi_i = min(len(draws) - 1, lo_i + 1)
        frac = pos - lo_i
        return draws[lo_i] * (1.0 - frac) + draws[hi_i] * frac
    return max(0.0, _q(0.025)), min(1.0, _q(0.975))


def _group_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    passed = sum(1 for r in recs if r.get("passed"))
    by_task: dict[str, list[bool]] = defaultdict(list)
    for r in recs:
        by_task[str(r["task_id"])].append(bool(r.get("passed")))
    max_k = max((len(v) for v in by_task.values()), default=0)

    if max_k <= 1:
        rate, lo, hi = wilson_ci(passed, n)
        ci_method = "wilson"
        pak = rate
    else:
        task_rates = [sum(v) / len(v) for v in by_task.values()]
        rate = sum(task_rates) / len(task_rates) if task_rates else 0.0
        lo, hi = _task_cluster_bootstrap_ci(task_rates)
        ci_method = "task_cluster_bootstrap"
        pak = (
            sum(pass_at_k(len(v), sum(v), min(max_k, len(v))) for v in by_task.values()) / len(by_task)
            if by_task
            else 0.0
        )

    mean_reward = sum(float(r.get("reward", 0.0)) for r in recs) / n if n else 0.0
    prior_leaks = sum(1 for r in recs if not r.get("passed") and r.get("prior_leakage"))
    prior_slips = sum(
        1 for r in recs if not r.get("passed") and r.get("prior_slip_pair") and not r.get("prior_leakage")
    )
    n_fail = n - passed
    tok_leaks = sum(1 for r in recs if not r.get("passed") and r.get("failure_code") == "canonical-token-leak")
    trunc_think = sum(1 for r in recs if not r.get("passed") and r.get("failure_code") == "truncated-thinking")
    trunc_out = sum(1 for r in recs if not r.get("passed") and r.get("failure_code") == "truncated-output")
    trunc = trunc_think + trunc_out

    prompt_toks = [
        int(r["usage"]["prompt_tokens"])
        for r in recs
        if isinstance(r.get("usage"), dict) and r["usage"].get("prompt_tokens") is not None
    ]
    comp_toks = [
        int(r["usage"]["completion_tokens"])
        for r in recs
        if isinstance(r.get("usage"), dict) and r["usage"].get("completion_tokens") is not None
    ]
    reas_toks = [
        int(r["usage"]["completion_tokens_details"]["reasoning_tokens"])
        for r in recs
        if isinstance(r.get("usage"), dict)
        and isinstance(r["usage"].get("completion_tokens_details"), dict)
        and r["usage"]["completion_tokens_details"].get("reasoning_tokens") is not None
    ]
    lats = [float(r["latency_s"]) for r in recs if r.get("latency_s") is not None]

    out: dict[str, Any] = {
        "n": n,
        "n_tasks": len(by_task),
        "samples_per_task": max_k,
        "passed": passed,
        "pass_rate": round(rate, 6),
        "ci_method": ci_method,
        "ci95_lo": round(lo, 6),
        "ci95_hi": round(hi, 6),
        "mean_reward": round(mean_reward, 6),
        "prior_leakage_count": prior_leaks,
        "prior_leakage_rate": round(prior_leaks / n, 6) if n else 0.0,
        "prior_leakage_among_failures": round(prior_leaks / n_fail, 6) if n_fail else 0.0,
        "prior_slip_count": prior_slips,
        "prior_slip_rate": round(prior_slips / n, 6) if n else 0.0,
        "canonical_token_leaks": tok_leaks,
        "truncated_count": trunc,
        "truncated_thinking_count": trunc_think,
        "truncated_output_count": trunc_out,
        "min_prompt_tokens": min(prompt_toks) if prompt_toks else None,
        "mean_prompt_tokens": round(sum(prompt_toks) / len(prompt_toks), 1) if prompt_toks else None,
        "max_prompt_tokens": max(prompt_toks) if prompt_toks else None,
        "mean_completion_tokens": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else None,
        "mean_reasoning_tokens": round(sum(reas_toks) / len(reas_toks), 1) if reas_toks else None,
        "mean_latency_s": round(sum(lats) / len(lats), 3) if lats else None,
    }
    if max_k > 1:
        out["pass_at_k"] = round(pak, 6)
    return out


def summarize_records(
    records: Iterable[dict[str, Any]],
    *,
    model_name: str = "unknown",
    run_meta: dict[str, Any] | None = None,
    auth: Authority | None = None,
    reasoning_format: Any = "auto",
) -> dict[str, Any]:
    """Compute complete tier, difficulty, family, failure, and paired McNemar stats."""
    recs = list(records)
    seen_keys: set[tuple[str, str, int]] = set()
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        tier = str(r["tier"])
        key = (tier, str(r["task_id"]), int(r.get("sample_idx", 0)))
        if key in seen_keys:
            raise ValueError(f"duplicate evaluation record key: {key}")
        seen_keys.add(key)
        by_tier[tier].append(r)

    tier_summary: dict[str, Any] = {}
    for tier in ALL_TIER_IDS:
        trecs = by_tier.get(tier, [])
        if not trecs:
            continue
        by_lang = {
            lang: _group_stats([r for r in trecs if r.get("language") == lang])
            for lang in LANGUAGES
            if any(r.get("language") == lang for r in trecs)
        }
        by_diff = {
            d: _group_stats([r for r in trecs if r.get("difficulty") == d])
            for d in DIFFICULTIES
            if any(r.get("difficulty") == d for r in trecs)
        }
        families = sorted({str(r.get("family", "")) for r in trecs if r.get("family")})
        by_fam = {
            fam: _group_stats([r for r in trecs if r.get("family") == fam])
            for fam in families
        }
        fail_counts = Counter(
            str(r.get("failure_code"))
            for r in trecs
            if not r.get("passed") and r.get("failure_code")
        )
        bucket_counts = Counter(
            classify_row_bucket(r, auth=auth, reasoning_format=reasoning_format) for r in trecs
        )
        slip_pairs = Counter(
            str(r["prior_slip_pair"])
            for r in trecs
            if not r.get("passed") and r.get("prior_slip_pair") and not r.get("prior_leakage")
        )
        fmt_counts = Counter(str(r.get("detected_format") or "none") for r in trecs)
        tier_summary[tier] = {
            "tier_name": ALL_TIER_NAMES[tier],
            "overall": _group_stats(trecs),
            "by_language": by_lang,
            "by_difficulty": by_diff,
            "by_family": by_fam,
            "failure_codes": dict(fail_counts.most_common()),
            "failure_buckets": {b: bucket_counts.get(b, 0) for b in FAILURE_BUCKETS if bucket_counts.get(b, 0) > 0},
            "prior_slip_by_pair": dict(slip_pairs.most_common()),
            "detected_formats": dict(fmt_counts.most_common()),
        }

    # Exact paired tests across every pair of evaluated tiers.
    # For k == 1: exact two-sided McNemar on shared tasks.
    # For k > 1: sample-order-invariant paired task-level sign-flip permutation test.
    paired: dict[str, Any] = {}
    present_tiers = [t for t in ALL_TIER_IDS if t in by_tier]
    task_samples: dict[str, dict[str, list[bool]]] = {}
    for t in present_tiers:
        m_t: dict[str, list[bool]] = defaultdict(list)
        for r in by_tier[t]:
            m_t[str(r["task_id"])].append(bool(r.get("passed")))
        task_samples[t] = m_t

    for i, t1 in enumerate(present_tiers):
        for t2 in present_tiers[i + 1 :]:
            shared_tasks = sorted(set(task_samples[t1]) & set(task_samples[t2]))
            if not shared_tasks:
                continue
            max_k = max(
                max(len(task_samples[t1][tid]), len(task_samples[t2][tid]))
                for tid in shared_tasks
            )
            if max_k == 1:
                n11 = sum(1 for tid in shared_tasks if task_samples[t1][tid][0] and task_samples[t2][tid][0])
                n10 = sum(1 for tid in shared_tasks if task_samples[t1][tid][0] and not task_samples[t2][tid][0])
                n01 = sum(1 for tid in shared_tasks if not task_samples[t1][tid][0] and task_samples[t2][tid][0])
                n00 = sum(1 for tid in shared_tasks if not task_samples[t1][tid][0] and not task_samples[t2][tid][0])
                n_sh = len(shared_tasks)
                delta_pp = 100.0 * ((n01 - n10) / n_sh)
                paired[f"{t1}_vs_{t2}"] = {
                    "n_paired": n_sh,
                    "test_method": "exact_mcnemar",
                    "both_pass": n11,
                    "only_first_pass": n10,
                    "only_second_pass": n01,
                    "both_fail": n00,
                    "delta_pp_second_minus_first": round(delta_pp, 3),
                    "mcnemar_exact_p": exact_mcnemar_p(n10, n01),
                    "mcnemar_log10_p": round(exact_mcnemar_log10_p(n10, n01), 4),
                }
            else:
                rates1 = [sum(task_samples[t1][tid]) / len(task_samples[t1][tid]) for tid in shared_tasks]
                rates2 = [sum(task_samples[t2][tid]) / len(task_samples[t2][tid]) for tid in shared_tasks]
                diffs = [r2 - r1 for r1, r2 in zip(rates1, rates2)]
                delta_pp = 100.0 * (sum(diffs) / len(diffs))
                n_first_better = sum(1 for d in diffs if d < 0)
                n_second_better = sum(1 for d in diffs if d > 0)
                n_tied = len(diffs) - n_first_better - n_second_better
                perm_p = _paired_task_permutation_p(diffs)
                paired[f"{t1}_vs_{t2}"] = {
                    "n_paired": len(shared_tasks),
                    "samples_per_task": max_k,
                    "test_method": "paired_task_permutation",
                    "both_pass": n_tied,
                    "only_first_pass": n_first_better,
                    "only_second_pass": n_second_better,
                    "both_fail": 0,
                    "delta_pp_second_minus_first": round(delta_pp, 3),
                    "mcnemar_exact_p": perm_p,
                }

    holm_adj = holm_bonferroni({k: float(v["mcnemar_exact_p"]) for k, v in paired.items()})
    for k, adj_p in holm_adj.items():
        paired[k]["mcnemar_holm_p"] = adj_p

    return {
        "model": model_name,
        "total_records": len(recs),
        "meta": run_meta or {},
        "tiers": tier_summary,
        "paired_mcnemar": paired,
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise publication-grade Markdown table from `summarize_records()`."""
    max_k = max(
        (int(info.get("overall", {}).get("samples_per_task", 1) or 1) for info in summary.get("tiers", {}).values()),
        default=1,
    )
    pass_hdr = "Pass@1" if max_k <= 1 else f"Mean Pass (Pass@{max_k})"
    ci_hdr = "95% Wilson CI" if max_k <= 1 else "95% Task-Cluster CI"
    lines = [
        f"# cft-lmbench Evaluation Report — `{summary['model']}`",
        "",
        f"Total scored instances: **{summary['total_records']}**",
        "",
        "## Per-Tier Summary",
        "",
        f"| Tier | Regime | N | {pass_hdr} | {ci_hdr} | Reward | `.cftl` | `.cfta` | Canon-Leak | Tier-D Prior-Leak | Mean Toks (Reas) |",
        "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tier, info in summary.get("tiers", {}).items():
        ov = info["overall"]
        cftl_p = info["by_language"].get("cftl", {}).get("pass_rate")
        cfta_p = info["by_language"].get("cfta", {}).get("pass_rate")
        cftl_s = f"{100*cftl_p:.1f}%" if cftl_p is not None else "-"
        cfta_s = f"{100*cfta_p:.1f}%" if cfta_p is not None else "-"
        pl_s = (
            f"{ov['prior_leakage_count']}/{ov['n']} ({100*ov['prior_leakage_rate']:.1f}%)"
            if tier == "D"
            else "-"
        )
        ct = ov.get("mean_completion_tokens")
        rt = ov.get("mean_reasoning_tokens")
        tok_s = f"{ct:.0f} ({rt:.0f})" if (ct is not None and rt is not None) else (f"{ct:.0f}" if ct is not None else "-")
        if max_k <= 1:
            pass_cell = f"**{100*ov['pass_rate']:.1f}%** ({ov['passed']}/{ov['n']})"
        else:
            pak = ov.get("pass_at_k", ov["pass_rate"])
            pass_cell = f"**{100*ov['pass_rate']:.1f}%** (pass@{max_k}: {100*pak:.1f}%)"
        lines.append(
            f"| **Tier {tier}** | `{info['tier_name']}` | {ov['n']} | "
            f"{pass_cell} | "
            f"[{100*ov['ci95_lo']:.1f}%, {100*ov['ci95_hi']:.1f}%] | "
            f"{ov['mean_reward']:.3f} | {cftl_s} | {cfta_s} | "
            f"{ov['canonical_token_leaks']} | {pl_s} | {tok_s} |"
        )

    # Difficulty × Tier matrix
    lines += [
        "",
        "## Difficulty × Tier Pass Rate",
        "",
        "| Difficulty | " + " | ".join(f"Tier {t}" for t in summary.get("tiers", {})) + " |",
        "| :--- | " + " | ".join("---:" for _ in summary.get("tiers", {})) + " |",
    ]
    for diff in DIFFICULTIES:
        cells = []
        has_any = False
        for tier, info in summary.get("tiers", {}).items():
            dinfo = info["by_difficulty"].get(diff)
            if dinfo and dinfo["n"] > 0:
                has_any = True
                cells.append(f"{100*dinfo['pass_rate']:.1f}% ({dinfo['passed']}/{dinfo['n']})")
            else:
                cells.append("-")
        if has_any:
            lines.append(f"| **{diff}** | " + " | ".join(cells) + " |")

    # Paired McNemar / Permutation table with Holm-Bonferroni adjustment
    if summary.get("paired_mcnemar"):
        lines += [
            "",
            "## Exact Paired Hypothesis Tests (Holm-Bonferroni Adjusted)",
            "",
            "| Comparison | Paired N | Delta (2nd - 1st) | Only 1st | Only 2nd | Exact p-value | Holm p-value |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        def _fmt_p(p: float) -> str:
            return f"{p:.2e}" if (0.0 < p < 1e-4) else f"{p:.4g}"
        for pair, pinfo in summary["paired_mcnemar"].items():
            pval = float(pinfo["mcnemar_exact_p"])
            hpval = float(pinfo.get("mcnemar_holm_p", pval))
            lines.append(
                f"| `{pair}` | {pinfo['n_paired']} | {pinfo['delta_pp_second_minus_first']:+.1f} pp | "
                f"{pinfo['only_first_pass']} | {pinfo['only_second_pass']} | {_fmt_p(pval)} | {_fmt_p(hpval)} |"
            )

    return "\n".join(lines) + "\n"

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


def classify_row_bucket(
    row: dict[str, Any],
    *,
    auth: Authority | None = None,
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
    if code.startswith("requirement-"):
        return "requirement_violation"

    if auth is not None and row.get("content") is not None:
        lang = str(row.get("language") or "")
        tier = str(row.get("tier") or "A")
        ext = extract_program(
            str(row.get("content", "")),
            expected_lang=lang,
            reasoning_text=row.get("reasoning_content"),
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

    if code.startswith(("cftl-parse:", "cftl-compile:", "cfta-asm:")):
        return "frontend_compile_or_asm_refusal"
    return "runtime_or_semantic_error"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (rate, lo, hi) in [0, 1] using the Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided paired McNemar p-value via symmetric Binomial(n10+n01, 0.5).

    Uses log-space summation so large paired counts (n > 1074, e.g. pass@5 sweeps)
    neither overflow float conversion nor underflow `0.5 ** n` to a false 0.0.
    """
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1))
        return float(min(1.0, math.ldexp(tail, 1 - n)))
    # Log-sum-exp for arbitrarily large n (zero overflow/underflow)
    log2 = math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - (n - 1) * log2
        for i in range(k + 1)
    ]
    m = max(log_terms)
    total = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return float(min(1.0, total))


def _group_stats(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    passed = sum(1 for r in recs if r.get("passed"))
    rate, lo, hi = wilson_ci(passed, n)
    mean_reward = sum(float(r.get("reward", 0.0)) for r in recs) / n if n else 0.0
    prior_leaks = sum(1 for r in recs if r.get("prior_leakage"))
    prior_slips = sum(1 for r in recs if r.get("prior_slip_pair") and not r.get("prior_leakage"))
    n_fail = n - passed
    tok_leaks = sum(1 for r in recs if r.get("failure_code") == "canonical-token-leak")
    trunc = sum(1 for r in recs if r.get("failure_code") in ("truncated-thinking", "truncated-output"))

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

    return {
        "n": n,
        "passed": passed,
        "pass_rate": round(rate, 6),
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
        "mean_completion_tokens": round(sum(comp_toks) / len(comp_toks), 1) if comp_toks else None,
        "mean_reasoning_tokens": round(sum(reas_toks) / len(reas_toks), 1) if reas_toks else None,
        "mean_latency_s": round(sum(lats) / len(lats), 3) if lats else None,
    }


def summarize_records(
    records: Iterable[dict[str, Any]],
    *,
    model_name: str = "unknown",
    run_meta: dict[str, Any] | None = None,
    auth: Authority | None = None,
) -> dict[str, Any]:
    """Compute complete tier, difficulty, family, failure, and paired McNemar stats."""
    recs = list(records)
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_tier[str(r["tier"])].append(r)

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
        bucket_counts = Counter(classify_row_bucket(r, auth=auth) for r in trecs)
        slip_pairs = Counter(
            str(r["prior_slip_pair"])
            for r in trecs
            if r.get("prior_slip_pair") and not r.get("prior_leakage")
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

    # Exact paired McNemar tests across every pair of evaluated tiers on shared (task_id, sample_idx).
    paired: dict[str, Any] = {}
    present_tiers = [t for t in ALL_TIER_IDS if t in by_tier]
    lookup = {
        t: {(str(r["task_id"]), int(r.get("sample_idx", 0))): bool(r.get("passed")) for r in by_tier[t]}
        for t in present_tiers
    }
    for i, t1 in enumerate(present_tiers):
        for t2 in present_tiers[i + 1 :]:
            shared_keys = sorted(set(lookup[t1]) & set(lookup[t2]))
            if not shared_keys:
                continue
            n11 = sum(1 for k in shared_keys if lookup[t1][k] and lookup[t2][k])
            n10 = sum(1 for k in shared_keys if lookup[t1][k] and not lookup[t2][k])
            n01 = sum(1 for k in shared_keys if not lookup[t1][k] and lookup[t2][k])
            n00 = sum(1 for k in shared_keys if not lookup[t1][k] and not lookup[t2][k])
            n_sh = len(shared_keys)
            delta_pp = 100.0 * ((n01 - n10) / n_sh)
            paired[f"{t1}_vs_{t2}"] = {
                "n_paired": n_sh,
                "both_pass": n11,
                "only_first_pass": n10,
                "only_second_pass": n01,
                "both_fail": n00,
                "delta_pp_second_minus_first": round(delta_pp, 3),
                "mcnemar_exact_p": exact_mcnemar_p(n10, n01),
            }

    return {
        "model": model_name,
        "total_records": len(recs),
        "meta": run_meta or {},
        "tiers": tier_summary,
        "paired_mcnemar": paired,
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise publication-grade Markdown table from `summarize_records()`."""
    lines = [
        f"# cft-lmbench Evaluation Report — `{summary['model']}`",
        "",
        f"Total scored instances: **{summary['total_records']}**",
        "",
        "## Per-Tier Summary",
        "",
        "| Tier | Regime | N | Pass@1 | 95% Wilson CI | Reward | `.cftl` | `.cfta` | Canon-Leak | Tier-D Prior-Leak | Mean Toks (Reas) |",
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
        lines.append(
            f"| **Tier {tier}** | `{info['tier_name']}` | {ov['n']} | "
            f"**{100*ov['pass_rate']:.1f}%** ({ov['passed']}/{ov['n']}) | "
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

    # Paired McNemar table
    if summary.get("paired_mcnemar"):
        lines += [
            "",
            "## Exact Paired McNemar Tests",
            "",
            "| Comparison | Paired N | Delta (2nd - 1st) | Only 1st | Only 2nd | Exact p-value |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for pair, pinfo in summary["paired_mcnemar"].items():
            pval = float(pinfo["mcnemar_exact_p"])
            p_str = f"{pval:.2e}" if (0.0 < pval < 1e-4) else f"{pval:.4g}"
            lines.append(
                f"| `{pair}` | {pinfo['n_paired']} | {pinfo['delta_pp_second_minus_first']:+.1f} pp | "
                f"{pinfo['only_first_pass']} | {pinfo['only_second_pass']} | {p_str} |"
            )

    return "\n".join(lines) + "\n"

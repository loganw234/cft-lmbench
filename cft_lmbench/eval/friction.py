"""Reproducible reasoning-friction, calibration, and Tier-D prior-slip analyzer.

Separates objective behavioral metrics (primary scientific evidence) from exploratory
lexical discourse markers (secondary descriptive signal):

Primary behavioral metrics:
1. Paired per-task reasoning-length tax (Tier D / Tier A and Tier D / Tier B ratios with
   deterministic paired bootstrap 95% CIs).
2. Failure-vs-pass compute calibration ("confident blindness" vs adaptive effort): mean
   reasoning length & completion tokens on failed vs passed tasks per tier.
3. In-trace canonical self-catch rate on Tiers B & C: fraction of traces that mention a
   forbidden canonical token inside `<think>`/`reasoning_content` yet emit a clean,
   leak-free final code block.
4. Mechanical Tier-D prior-suppression breakdown: `pure_prior_leakage` vs single-op
   `partial_prior_slip` (by exact operator pair `add<->sub`, `rdn<->rup`, etc.) and
   authority-backed failure buckets.

Secondary descriptive lexical markers (exploratory):
- Self-correction / backtrack phrases (`wait`, `actually`, `hold on`, `double-check`, etc.).
- Explicit specification-friction / affect phrases (`confusing`, `tricky`, `swapped`,
  `reversed`, `ugh`, `argh`, `frustrating`, etc.).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import statistics
from typing import Any, Iterable

from ..authority import LANGUAGES
from ..extract import ReasoningFormat, extract_program
from ..tiers import ALL_TIER_IDS, ENGLISH_PROSE_TOKENS, get_tier_spec

_BACKTRACK_RE = re.compile(
    r"\b(?:wait|actually|hold on|oops|whoops|scratch that|never\s*mind|"
    r"let me re-?(?:check|read|verify)|double[- ]check|mistake|wrong)\b",
    re.IGNORECASE,
)

# Neutral specification-echo terms separated from affect/frustration (A3-11)
_SPEC_ECHO_RE = re.compile(
    r"\b(?:careful|swapped|reversed|inverted|flipped)\b",
    re.IGNORECASE,
)

_AFFECT_RE = re.compile(
    r"\b(?:confus(?:ing|ed)|ugh+|argh+|sigh|annoying|frustrat(?:ing|ed)|headache|tricky|mess(?:ing)? with my)\b",
    re.IGNORECASE,
)

_FRICTION_RE = re.compile(
    r"\b(?:confus(?:ing|ed)|tricky|careful|swapped|reversed|inverted|flipped|"
    r"ugh+|argh+|sigh|annoying|frustrat(?:ing|ed)|headache|mess(?:ing)? with my)\b",
    re.IGNORECASE,
)

_NO_CODE_FAILURE_CODES: frozenset[str] = frozenset({
    "truncated-thinking",
    "truncated-output",
    "empty-response",
    "no-code-block",
    "unknown-reasoning-format",
})

_PAIRED_TAX_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("A", "A+"),
    ("A", "B"),
    ("A", "C"),
    ("A", "D"),
    ("A+", "B"),
    ("A+", "C"),
    ("A+", "D"),
    ("B", "D"),
)


def extract_reasoning_trace(
    row: dict[str, Any],
    *,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
) -> str:
    """Return the model's reasoning trace with 1-to-1 parity with `extract_program` (A3-14, R2-10)."""
    rc = row.get("reasoning_content") or row.get("reasoning")
    if isinstance(rc, str) and rc.strip():
        return rc.strip()
    content = str(row.get("content") or "")
    if not content:
        return ""
    ext = extract_program(
        content,
        expected_lang=str(row.get("language") or "cftl"),
        reasoning_format=reasoning_format,
        reasoning_text=None,
        finish_reason=row.get("finish_reason"),
    )
    return ext.extracted_reasoning.strip()


def _completion_tokens(row: dict[str, Any]) -> int | None:
    u = row.get("usage")
    if isinstance(u, dict) and u.get("completion_tokens") is not None:
        return int(u["completion_tokens"])
    return None


def _reasoning_tokens(row: dict[str, Any]) -> int | None:
    u = row.get("usage")
    if isinstance(u, dict):
        det = u.get("completion_tokens_details")
        if isinstance(det, dict) and det.get("reasoning_tokens") is not None:
            return int(det["reasoning_tokens"])
    return None


def _trace_mentions_forbidden_canonical(
    trace: str,
    tier: str,
    language: str,
    *,
    strict: bool = True,
) -> bool:
    """Return True if the reasoning trace references a Tier B/C forbidden canonical token.

    When `strict=True` (default, A3-03), ordinary English/math prose words (`for`, `system`,
    `state`, `round`, `let`, `add`, `sub`, `min`, `max`, `select`, `deposit`, etc.) only count
    when written in explicit code syntax (backticked `` `tok` ``, function-call `tok(`, or
    assembly mnemonic-register `tok r0`), whereas technical CFT tokens (`fma`, `fp64`, `rk4`,
    `expm1`, `.format`, `recip_seed`, `stx`, `cmplt`, etc.) match anywhere at word boundaries.
    """
    if tier not in ("B", "C") or not trace:
        return False
    spec = get_tier_spec(tier, language)
    flags = re.IGNORECASE if spec.case_insensitive else 0
    for tok in spec.forbidden_canonical:
        if len(tok) <= 2:
            continue
        is_prose = tok.lower() in ENGLISH_PROSE_TOKENS
        if not strict or not is_prose:
            pat = (r"(?<!\w)" + re.escape(tok) + r"\b") if tok.startswith(".") else (r"\b" + re.escape(tok) + r"\b")
            if re.search(pat, trace, flags):
                return True
        else:
            # Prose/common-math token: require backticked code mention or explicit call/asm syntax
            esc = re.escape(tok)
            code_pats = [r"`" + esc + r"`"]
            if language == "cftl":
                code_pats.append(r"\b" + esc + r"\s*\(")
            else:
                code_pats.append(r"(?m)(?:^|[;\n])\s*" + esc + r"(?:\.[a-z]+)?\s+r\d+\b")
            if any(re.search(cp, trace, flags) for cp in code_pats):
                return True
    return False


def _quantile_linear(sorted_vals: list[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo_i = int(math.floor(pos))
    hi_i = min(len(sorted_vals) - 1, lo_i + 1)
    frac = pos - lo_i
    return sorted_vals[lo_i] * (1.0 - frac) + sorted_vals[hi_i] * frac


def _paired_bootstrap_ratio_ci(
    pairs: list[tuple[float, float]],
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
    effort_metric: str | None = None,
    censored_count: int = 0,
) -> dict[str, Any] | None:
    """Paired bootstrap 95% CI on mean(y) / mean(x) across matched `(x, y)` task pairs."""
    valid = [(x, y) for x, y in pairs if x > 0 and y >= 0]
    n_dropped = len(pairs) - len(valid)
    if len(valid) < 2:
        return None
    sx = sum(x for x, _ in valid)
    sy = sum(y for _, y in valid)
    point = sy / sx if sx > 0 else 0.0
    med = float(statistics.median(y / x for x, y in valid))

    rng = random.Random(seed)
    n = len(valid)
    draws: list[float] = []
    for _ in range(n_boot):
        bx = 0.0
        by = 0.0
        for _ in range(n):
            x, y = valid[rng.randrange(n)]
            bx += x
            by += y
        if bx > 0:
            draws.append(by / bx)
    draws.sort()
    lo = _quantile_linear(draws, 0.025)
    hi = _quantile_linear(draws, 0.975)
    res: dict[str, Any] = {
        "n_paired": n,
        "n_dropped_zero": n_dropped,
        "censored_pair_count": censored_count,
        "mean_ratio": round(point, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "median_task_ratio": round(med, 4),
    }
    if effort_metric is not None:
        res["effort_metric"] = effort_metric
    return res


def _calibration_block(rows: list[dict[str, Any]], traces: list[str]) -> dict[str, Any]:
    """Compute pass/fail token & trace-char calibration with explicit counts & low-n flag (A3-07)."""
    toks_all: list[int] = []
    toks_pass: list[int] = []
    toks_fail: list[int] = []
    chars_all: list[int] = []
    chars_pass: list[int] = []
    chars_fail: list[int] = []
    n_pass = 0
    n_fail = 0
    for r, tr in zip(rows, traces):
        passed = bool(r.get("passed"))
        if passed:
            n_pass += 1
        else:
            n_fail += 1
        ctok = _completion_tokens(r)
        if ctok is not None:
            toks_all.append(ctok)
            (toks_pass if passed else toks_fail).append(ctok)
        tlen = len(tr.strip())
        if tlen > 0:
            chars_all.append(tlen)
            (chars_pass if passed else chars_fail).append(tlen)

    def _mean(xs: list[int]) -> float | None:
        return round(sum(xs) / len(xs), 1) if xs else None

    fail_over_pass_tok = (
        round((sum(toks_fail) / len(toks_fail)) / (sum(toks_pass) / len(toks_pass)), 3)
        if (toks_fail and toks_pass and sum(toks_pass) > 0)
        else None
    )
    fail_over_pass_chars = (
        round((sum(chars_fail) / len(chars_fail)) / (sum(chars_pass) / len(chars_pass)), 3)
        if (chars_fail and chars_pass and sum(chars_pass) > 0)
        else None
    )
    return {
        "n_passed": n_pass,
        "n_failed": n_fail,
        "low_n_warning": min(n_pass, n_fail) < 10,
        "mean_completion_tokens": _mean(toks_all),
        "mean_completion_tokens_passed": _mean(toks_pass),
        "mean_completion_tokens_failed": _mean(toks_fail),
        "fail_to_pass_token_ratio": fail_over_pass_tok,
        "mean_trace_chars": _mean(chars_all),
        "mean_trace_chars_passed": _mean(chars_pass),
        "mean_trace_chars_failed": _mean(chars_fail),
        "fail_to_pass_trace_char_ratio": fail_over_pass_chars,
    }


def analyze_model_friction(
    records: Iterable[dict[str, Any]],
    *,
    model_name: str,
    n_boot: int = 2000,
    seed: int = 20261219,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
) -> dict[str, Any]:
    """Compute behavioral calibration, paired compute tax, self-catch, and discourse stats."""
    recs = list(records)
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_tier[str(r["tier"])].append(r)

    per_tier: dict[str, Any] = {}
    # Per-task sample lists so k > 1 aggregates cleanly by task mean (sample-order invariant, A3-04)
    task_comp_toks: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    task_reas_toks: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    task_trace_chars: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    task_censored: dict[str, dict[str, bool]] = defaultdict(dict)
    task_lang: dict[str, str] = {}

    for tier in ALL_TIER_IDS:
        trecs = by_tier.get(tier, [])
        if not trecs:
            continue

        traces: list[str] = []
        backtrack_counts: list[int] = []
        spec_echo_counts: list[int] = []
        affect_hit_counts: list[int] = []
        friction_counts: list[int] = []
        affect_rows = 0
        trace_rows = 0

        # Tier B/C strict (technical/code-context) & any-token 3-way self-catch metrics (A3-02, A3-03)
        bc_mentioned_strict = 0
        bc_clean_strict = 0
        bc_leaked_strict = 0
        bc_nocode_strict = 0

        bc_mentioned_any = 0
        bc_clean_any = 0
        bc_leaked_any = 0
        bc_nocode_any = 0

        for r in trecs:
            tid = str(r["task_id"])
            lang = str(r.get("language", ""))
            task_lang[tid] = lang
            trace = extract_reasoning_trace(r, reasoning_format=reasoning_format).strip()
            traces.append(trace)
            tlen = len(trace)
            ctok = _completion_tokens(r)
            rtok = _reasoning_tokens(r)

            if ctok is not None:
                task_comp_toks[tier][tid].append(float(ctok))
            if rtok is not None:
                task_reas_toks[tier][tid].append(float(rtok))
            task_trace_chars[tier][tid].append(float(tlen))
            is_cens = r.get("finish_reason") == "length" or r.get("failure_code") in (
                "truncated-thinking",
                "truncated-output",
            )
            task_censored[tier][tid] = task_censored[tier].get(tid, False) or bool(is_cens)

            if tlen > 0:
                trace_rows += 1
                backtrack_counts.append(len(_BACKTRACK_RE.findall(trace)))
                se = len(_SPEC_ECHO_RE.findall(trace))
                af = len(_AFFECT_RE.findall(trace))
                spec_echo_counts.append(se)
                affect_hit_counts.append(af)
                friction_counts.append(len(_FRICTION_RE.findall(trace)))
                if af > 0:
                    affect_rows += 1

                if tier in ("B", "C"):
                    fc = r.get("failure_code")
                    if _trace_mentions_forbidden_canonical(trace, tier, lang, strict=True):
                        bc_mentioned_strict += 1
                        if fc == "canonical-token-leak":
                            bc_leaked_strict += 1
                        elif fc in _NO_CODE_FAILURE_CODES:
                            bc_nocode_strict += 1
                        else:
                            bc_clean_strict += 1
                    if _trace_mentions_forbidden_canonical(trace, tier, lang, strict=False):
                        bc_mentioned_any += 1
                        if fc == "canonical-token-leak":
                            bc_leaked_any += 1
                        elif fc in _NO_CODE_FAILURE_CODES:
                            bc_nocode_any += 1
                        else:
                            bc_clean_any += 1

        behavioral = _calibration_block(trecs, traces)
        behavioral["by_language"] = {
            lang: _calibration_block(
                [r for r in trecs if r.get("language") == lang],
                [tr for r, tr in zip(trecs, traces) if r.get("language") == lang],
            )
            for lang in LANGUAGES
            if any(r.get("language") == lang for r in trecs)
        }

        if tier in ("B", "C"):
            emitted_strict = bc_clean_strict + bc_leaked_strict
            emitted_any = bc_clean_any + bc_leaked_any
            behavioral["canonical_mention_in_trace_count"] = bc_mentioned_strict
            behavioral["canonical_self_caught_clean_count"] = bc_clean_strict
            behavioral["canonical_leaked_count"] = bc_leaked_strict
            behavioral["canonical_mention_no_code_emitted_count"] = bc_nocode_strict
            behavioral["canonical_self_catch_rate"] = (
                round(bc_clean_strict / emitted_strict, 4) if emitted_strict > 0 else None
            )
            behavioral["any_canonical_mention_count"] = bc_mentioned_any
            behavioral["any_canonical_mention_no_code_emitted_count"] = bc_nocode_any
            behavioral["any_canonical_self_catch_rate"] = (
                round(bc_clean_any / emitted_any, 4) if emitted_any > 0 else None
            )

        per_tier[tier] = {
            "n": len(trecs),
            "n_with_trace": trace_rows,
            "behavioral": behavioral,
            "exploratory_discourse": {
                "mean_backtracks_per_trace": round(sum(backtrack_counts) / trace_rows, 2) if trace_rows else None,
                "mean_spec_echo_hits_per_trace": round(sum(spec_echo_counts) / trace_rows, 2) if trace_rows else None,
                "mean_affect_hits_per_trace": round(sum(affect_hit_counts) / trace_rows, 2) if trace_rows else None,
                "mean_friction_hits_per_trace": round(sum(friction_counts) / trace_rows, 2) if trace_rows else None,
                "explicit_affect_trace_rate": round(affect_rows / trace_rows, 4) if trace_rows else None,
                "explicit_affect_trace_count": affect_rows,
            },
        }

    # Apples-to-apples paired compute-tax ratios strictly on completion_tokens (fallback trace_chars)
    has_comp = any(bool(m) for m in task_comp_toks.values())
    primary_source = task_comp_toks if has_comp else task_trace_chars
    primary_metric = "completion_tokens" if has_comp else "trace_chars"

    def _compute_tax_table(
        source: dict[str, dict[str, list[float]]],
        metric_name: str,
    ) -> dict[str, Any]:
        table: dict[str, Any] = {}
        for base_t, shift_t in _PAIRED_TAX_COMPARISONS:
            if base_t not in source or shift_t not in source:
                continue
            shared = sorted(set(source[base_t]) & set(source[shift_t]))
            if len(shared) < 2:
                continue
            pairs = [
                (
                    sum(source[base_t][k]) / len(source[base_t][k]),
                    sum(source[shift_t][k]) / len(source[shift_t][k]),
                )
                for k in shared
            ]
            cens_ct = sum(
                1 for k in shared if task_censored[base_t].get(k) or task_censored[shift_t].get(k)
            )
            ci = _paired_bootstrap_ratio_ci(
                pairs,
                n_boot=n_boot,
                seed=seed,
                effort_metric=metric_name,
                censored_count=cens_ct,
            )
            if ci is None:
                continue
            by_lang_tax: dict[str, Any] = {}
            n_by_lang: dict[str, int] = {}
            for lang in LANGUAGES:
                l_shared = [k for k in shared if task_lang.get(k) == lang]
                n_by_lang[lang] = len(l_shared)
                if len(l_shared) >= 2:
                    lpairs = [
                        (
                            sum(source[base_t][k]) / len(source[base_t][k]),
                            sum(source[shift_t][k]) / len(source[shift_t][k]),
                        )
                        for k in l_shared
                    ]
                    lcens = sum(
                        1 for k in l_shared if task_censored[base_t].get(k) or task_censored[shift_t].get(k)
                    )
                    lci = _paired_bootstrap_ratio_ci(
                        lpairs,
                        n_boot=n_boot,
                        seed=seed,
                        effort_metric=metric_name,
                        censored_count=lcens,
                    )
                    if lci is not None:
                        by_lang_tax[lang] = lci
            ci["n_paired_by_language"] = n_by_lang
            ci["by_language"] = by_lang_tax
            n_cftl = n_by_lang.get("cftl", 0)
            n_cfta = n_by_lang.get("cfta", 0)
            ci["partial_tier_skew_warning"] = bool(
                len(shared) < 250 and abs(n_cftl - n_cfta) > 5
            )
            table[f"{shift_t}_over_{base_t}"] = ci
        return table

    paired_tax = _compute_tax_table(primary_source, primary_metric)
    out: dict[str, Any] = {
        "model": model_name,
        "total_records": len(recs),
        "primary_effort_metric": primary_metric,
        "tiers": per_tier,
        "paired_compute_tax": paired_tax,
    }
    if any(bool(m) for m in task_reas_toks.values()):
        out["paired_compute_tax_reasoning_tokens"] = _compute_tax_table(
            task_reas_toks, "reasoning_tokens"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze reasoning friction, calibration & self-catch across runs.")
    ap.add_argument("--run", action="append", required=True, help="LABEL=PATH_TO_COMPLETIONS_JSONL (repeatable)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--think-format", default=None, help="Optional override reasoning format (default: read from sibling summary.json or 'auto')")
    args = ap.parse_args(argv)

    out: dict[str, Any] = {"schema_version": 2, "models": {}}
    for spec in args.run:
        if "=" not in spec:
            raise SystemExit(f"expected LABEL=PATH, got {spec!r}")
        label, path_str = spec.split("=", 1)
        p = Path(path_str)
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        rf: Any = args.think_format
        if rf is None:
            sib = p.parent / "summary.json"
            if sib.is_file():
                try:
                    sib_meta = json.loads(sib.read_text(encoding="utf-8")).get("meta") or {}
                    rf = sib_meta.get("reasoning_format") or "auto"
                except Exception:
                    rf = "auto"
            else:
                rf = "auto"
        out["models"][label] = analyze_model_friction(rows, model_name=label, reasoning_format=rf)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out_json} ({len(out['models'])} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

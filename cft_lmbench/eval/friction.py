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
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable

from ..extract import REASONING_FORMATS
from ..tiers import ALL_TIER_IDS, get_tier_spec

_BACKTRACK_RE = re.compile(
    r"\b(?:wait|actually|hold on|oops|whoops|scratch that|never\s*mind|"
    r"let me re-?(?:check|read|verify)|double[- ]check|mistake|wrong)\b",
    re.IGNORECASE,
)

_FRICTION_RE = re.compile(
    r"\b(?:confus(?:ing|ed)|tricky|careful|swapped|reversed|inverted|flipped|"
    r"ugh+|argh+|sigh|annoying|frustrat(?:ing|ed)|headache|mess(?:ing)? with my)\b",
    re.IGNORECASE,
)

_AFFECT_RE = re.compile(
    r"\b(?:confus(?:ing|ed)|ugh+|argh+|sigh|annoying|frustrat(?:ing|ed)|headache|tricky)\b",
    re.IGNORECASE,
)


def extract_reasoning_trace(row: dict[str, Any]) -> str:
    """Return the model's reasoning trace from structured API field or inline tag block."""
    rc = row.get("reasoning_content") or row.get("reasoning")
    if isinstance(rc, str) and rc.strip():
        return rc
    content = str(row.get("content") or "")
    for fmt in REASONING_FORMATS:
        oi = content.find(fmt.open_tag)
        ci = content.find(fmt.close_tag)
        if oi != -1 and ci != -1 and ci > oi:
            return content[oi + len(fmt.open_tag) : ci]
        if oi != -1 and ci == -1:
            return content[oi + len(fmt.open_tag) :]
        if fmt.allow_implicit_open and oi == -1 and ci != -1:
            return content[:ci]
    return ""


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


def _trace_mentions_forbidden_canonical(trace: str, tier: str, language: str) -> bool:
    """Return True if the reasoning trace references any Tier B/C forbidden canonical token."""
    if tier not in ("B", "C") or not trace:
        return False
    spec = get_tier_spec(tier, language)
    # Match technical/non-prose canonical tokens or backticked canonical tokens
    for tok in spec.forbidden_canonical:
        if len(tok) <= 2:
            continue
        pat = (r"(?<!\w)" + re.escape(tok) + r"\b") if tok.startswith(".") else (r"\b" + re.escape(tok) + r"\b")
        if re.search(pat, trace, re.IGNORECASE if spec.case_insensitive else 0):
            return True
    return False


def _paired_bootstrap_ratio_ci(
    pairs: list[tuple[float, float]],
    *,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, float] | None:
    """Paired bootstrap 95% CI on mean(y) / mean(x) across matched `(x, y)` task pairs."""
    valid = [(x, y) for x, y in pairs if x > 0 and y >= 0]
    if len(valid) < 2:
        return None
    sx = sum(x for x, _ in valid)
    sy = sum(y for _, y in valid)
    point = sy / sx if sx > 0 else 0.0
    med_ratios = sorted(y / x for x, y in valid)
    med = med_ratios[len(med_ratios) // 2]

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
    lo = draws[int(0.025 * len(draws))]
    hi = draws[min(len(draws) - 1, int(0.975 * len(draws)))]
    return {
        "n_paired": n,
        "mean_ratio": round(point, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "median_task_ratio": round(med, 4),
    }


def analyze_model_friction(
    records: Iterable[dict[str, Any]],
    *,
    model_name: str,
    n_boot: int = 2000,
    seed: int = 20261219,
) -> dict[str, Any]:
    """Compute behavioral calibration, paired compute tax, self-catch, and discourse stats."""
    recs = list(records)
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_tier[str(r["tier"])].append(r)

    per_tier: dict[str, Any] = {}
    task_effort: dict[str, dict[str, float]] = defaultdict(dict)  # tier -> task_id -> metric

    for tier in ALL_TIER_IDS:
        trecs = by_tier.get(tier, [])
        if not trecs:
            continue

        trace_chars_all: list[int] = []
        trace_chars_pass: list[int] = []
        trace_chars_fail: list[int] = []
        toks_all: list[int] = []
        toks_pass: list[int] = []
        toks_fail: list[int] = []

        backtrack_counts: list[int] = []
        friction_counts: list[int] = []
        affect_rows = 0
        trace_rows = 0

        # Tier B/C self-catch metrics
        bc_mentioned_canonical = 0
        bc_self_caught_clean = 0
        bc_leaked_despite_trace = 0

        for r in trecs:
            tid = str(r["task_id"])
            lang = str(r.get("language", ""))
            passed = bool(r.get("passed"))
            trace = extract_reasoning_trace(r)
            tlen = len(trace)
            ctok = _completion_tokens(r)
            rtok = _reasoning_tokens(r)

            effort = float(rtok if rtok is not None else (ctok if ctok is not None else tlen))
            task_effort[tier][tid] = effort

            if ctok is not None:
                toks_all.append(ctok)
                (toks_pass if passed else toks_fail).append(ctok)

            if tlen > 0:
                trace_rows += 1
                trace_chars_all.append(tlen)
                (trace_chars_pass if passed else trace_chars_fail).append(tlen)
                bt = len(_BACKTRACK_RE.findall(trace))
                fr = len(_FRICTION_RE.findall(trace))
                backtrack_counts.append(bt)
                friction_counts.append(fr)
                if _AFFECT_RE.search(trace):
                    affect_rows += 1

                if tier in ("B", "C") and _trace_mentions_forbidden_canonical(trace, tier, lang):
                    bc_mentioned_canonical += 1
                    if r.get("failure_code") == "canonical-token-leak":
                        bc_leaked_despite_trace += 1
                    else:
                        bc_self_caught_clean += 1

        def _mean(xs: list[int]) -> float | None:
            return round(sum(xs) / len(xs), 1) if xs else None

        fail_over_pass_tok = (
            round((sum(toks_fail) / len(toks_fail)) / (sum(toks_pass) / len(toks_pass)), 3)
            if (toks_fail and toks_pass and sum(toks_pass) > 0)
            else None
        )
        fail_over_pass_chars = (
            round((sum(trace_chars_fail) / len(trace_chars_fail)) / (sum(trace_chars_pass) / len(trace_chars_pass)), 3)
            if (trace_chars_fail and trace_chars_pass and sum(trace_chars_pass) > 0)
            else None
        )

        tier_info: dict[str, Any] = {
            "n": len(trecs),
            "n_with_trace": trace_rows,
            "behavioral": {
                "mean_completion_tokens": _mean(toks_all),
                "mean_completion_tokens_passed": _mean(toks_pass),
                "mean_completion_tokens_failed": _mean(toks_fail),
                "fail_to_pass_token_ratio": fail_over_pass_tok,
                "mean_trace_chars": _mean(trace_chars_all),
                "mean_trace_chars_passed": _mean(trace_chars_pass),
                "mean_trace_chars_failed": _mean(trace_chars_fail),
                "fail_to_pass_trace_char_ratio": fail_over_pass_chars,
            },
            "exploratory_discourse": {
                "mean_backtracks_per_trace": round(sum(backtrack_counts) / trace_rows, 2) if trace_rows else None,
                "mean_friction_hits_per_trace": round(sum(friction_counts) / trace_rows, 2) if trace_rows else None,
                "explicit_affect_trace_rate": round(affect_rows / trace_rows, 4) if trace_rows else None,
                "explicit_affect_trace_count": affect_rows,
            },
        }
        if tier in ("B", "C"):
            tier_info["behavioral"]["canonical_mention_in_trace_count"] = bc_mentioned_canonical
            tier_info["behavioral"]["canonical_self_caught_clean_count"] = bc_self_caught_clean
            tier_info["behavioral"]["canonical_leaked_count"] = bc_leaked_despite_trace
            tier_info["behavioral"]["canonical_self_catch_rate"] = (
                round(bc_self_caught_clean / bc_mentioned_canonical, 4)
                if bc_mentioned_canonical > 0
                else None
            )
        per_tier[tier] = tier_info

    # Paired compute-tax ratios (D/A, D/B, C/A, B/A)
    paired_tax: dict[str, Any] = {}
    for base_t, shift_t in (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D")):
        if base_t in task_effort and shift_t in task_effort:
            shared = sorted(set(task_effort[base_t]) & set(task_effort[shift_t]))
            pairs = [(task_effort[base_t][k], task_effort[shift_t][k]) for k in shared]
            ci = _paired_bootstrap_ratio_ci(pairs, n_boot=n_boot, seed=seed)
            if ci is not None:
                paired_tax[f"{shift_t}_over_{base_t}"] = ci

    return {
        "model": model_name,
        "total_records": len(recs),
        "tiers": per_tier,
        "paired_compute_tax": paired_tax,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze reasoning friction, calibration & self-catch across runs.")
    ap.add_argument("--run", action="append", required=True, help="LABEL=PATH_TO_COMPLETIONS_JSONL (repeatable)")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    out: dict[str, Any] = {"schema_version": 1, "models": {}}
    for spec in args.run:
        if "=" not in spec:
            raise SystemExit(f"expected LABEL=PATH, got {spec!r}")
        label, path_str = spec.split("=", 1)
        p = Path(path_str)
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        out["models"][label] = analyze_model_friction(rows, model_name=label)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out_json} ({len(out['models'])} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

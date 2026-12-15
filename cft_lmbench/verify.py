"""Tier-aware mechanical verifier wrapping the pinned cft-fp256 authority.

HonestFramework §§1, 3, 4:
- Never reimplements parsing, compilation, or simulation.
- Uses exact IEEE 754 bit encoding/decoding via cft_golden (no lossy float64 bridge).
- Every refusal carries an explicit machine-readable `failure_code`.
- On Tiers B and C, forbidden canonical token leakage fails loudly with
  `canonical-token-leak`.
- On Tier D (permuted semantics), any failed candidate is ALSO scored
  untranslated against Tier A to measure `prior_leakage`: direct proof that
  the model ignored the Tier D specification and emitted a pretraining-prior
  solution instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import importlib
import re
from typing import Any, Callable, Sequence

import mpmath

from .authority import Authority
from .tiers import CanonicalTokenLeakError, get_tier_spec, surface_to_canonical


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class ExtractionResult:
    ok: bool
    source: str
    failure_code: str | None = None
    failure_detail: str = ""


@dataclass(frozen=True)
class TierVerdict:
    tier: str
    language: str
    passed: bool
    reward: float
    failure_code: str | None = None
    failure_detail: str = ""
    canonical_source: str | None = None
    canonical_hash: str | None = None
    prior_leakage: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)


def _get_format(auth: Authority, fmt_name: str):
    formats = importlib.import_module("cft_golden.formats").FORMATS
    return formats[fmt_name]


def _get_rounding(auth: Authority, rnd_name: str) -> int:
    by_name = {name: code for code, name in auth.softfloat.RND_NAMES.items()}
    return by_name[rnd_name]


def encode_exact(
    auth: Authority,
    fmt_name: str,
    value: int | Fraction | str,
    rnd_name: str = "rne",
) -> int:
    """Encode an exact int, Fraction, or decimal/hex string via cft_golden."""
    if isinstance(value, (bool, float)):
        raise TypeError(f"encode_exact refuses {type(value).__name__}; pass int, Fraction, or str")
    fmt = _get_format(auth, fmt_name)
    rnd = _get_rounding(auth, rnd_name)
    chars = importlib.import_module("cft_golden.chars")

    if isinstance(value, str):
        text = value.strip()
        if "/" in text and not text.lower().startswith(("0x", "-0x", "+0x")):
            value = Fraction(text)
        elif text.lower().startswith(("0x", "-0x", "+0x")) and "p" in text.lower():
            bits, _ = chars.from_hex(fmt, text, rnd)
            return bits
        else:
            bits, _ = chars.from_decimal(fmt, text, rnd)
            return bits
    if isinstance(value, int):
        bits, _ = chars.from_decimal(fmt, str(value), rnd)
        return bits
    if isinstance(value, Fraction):
        lang_const = importlib.import_module("cft_golden.lang.constants")
        bits, _ = lang_const.round_once(fmt, rnd, value)
        return bits
    raise TypeError(f"unsupported exact value type: {type(value).__name__}")


def decode_to_mpf(auth: Authority, fmt_name: str, bits: int, dps: int = 85) -> mpmath.mpf:
    """Decode a cft-fp256 bit pattern to an mpmath.mpf."""
    fmt = _get_format(auth, fmt_name)
    u = auth.softfloat.unpack(fmt, bits)
    with mpmath.workdps(dps):
        if u.kind == "nan":
            return mpmath.nan
        if u.kind == "inf":
            return -mpmath.inf if u.sign else mpmath.inf
        if u.kind == "zero":
            return mpmath.mpf("-0.0") if u.sign else mpmath.mpf("0.0")
        val = mpmath.ldexp(mpmath.mpf(u.m), u.e)
        return -val if u.sign else val


def extract_program(text: str, *, expected_lang: str) -> ExtractionResult:
    """Extract a fenced code block after stripping completed <think>...</think> blocks.

    Refuses unclosed <think> blocks loudly (`truncated-thinking`) so cap-truncated
    reasoning traces can never masquerade as answers.
    """
    if not text or not text.strip():
        return ExtractionResult(False, "", "empty-response", "model output was empty")

    cleaned = text
    while _THINK_OPEN in cleaned:
        start = cleaned.find(_THINK_OPEN)
        end = cleaned.find(_THINK_CLOSE, start + len(_THINK_OPEN))
        if end < 0:
            return ExtractionResult(
                False,
                "",
                "truncated-thinking",
                "unclosed <think> block (exceeded generation budget before answer)",
            )
        cleaned = cleaned[:start] + cleaned[end + len(_THINK_CLOSE):]

    matches = list(_FENCE_RE.finditer(cleaned))
    if matches:
        chosen = None
        for m in matches:
            tag = m.group(1).strip().lower()
            if tag == expected_lang.lower():
                chosen = m.group(2)
        if chosen is None:
            chosen = matches[-1].group(2)
        src = chosen.strip("\r\n") + "\n"
        return ExtractionResult(True, src)

    stripped = cleaned.strip("\r\n")
    if stripped:
        return ExtractionResult(True, stripped + "\n")
    return ExtractionResult(False, "", "no-code-block", f"no {expected_lang} code found")


def _check_and_run_cftl(
    auth: Authority,
    canonical_src: str,
    *,
    n_steps: int,
    initial_states: Sequence[Sequence[int | Fraction | str]],
    reference_fn: Callable[[Sequence[Fraction], int], Sequence[mpmath.mpf]],
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> tuple[bool, float, str | None, str, str | None, dict[str, Any]]:
    """Compile and numerically verify a canonical .cftl source via cft-fp256."""
    Refusal = auth.lang.Refusal
    try:
        system = auth.lang.compile_text(canonical_src, "<candidate.cftl>")
    except Refusal as exc:
        return False, 0.10, f"cftl-check:{exc.name}", exc.sentence, None, {}
    except Exception as exc:
        return False, 0.10, f"cftl-check:{type(exc).__name__}", str(exc), None, {}

    graph = system.graph
    graph_sha = hashlib.sha256(graph.to_bytes()).hexdigest()

    # Compile to sequencer .cfta image via cftc to verify end-to-end lowering
    try:
        auth.cftc.compile_graph(
            graph,
            steps=1,
            target="sw",
            stem=graph.system,
            source="<candidate.cftl>",
            source_bytes=canonical_src.encode("utf-8"),
        )
    except Refusal as exc:
        return False, 0.25, f"cftl-compile:{exc.name}", exc.sentence, graph_sha, {}
    except Exception as exc:
        return False, 0.25, f"cftl-compile:{type(exc).__name__}", str(exc), graph_sha, {}

    fmt_name = graph.fmt.name
    rnd_name = auth.softfloat.RND_NAMES[graph.rnd]
    states_bits = [
        [encode_exact(auth, fmt_name, v, rnd_name) for v in lane]
        for lane in initial_states
    ]

    try:
        res = auth.lang.run(graph, states_bits, n_steps)
    except Refusal as exc:
        return False, 0.35, f"cftl-run:{exc.name}", exc.sentence, graph_sha, {}
    except Exception as exc:
        return False, 0.35, f"cftl-run:{type(exc).__name__}", str(exc), graph_sha, {}

    max_err = 0.0
    for idx, (init, got_bits) in enumerate(zip(initial_states, res.states)):
        frac_init = [Fraction(v) for v in init]
        expected = reference_fn(frac_init, n_steps)
        if len(got_bits) != len(expected):
            return (
                False,
                0.40,
                "state-dim-mismatch",
                f"expected {len(expected)} state vars, got {len(got_bits)}",
                graph_sha,
                {},
            )
        for g_bits, e_val in zip(got_bits, expected):
            g_mp = decode_to_mpf(auth, fmt_name, g_bits)
            e_mp = mpmath.mpf(e_val)
            if mpmath.isnan(g_mp) or mpmath.isinf(g_mp):
                return (
                    False,
                    0.45,
                    "non-finite-output",
                    f"init[{idx}]: produced non-finite value {g_mp}",
                    graph_sha,
                    {},
                )
            diff = abs(g_mp - e_mp)
            denom = max(abs(e_mp), mpmath.mpf(1))
            err = float(diff / denom)
            if diff > mpmath.mpf(abs_tol) and err > rel_tol:
                return (
                    False,
                    0.50,
                    "oracle-mismatch",
                    f"init[{idx}]: got={g_mp}, expected={e_mp}, rel_err={err:.3e} > {rel_tol:.1e}",
                    graph_sha,
                    {"max_rel_err": err},
                )
            max_err = max(max_err, err)

    return True, 1.0, None, "", graph_sha, {"max_rel_err": max_err}


def _check_and_run_cfta(
    auth: Authority,
    canonical_src: str,
    *,
    test_lanes: Sequence[tuple[int | Fraction | str, int | Fraction | str, int | Fraction | str]],
    reference_fn: Callable[[Fraction, Fraction, Fraction], Sequence[mpmath.mpf | Fraction | int | str]],
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-12,
    expected_format: str | None = None,
    insn_budget: int = 200_000,
) -> tuple[bool, float, str | None, str, str | None, dict[str, Any]]:
    """Assemble and execute a canonical .cfta program on cft-fp256 seq simulator."""
    AsmError = auth.asm.AsmError
    ProgramError = auth.seq.ProgramError

    try:
        img = auth.asm.assemble_image(canonical_src, "<candidate.cfta>")
        img_bytes = img.to_bytes()
        prog = auth.seq.Program.from_bytes(img_bytes, scratch_depth=img.scratch_depth)
    except (AsmError, ProgramError) as exc:
        return False, 0.10, f"cfta-asm:{type(exc).__name__}", str(exc), None, {}
    except Exception as exc:
        return False, 0.10, f"cfta-asm:{type(exc).__name__}", str(exc), None, {}

    canon_hash = hashlib.sha256(img_bytes).hexdigest()
    fmt_name = prog.fmt.name
    if expected_format and fmt_name != expected_format:
        return (
            False,
            0.25,
            "format-mismatch",
            f"expected {expected_format}, got {fmt_name}",
            canon_hash,
            {},
        )

    a_bits = [encode_exact(auth, fmt_name, lane[0], "rne") for lane in test_lanes]
    b_bits = [encode_exact(auth, fmt_name, lane[1], "rne") for lane in test_lanes]
    c_bits = [encode_exact(auth, fmt_name, lane[2], "rne") for lane in test_lanes]

    try:
        res = auth.seq.run(
            prog,
            a_bits,
            b_bits,
            c=c_bits,
            scratch_depth=img.scratch_depth,
            insn_budget=insn_budget,
        )
    except Exception as exc:
        return False, 0.30, f"cfta-run:{type(exc).__name__}", str(exc), canon_hash, {}

    max_d = prog.max_deposits
    max_err = 0.0
    for idx, lane_in in enumerate(test_lanes):
        lane_out = res.deposits[idx * max_d : idx * max_d + res.counts[idx]]
        f_in = (Fraction(lane_in[0]), Fraction(lane_in[1]), Fraction(lane_in[2]))
        expected = reference_fn(*f_in)
        if len(lane_out) != len(expected):
            return (
                False,
                0.45,
                "deposit-count-mismatch",
                f"lane[{idx}]: expected {len(expected)} deposits, got {len(lane_out)}",
                canon_hash,
                {},
            )
        for g_bits, e_val in zip(lane_out, expected):
            g_mp = decode_to_mpf(auth, fmt_name, g_bits)
            e_mp = mpmath.mpf(str(e_val)) if not isinstance(e_val, mpmath.mpf) else e_val
            if mpmath.isnan(g_mp) or mpmath.isinf(g_mp):
                return (
                    False,
                    0.45,
                    "non-finite-output",
                    f"lane[{idx}]: produced non-finite value {g_mp}",
                    canon_hash,
                    {},
                )
            diff = abs(g_mp - e_mp)
            denom = max(abs(e_mp), mpmath.mpf(1))
            err = float(diff / denom)
            if diff > mpmath.mpf(abs_tol) and err > rel_tol:
                return (
                    False,
                    0.50,
                    "oracle-mismatch",
                    f"lane[{idx}]: got={g_mp}, expected={e_mp}, rel_err={err:.3e}",
                    canon_hash,
                    {"max_rel_err": err},
                )
            max_err = max(max_err, err)

    return True, 1.0, None, "", canon_hash, {"max_rel_err": max_err}


def verify_cftl_tier(
    auth: Authority,
    raw_output: str,
    *,
    tier: str,
    n_steps: int,
    initial_states: Sequence[Sequence[int | Fraction | str]],
    reference_fn: Callable[[Sequence[Fraction], int], Sequence[mpmath.mpf]],
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> TierVerdict:
    """Score a model's Tier-k .cftl output against the pinned cft-fp256 oracle."""
    spec = get_tier_spec(tier, "cftl")
    ext = extract_program(raw_output, expected_lang="cftl")
    if not ext.ok:
        return TierVerdict(spec.tier, "cftl", False, 0.0, ext.failure_code, ext.failure_detail)

    try:
        canonical_src = surface_to_canonical(ext.source, spec.tier, "cftl")
    except CanonicalTokenLeakError as exc:
        return TierVerdict(
            spec.tier,
            "cftl",
            False,
            0.0,
            exc.code,
            str(exc),
            metrics={"leaked_tokens": list(exc.leaked)},
        )

    passed, reward, fcode, fdetail, chash, metrics = _check_and_run_cftl(
        auth,
        canonical_src,
        n_steps=n_steps,
        initial_states=initial_states,
        reference_fn=reference_fn,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )

    prior_leak = False
    if spec.tier == "D" and not passed:
        a_passed, _, _, _, _, _ = _check_and_run_cftl(
            auth,
            ext.source,
            n_steps=n_steps,
            initial_states=initial_states,
            reference_fn=reference_fn,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        prior_leak = a_passed

    return TierVerdict(
        tier=spec.tier,
        language="cftl",
        passed=passed,
        reward=reward,
        failure_code=fcode,
        failure_detail=fdetail,
        canonical_source=canonical_src,
        canonical_hash=chash,
        prior_leakage=prior_leak,
        metrics=metrics,
    )


def verify_cfta_tier(
    auth: Authority,
    raw_output: str,
    *,
    tier: str,
    test_lanes: Sequence[tuple[int | Fraction | str, int | Fraction | str, int | Fraction | str]],
    reference_fn: Callable[[Fraction, Fraction, Fraction], Sequence[mpmath.mpf | Fraction | int | str]],
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-12,
    expected_format: str | None = None,
) -> TierVerdict:
    """Score a model's Tier-k .cfta output against the pinned cft-fp256 oracle."""
    spec = get_tier_spec(tier, "cfta")
    ext = extract_program(raw_output, expected_lang="cfta")
    if not ext.ok:
        return TierVerdict(spec.tier, "cfta", False, 0.0, ext.failure_code, ext.failure_detail)

    try:
        canonical_src = surface_to_canonical(ext.source, spec.tier, "cfta")
    except CanonicalTokenLeakError as exc:
        return TierVerdict(
            spec.tier,
            "cfta",
            False,
            0.0,
            exc.code,
            str(exc),
            metrics={"leaked_tokens": list(exc.leaked)},
        )

    passed, reward, fcode, fdetail, chash, metrics = _check_and_run_cfta(
        auth,
        canonical_src,
        test_lanes=test_lanes,
        reference_fn=reference_fn,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        expected_format=expected_format,
    )

    prior_leak = False
    if spec.tier == "D" and not passed:
        a_passed, _, _, _, _, _ = _check_and_run_cfta(
            auth,
            ext.source,
            test_lanes=test_lanes,
            reference_fn=reference_fn,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            expected_format=expected_format,
        )
        prior_leak = a_passed

    return TierVerdict(
        tier=spec.tier,
        language="cfta",
        passed=passed,
        reward=reward,
        failure_code=fcode,
        failure_detail=fdetail,
        canonical_source=canonical_src,
        canonical_hash=chash,
        prior_leakage=prior_leak,
        metrics=metrics,
    )

"""Tier-aware mechanical verifier wrapping the pinned cft-fp256 authority.

HonestFramework §§1, 3, 4 (hardened per cft-llm RO-Crate audit Rounds 1–8):
- Never reimplements parsing, compilation, or simulation.
- Uses exact IEEE 754 bit encoding/decoding via cft_golden (no lossy float64 bridge).
- Enforces `res.status == 0` on every .cfta sequencer run (defeats ERR_DEPOSIT_OVERFLOW).
- Enforces exact `.cftl` format, rounding mode, and integrator metadata alongside oracle outputs.
- Supports bit-exact IEEE 754 deposit verification for directed-rounding and EFT tasks.
- Supports authority-backed live-opcode slicing + fail-closed dynamic opcode ablation.
- Every refusal carries an explicit machine-readable `failure_code`.
- On Tiers B and C, forbidden canonical token leakage fails loudly with `canonical-token-leak`.
- On Tier D (permuted semantics), any failed candidate is ALSO scored untranslated against
  Tier A (under identical hardened checks) to measure `prior_leakage`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import importlib
from typing import Any, Callable, Sequence

import mpmath

from .authority import Authority
from .extract import ExtractionResult, ReasoningFormat, extract_program
from .requirements import CftaRequirements, check_cfta_requirements
from .tiers import (
    CanonicalTokenLeakError,
    TierSpec,
    apply_single_pair_swap,
    present_tier_d_pairs,
    resolve_tier_spec,
    surface_to_canonical,
)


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
    prior_slip_pair: str | None = None
    prior_slip_pairs: tuple[str, ...] = ()
    detected_format: str | None = None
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


def compute_cfta_reference_bits(
    auth: Authority,
    reference_canonical: str,
    test_lanes: Sequence[tuple[int | Fraction | str, int | Fraction | str, int | Fraction | str]],
    *,
    insn_budget: int = 200_000,
) -> tuple[tuple[int, ...], ...]:
    """Execute a canonical reference .cfta program on pinned cft-fp256 and return exact deposit bits."""
    img = auth.asm.assemble_image(reference_canonical, "<reference.cfta>")
    prog = auth.seq.Program.from_bytes(img.to_bytes(), scratch_depth=img.scratch_depth)
    fmt_name = prog.fmt.name
    a_bits = [encode_exact(auth, fmt_name, lane[0], "rne") for lane in test_lanes]
    b_bits = [encode_exact(auth, fmt_name, lane[1], "rne") for lane in test_lanes]
    c_bits = [encode_exact(auth, fmt_name, lane[2], "rne") for lane in test_lanes]
    res = auth.seq.run(
        prog,
        a_bits,
        b_bits,
        c=c_bits,
        scratch_depth=img.scratch_depth,
        insn_budget=insn_budget,
    )
    if res.status != 0:
        raise RuntimeError(f"reference .cfta exited with nonzero status {res.status}")
    max_d = prog.max_deposits
    return tuple(
        tuple(res.deposits[idx * max_d : idx * max_d + res.counts[idx]])
        for idx in range(len(test_lanes))
    )


def _check_and_run_cftl(
    auth: Authority,
    canonical_src: str,
    *,
    n_steps: int,
    initial_states: Sequence[Sequence[int | Fraction | str]],
    reference_fn: Callable[[Sequence[Fraction], int], Sequence[mpmath.mpf]],
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
    expected_format: str | None = None,
    expected_round: str | None = None,
    expected_integrator: str | None = None,
    required_ops: Sequence[str] = (),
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

    fmt_name = graph.fmt.name
    rnd_name = auth.softfloat.RND_NAMES[graph.rnd]
    integrator_name = graph.integrator[0] if isinstance(graph.integrator, tuple) else str(graph.integrator)

    if expected_format and fmt_name != expected_format:
        return (
            False,
            0.25,
            "format-mismatch",
            f"expected format {expected_format}, got {fmt_name}",
            graph_sha,
            {},
        )
    if expected_round and rnd_name != expected_round:
        return (
            False,
            0.25,
            "rounding-mismatch",
            f"expected round {expected_round}, got {rnd_name}",
            graph_sha,
            {},
        )
    if expected_integrator and integrator_name != expected_integrator:
        return (
            False,
            0.25,
            "integrator-mismatch",
            f"expected integrator {expected_integrator}, got {integrator_name}",
            graph_sha,
            {},
        )
    if required_ops:
        present_ops = set(graph.op_counts().keys())
        missing_ops = [op for op in required_ops if op not in present_ops]
        if missing_ops:
            return (
                False,
                0.25,
                "cftl-missing-required-op",
                f"prompt requires built-in op(s) {missing_ops}, missing from compiled StepGraph (got {sorted(present_ops)})",
                graph_sha,
                {"missing_required_ops": missing_ops},
            )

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
        with mpmath.workdps(85):
            tol_abs = mpmath.mpf(abs_tol)
            tol_rel = mpmath.mpf(rel_tol)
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
                allowed = tol_abs + tol_rel * abs(e_mp)
                denom = abs(e_mp) if e_mp != 0 else mpmath.mpf(1)
                err = float(diff / denom)
                if diff > allowed:
                    return (
                        False,
                        0.50,
                        "oracle-mismatch",
                        f"init[{idx}]: got={g_mp}, expected={e_mp}, diff={float(diff):.3e} > tol={float(allowed):.3e}",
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
    reference_bits: Sequence[Sequence[int]] | None = None,
    requirements: CftaRequirements | None = None,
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

    # Enforce clean sequencer termination (cft-llm R7 Astra F-01: refuse ERR_DEPOSIT_OVERFLOW etc.).
    if res.status != 0:
        return (
            False,
            0.40,
            f"cfta-run:status-{res.status}",
            f"sequencer exited with nonzero fault status {res.status} (0x{res.status:x})",
            canon_hash,
            {"seq_status": int(res.status)},
        )

    max_d = prog.max_deposits
    max_err = 0.0
    for idx, lane_in in enumerate(test_lanes):
        lane_out = res.deposits[idx * max_d : idx * max_d + res.counts[idx]]
        if reference_bits is not None:
            exp_bits = reference_bits[idx]
            if len(lane_out) != len(exp_bits):
                return (
                    False,
                    0.45,
                    "deposit-count-mismatch",
                    f"lane[{idx}]: expected {len(exp_bits)} deposits, got {len(lane_out)}",
                    canon_hash,
                    {},
                )
            for d_idx, (g_bits, e_bits) in enumerate(zip(lane_out, exp_bits)):
                if g_bits != e_bits:
                    g_mp = decode_to_mpf(auth, fmt_name, g_bits)
                    e_mp = decode_to_mpf(auth, fmt_name, e_bits)
                    return (
                        False,
                        0.50,
                        "oracle-mismatch",
                        f"lane[{idx}] deposit[{d_idx}]: bit-exact mismatch got=0x{g_bits:x} ({g_mp}) != expected=0x{e_bits:x} ({e_mp})",
                        canon_hash,
                        {"bit_mismatch": True},
                    )
            continue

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
        with mpmath.workdps(85):
            tol_abs = mpmath.mpf(abs_tol)
            tol_rel = mpmath.mpf(rel_tol)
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
                allowed = tol_abs + tol_rel * abs(e_mp)
                denom = abs(e_mp) if e_mp != 0 else mpmath.mpf(1)
                err = float(diff / denom)
                if diff > allowed:
                    return (
                        False,
                        0.50,
                        "oracle-mismatch",
                        f"lane[{idx}]: got={g_mp}, expected={e_mp}, diff={float(diff):.3e} > tol={float(allowed):.3e}",
                        canon_hash,
                        {"max_rel_err": err},
                    )
                max_err = max(max_err, err)

    # Enforce explicit structural / live-opcode requirements (static slice + fail-closed dynamic ablation).
    if requirements is not None:
        req_ok, req_code, req_detail = check_cfta_requirements(
            auth,
            img,
            requirements,
            a_bits=a_bits,
            b_bits=b_bits,
            c_bits=c_bits,
            orig_res=res,
            insn_budget=insn_budget,
        )
        if not req_ok:
            return False, 0.50, req_code, req_detail, canon_hash, {"max_rel_err": max_err}

    return True, 1.0, None, "", canon_hash, {"max_rel_err": max_err}


def verify_cftl_tier(
    auth: Authority,
    raw_output: str,
    *,
    tier: str | TierSpec,
    n_steps: int,
    initial_states: Sequence[Sequence[int | Fraction | str]],
    reference_fn: Callable[[Sequence[Fraction], int], Sequence[mpmath.mpf]],
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
    expected_format: str | None = None,
    expected_round: str | None = None,
    expected_integrator: str | None = None,
    required_ops: Sequence[str] = (),
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    reasoning_text: str | None = None,
    finish_reason: str | None = None,
) -> TierVerdict:
    """Score a model's Tier-k .cftl output against the pinned cft-fp256 oracle."""
    spec = resolve_tier_spec(tier, "cftl")
    ext = extract_program(
        raw_output,
        expected_lang="cftl",
        reasoning_format=reasoning_format,
        reasoning_text=reasoning_text,
        finish_reason=finish_reason,
    )
    if not ext.ok:
        return TierVerdict(
            spec.tier,
            "cftl",
            False,
            0.0,
            ext.failure_code,
            ext.failure_detail,
            detected_format=ext.detected_format,
            metrics={"unknown_tags": list(ext.unknown_tags)} if ext.unknown_tags else {},
        )

    try:
        canonical_src = surface_to_canonical(ext.source, spec, "cftl")
    except CanonicalTokenLeakError as exc:
        return TierVerdict(
            spec.tier,
            "cftl",
            False,
            0.0,
            exc.code,
            str(exc),
            detected_format=ext.detected_format,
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
        expected_format=expected_format,
        expected_round=expected_round,
        expected_integrator=expected_integrator,
        required_ops=required_ops,
    )

    prior_leak = False
    prior_slip: str | None = None
    prior_slips: tuple[str, ...] = ()
    if spec.tier == "D" and not passed:
        a_passed, _, _, _, _, _ = _check_and_run_cftl(
            auth,
            ext.source,
            n_steps=n_steps,
            initial_states=initial_states,
            reference_fn=reference_fn,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            expected_format=expected_format,
            expected_round=expected_round,
            expected_integrator=expected_integrator,
            required_ops=required_ops,
        )
        prior_leak = a_passed
        if not prior_leak:
            rescuers: list[str] = []
            for pair in present_tier_d_pairs(canonical_src, "cftl"):
                reverted = apply_single_pair_swap(canonical_src, pair, "cftl")
                s_ok, _, _, _, _, _ = _check_and_run_cftl(
                    auth,
                    reverted,
                    n_steps=n_steps,
                    initial_states=initial_states,
                    reference_fn=reference_fn,
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                    expected_format=expected_format,
                    expected_round=expected_round,
                    expected_integrator=expected_integrator,
                    required_ops=required_ops,
                )
                if s_ok:
                    rescuers.append(f"{pair[0]} <-> {pair[1]}")
            prior_slips = tuple(rescuers)
            if len(rescuers) == 1:
                prior_slip = rescuers[0]
            elif len(rescuers) > 1:
                prior_slip = "ambiguous"
                metrics = dict(metrics)
                metrics["prior_slip_candidates"] = list(rescuers)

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
        prior_slip_pair=prior_slip,
        prior_slip_pairs=prior_slips,
        detected_format=ext.detected_format,
        metrics=metrics,
    )


def verify_cfta_tier(
    auth: Authority,
    raw_output: str,
    *,
    tier: str | TierSpec,
    test_lanes: Sequence[tuple[int | Fraction | str, int | Fraction | str, int | Fraction | str]],
    reference_fn: Callable[[Fraction, Fraction, Fraction], Sequence[mpmath.mpf | Fraction | int | str]],
    rel_tol: float = 1e-12,
    abs_tol: float = 1e-12,
    expected_format: str | None = None,
    reference_bits: Sequence[Sequence[int]] | None = None,
    requirements: CftaRequirements | None = None,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    reasoning_text: str | None = None,
    finish_reason: str | None = None,
) -> TierVerdict:
    """Score a model's Tier-k .cfta output against the pinned cft-fp256 oracle."""
    spec = resolve_tier_spec(tier, "cfta")
    ext = extract_program(
        raw_output,
        expected_lang="cfta",
        reasoning_format=reasoning_format,
        reasoning_text=reasoning_text,
        finish_reason=finish_reason,
    )
    if not ext.ok:
        return TierVerdict(
            spec.tier,
            "cfta",
            False,
            0.0,
            ext.failure_code,
            ext.failure_detail,
            detected_format=ext.detected_format,
            metrics={"unknown_tags": list(ext.unknown_tags)} if ext.unknown_tags else {},
        )

    try:
        canonical_src = surface_to_canonical(ext.source, spec, "cfta")
    except CanonicalTokenLeakError as exc:
        return TierVerdict(
            spec.tier,
            "cfta",
            False,
            0.0,
            exc.code,
            str(exc),
            detected_format=ext.detected_format,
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
        reference_bits=reference_bits,
        requirements=requirements,
    )

    prior_leak = False
    prior_slip: str | None = None
    prior_slips: tuple[str, ...] = ()
    if spec.tier == "D" and not passed:
        a_passed, _, _, _, _, _ = _check_and_run_cfta(
            auth,
            ext.source,
            test_lanes=test_lanes,
            reference_fn=reference_fn,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            expected_format=expected_format,
            reference_bits=reference_bits,
            requirements=requirements,
        )
        prior_leak = a_passed
        if not prior_leak:
            rescuers = []
            for pair in present_tier_d_pairs(canonical_src, "cfta"):
                reverted = apply_single_pair_swap(canonical_src, pair, "cfta")
                s_ok, _, _, _, _, _ = _check_and_run_cfta(
                    auth,
                    reverted,
                    test_lanes=test_lanes,
                    reference_fn=reference_fn,
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                    expected_format=expected_format,
                    reference_bits=reference_bits,
                    requirements=requirements,
                )
                if s_ok:
                    rescuers.append(f"{pair[0]} <-> {pair[1]}")
            prior_slips = tuple(rescuers)
            if len(rescuers) == 1:
                prior_slip = rescuers[0]
            elif len(rescuers) > 1:
                prior_slip = "ambiguous"
                metrics = dict(metrics)
                metrics["prior_slip_candidates"] = list(rescuers)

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
        prior_slip_pair=prior_slip,
        prior_slip_pairs=prior_slips,
        detected_format=ext.detected_format,
        metrics=metrics,
    )

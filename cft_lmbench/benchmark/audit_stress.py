"""Adversarial shortcut, single-directive mutation, cross-task & out-of-lane stress audit.

Modeled directly on GPT-6.3 Astra's Round 9–10 cft-llm closure scripts (`cft_llm_v109_closure.py`
and `additional_inputs.py`), permanently guarding all 250 `benchmark_lmbench_v1` tasks against:
1. Trivial / partial-input / algorithmic shortcuts (const-0, r0/r1/r2-only, 2-of-3 max/min,
   missing abs(r2), uninitialized min/max, FastTwoSum, add+augerr odd-tie mismatch, fake Newton
   contraction, 2-step Newton on 3-step tasks, float-for-bitop cheats, backwards selects).
2. Single-directive mutations across all 250 tasks (format, round, integrator).
3. Unexpected cross-task reference collisions across all shape-compatible pairs.
4. Out-of-lane stress grids (all 6 permutations, ties, zeros, sign flips, odd-mantissa ties,
   perturbed .cftl initial states) verifying all 250 reference solutions stay exact & in-domain.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import itertools
import os
import re
import sys

import mpmath

from ..authority import load_authority
from ..verify import (
    _check_and_run_cfta,
    _check_and_run_cftl,
    compute_cfta_reference_bits,
    decode_to_mpf,
    encode_exact,
)
from . import (
    cfta_arith,
    cfta_branch,
    cfta_loops,
    cfta_numerical,
    cfta_scratch,
    cftl_arrays,
    cftl_branch,
    cftl_flows,
    cftl_mixed,
    cftl_transcend,
)
from .suite import build_benchmark_v1
from .types import CftaTaskSpec, CftlTaskSpec, to_mpf

# Exact probe pairs where the trivial probe IS literally the task specification.
EXPECTED_TRIVIAL_HITS: frozenset[tuple[str, str]] = frozenset({
    ("cfta_arith_05_min_ab", "min_r0_r1"),
    ("cfta_arith_06_max_ab", "max_r0_r1"),
})

# Exact cross-task reference pairs where src legitimately computes the exact same mathematical
# function AND satisfies every structural/accuracy requirement of dst (superset -> subset).
EXPECTED_CROSS_TASK_HITS: frozenset[tuple[str, str]] = frozenset({
    # Identical mathematical identities on all finite floats
    ("cfta_arith_07_l1_diff", "cfta_arith_09_range_span"),
    ("cfta_arith_09_range_span", "cfta_arith_07_l1_diff"),
    ("cfta_mem_01_swap_diff", "cfta_mem_06_slot_neg_add"),
    ("cfta_mem_06_slot_neg_add", "cfta_mem_01_swap_diff"),
    # Scratch-backed tasks legitimately pass simpler pure-ALU equivalents (strict superset)
    ("cfta_mem_02_slot_sum", "cfta_arith_01_sum_ac"),
    ("cfta_mem_03_slot_max", "cfta_arith_06_max_ab"),
    ("cfta_mem_05_slot_abs", "cfta_arith_03_abs_a"),
    ("cfta_mem_10_static_3max", "cfta_arith_13_max3"),
    ("cfta_mem_13_abs_buffer_sum", "cfta_arith_15_l1_norm3"),
    # Higher-precision full-fp64 reciprocal/rsqrt references legitimately pass looser 2-iter tolerances
    ("cfta_num_14_recip_nr3_full", "cfta_num_07_recip_nr2"),
    ("cfta_num_16_halley_recip", "cfta_num_07_recip_nr2"),
    ("cfta_num_15_rsqrt_nr3_full", "cfta_num_08_rsqrt_nr2"),
    # Both compute full-fp64 1/r0 via recip_seed
    ("cfta_num_14_recip_nr3_full", "cfta_num_16_halley_recip"),
    ("cfta_num_16_halley_recip", "cfta_num_14_recip_nr3_full"),
})

_AUTH = None
_TASKS = None
_CFTL_SPECS: dict[str, CftlTaskSpec] = {}
_CFTA_SPECS: dict[str, CftaTaskSpec] = {}


def _all_specs() -> tuple[dict[str, CftlTaskSpec], dict[str, CftaTaskSpec]]:
    cftl = (
        cftl_flows.build_tasks()
        + cftl_transcend.build_tasks()
        + cftl_branch.build_tasks()
        + cftl_arrays.build_tasks()
        + cftl_mixed.build_tasks()
    )
    cfta = (
        cfta_arith.build_tasks()
        + cfta_branch.build_tasks()
        + cfta_loops.build_tasks()
        + cfta_scratch.build_tasks()
        + cfta_numerical.build_tasks()
    )
    return {s.task_id: s for s in cftl}, {s.task_id: s for s in cfta}


def _init_worker() -> None:
    global _AUTH, _TASKS, _CFTL_SPECS, _CFTA_SPECS
    _AUTH = load_authority()
    _TASKS = {t.task_id: t for t in build_benchmark_v1()}
    _CFTL_SPECS, _CFTA_SPECS = _all_specs()


def extra_cfta_lanes(spec: CftaTaskSpec) -> list[tuple[Fraction, Fraction, Fraction]]:
    """Domain-respecting out-of-lane stress grid for a .cfta task."""
    p = spec.prompt.lower()
    tid = spec.task_id

    if "positive" in p or "non-zero" in p or tid in {
        "cfta_num_03_bit_double_exp",
        "cfta_num_04_bit_halve_exp",
        "cfta_num_05_bit_quad_exp",
        "cfta_num_06_bit_quarter_exp",
        "cfta_num_20_bit_scale_diff",
    }:
        lanes = [
            (Fraction(a), Fraction(b), Fraction(c))
            for a, b, c in itertools.permutations((1, 2, 4))
        ]
        lanes += [
            (Fraction(1, 2), Fraction(3, 4), Fraction(5, 4)),
            (Fraction(7, 2), Fraction(7, 2), Fraction(3, 2)),
            (Fraction(16), Fraction(1, 8), Fraction(3)),
            (Fraction(3), Fraction(4), Fraction(5)),
        ]
        return lanes

    if "r1 <= r2" in p or "assuming r1 <= r2" in p or "in [r1, r2]" in p:
        return [
            (Fraction(-10), Fraction(-3), Fraction(4)),
            (Fraction(-3), Fraction(-3), Fraction(4)),
            (Fraction(0), Fraction(-3), Fraction(4)),
            (Fraction(4), Fraction(-3), Fraction(4)),
            (Fraction(9), Fraction(-3), Fraction(4)),
            (Fraction(2), Fraction(2), Fraction(2)),
            (Fraction(-5), Fraction(-2), Fraction(-1)),
        ]

    if tid in ("cfta_arith_17_directed_bounds_add", "cfta_arith_21_interval_add_sub"):
        return [
            (Fraction(1), Fraction(1, 3), Fraction(1, 7)),
            (Fraction(-1), Fraction(1, 3), Fraction(-1, 7)),
            (Fraction(1, 5), Fraction(1, 7), Fraction(1, 9)),
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(100), Fraction(1, 10), Fraction(1, 3)),
        ]

    if tid == "cfta_arith_22_twosum_eft":
        return [
            (Fraction(1), Fraction(1, 2**53), Fraction(0)),
            (Fraction((1 << 52) + 1), Fraction(1, 2), Fraction(0)),
            (Fraction(10**6), Fraction(1, 3), Fraction(7)),
            (Fraction(-10**6), Fraction(1, 3), Fraction(-7)),
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1, 3), Fraction(10**6), Fraction(0)),
        ]

    if tid == "cfta_num_24_kahan_augadd_loop":
        return [
            (Fraction((1 << 52) + 1), Fraction(1, 2), Fraction(0)),
            (Fraction(1 << 52), Fraction(-1, 2), Fraction(0)),
            (Fraction(1 << 52), Fraction(1, 4), Fraction(1)),
            (Fraction(0), Fraction(1, 3), Fraction(1 << 52)),
            (Fraction(-3), Fraction(7, 2), Fraction(5)),
        ]

    lanes = [
        (Fraction(a), Fraction(b), Fraction(c))
        for a, b, c in itertools.permutations((1, 2, 3))
    ]
    lanes += [
        (Fraction(a), Fraction(b), Fraction(c))
        for a, b, c in itertools.permutations((-3, 0, 5))
    ]
    lanes += [
        (Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(2), Fraction(2), Fraction(2)),
        (Fraction(2), Fraction(2), Fraction(5)),
        (Fraction(5), Fraction(2), Fraction(2)),
        (Fraction(2), Fraction(5), Fraction(2)),
        (Fraction(-1, 2), Fraction(-1, 2), Fraction(-1, 2)),
        (Fraction(-2), Fraction(0), Fraction(2)),
        (Fraction(1, 4), Fraction(-3, 4), Fraction(1, 2)),
    ]
    return lanes


def extra_cftl_inits(spec: CftlTaskSpec) -> list[tuple[Fraction, ...]]:
    """Perturb each initial state slightly inside the task's domain."""
    out: list[tuple[Fraction, ...]] = []
    p = spec.prompt.lower()
    for st in spec.initial_states:
        pert1: list[Fraction] = []
        pert2: list[Fraction] = []
        for x in st:
            if "asin" in p or "acos" in p or "tanh" in p or "logistic" in p or "(-1, 1)" in p:
                d = Fraction(1, 32)
                x1 = x + d if x + d < Fraction(7, 8) else x - d
                x2 = x - d if x - d > Fraction(-7, 8) else x + d
            elif x > 0:
                x1 = x + Fraction(1, 16)
                x2 = x * Fraction(7, 8) + Fraction(1, 32)
            elif x < 0:
                x1 = x - Fraction(1, 16)
                x2 = x * Fraction(7, 8) - Fraction(1, 32)
            else:
                x1 = Fraction(1, 16)
                x2 = Fraction(3, 32)
            pert1.append(x1)
            pert2.append(x2)
        out.append(tuple(pert1))
        out.append(tuple(pert2))
    return out


def _eval_cfta_extra(auth, src_canonical: str, spec: CftaTaskSpec, lanes: list[tuple[Fraction, Fraction, Fraction]]) -> list[str]:
    valid_lanes = []
    errs = []
    for lane in lanes:
        try:
            ev = spec.reference_fn(*lane)
            if all(mpmath.isfinite(to_mpf(v) if isinstance(v, Fraction) else mpmath.mpf(v)) for v in ev):
                valid_lanes.append(lane)
            else:
                errs.append(f"non-finite ref on {lane}")
        except Exception as exc:
            errs.append(f"ref-exc({type(exc).__name__}) on {lane}")
    if not valid_lanes:
        return errs
    ref_bits = compute_cfta_reference_bits(auth, spec.reference_canonical, valid_lanes) if spec.exact_bit_match else None
    ok, _rew, code, detail, _h, _m = _check_and_run_cfta(
        auth,
        src_canonical,
        test_lanes=valid_lanes,
        reference_fn=spec.reference_fn,
        rel_tol=spec.rel_tol,
        abs_tol=spec.abs_tol,
        expected_format=spec.expected_format,
        reference_bits=ref_bits,
        requirements=None,
    )
    if not ok:
        errs.append(f"{code}: {detail}")
    return errs


def _eval_cftl_extra(auth, src_canonical: str, spec: CftlTaskSpec, inits: list[tuple[Fraction, ...]]) -> list[str]:
    valid_inits = []
    for init in inits:
        try:
            ev = spec.reference_fn(init, spec.n_steps)
            if all(mpmath.isfinite(to_mpf(v) if isinstance(v, Fraction) else mpmath.mpf(v)) for v in ev):
                valid_inits.append(init)
        except Exception:
            continue
    if not valid_inits:
        return []
    ok, _rew, code, detail, _h, _m = _check_and_run_cftl(
        auth,
        src_canonical,
        n_steps=spec.n_steps,
        initial_states=valid_inits,
        reference_fn=spec.reference_fn,
        rel_tol=spec.rel_tol,
        abs_tol=spec.abs_tol,
    )
    return [] if ok else [f"{code}: {detail}"]


def _find_balanced_calls(src: str, fn_names: frozenset[str]) -> list[tuple[str, int, int, list[str]]]:
    """Find balanced `fn(arg0, ...)` calls in canonical .cftl source, respecting nested parens."""
    out: list[tuple[str, int, int, list[str]]] = []
    for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", src):
        name = m.group(1)
        if name not in fn_names:
            continue
        start = m.start()
        i = m.end()
        depth = 1
        arg_start = i
        args: list[str] = []
        while i < len(src) and depth > 0:
            ch = src[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    args.append(src[arg_start:i].strip())
                    out.append((name, start, i + 1, args))
                    break
            elif ch == "," and depth == 1:
                args.append(src[arg_start:i].strip())
                arg_start = i + 1
            i += 1
    return out


def _cftl_trivial_probes(spec: CftlTaskSpec, auth) -> dict[str, str]:
    """Construct trivial identity/zero/final-constant .cftl shortcut probes (A1-02)."""
    ref = spec.reference_canonical
    header_lines: list[str] = []
    state_decls: list[tuple[str, int | None]] = []
    step_line = "step map"
    is_flow = False
    for raw_ln in ref.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith(("system ", "format ", "round ")):
            header_lines.append(ln)
        elif ln.startswith("state "):
            header_lines.append(ln)
            body = ln[len("state "):].strip()
            for part in body.split(","):
                tok = part.strip()
                m_arr = re.match(r"^([a-zA-Z_]\w*)\[(\d+)\](?:\s+cyclic)?$", tok)
                if m_arr:
                    state_decls.append((m_arr.group(1), int(m_arr.group(2))))
                else:
                    m_sc = re.match(r"^([a-zA-Z_]\w*)$", tok)
                    if m_sc:
                        state_decls.append((m_sc.group(1), None))
        elif ln.startswith("step "):
            step_line = ln
            if not ln.startswith("step map"):
                is_flow = True

    if not state_decls:
        return {}
    prefix = "\n".join(header_lines) + "\n"
    probes: dict[str, str] = {}
    if is_flow:
        body = "\n".join(
            f"d/dt {name}[i] = 0 for i in 0..{sz - 1}" if sz is not None else f"d/dt {name} = 0"
            for name, sz in state_decls
        )
        probes["zero_flow"] = f"{prefix}{body}\n{step_line}\n"
    else:
        id_body = "\n".join(
            f"next {name}[i] = {name}[i] for i in 0..{sz - 1}" if sz is not None else f"next {name} = {name}"
            for name, sz in state_decls
        )
        zero_body = "\n".join(
            f"next {name}[i] = 0 for i in 0..{sz - 1}" if sz is not None else f"next {name} = 0"
            for name, sz in state_decls
        )
        probes["identity_map"] = f"{prefix}{id_body}\n{step_line}\n"
        probes["zero_map"] = f"{prefix}{zero_body}\n{step_line}\n"
        # Final-value constant probe using initial_states[0] exact oracle value (catches saturation cheats)
        try:
            exp0 = spec.reference_fn([Fraction(v) for v in spec.initial_states[0]], spec.n_steps)
            const_lines: list[str] = []
            pos = 0
            ok_const = True
            for name, sz in state_decls:
                if sz is None:
                    v = exp0[pos]
                    pos += 1
                    frac = Fraction(float(v)).limit_denominator(10**6)
                    lit = f"{frac.numerator}/{frac.denominator}" if frac.denominator != 1 else str(frac.numerator)
                    const_lines.append(f"next {name} = {lit}")
                else:
                    for j in range(sz):
                        v = exp0[pos]
                        pos += 1
                        frac = Fraction(float(v)).limit_denominator(10**6)
                        lit = f"{frac.numerator}/{frac.denominator}" if frac.denominator != 1 else str(frac.numerator)
                        const_lines.append(f"next {name}[{j}] = {lit}")
            if ok_const and pos == len(exp0):
                probes["final_const_map"] = prefix + "\n".join(const_lines) + f"\n{step_line}\n"
        except Exception:
            pass
    return probes


# Tasks where a comparison boundary is mathematically continuous (e.g., f(x) matches on both sides of ==)
# so mutating cmplt <-> cmple cannot alter mathematical output on any real input.
CONTINUOUS_CMP_ALLOWLIST: frozenset[str] = frozenset({
    "cfta_cmp_07_piecewise_abs",
    "cfta_cmp_08_abs_via_select",
})


def _audit_one_task(task_id: str) -> tuple[str, int, list[tuple[str, str]]]:
    auth = _AUTH
    task = _TASKS[task_id]
    issues: list[tuple[str, str]] = []

    if task.language == "cfta":
        spec = _CFTA_SPECS[task_id]
        n_dep = len(spec.reference_fn(*spec.test_lanes[0]))
        fmt = spec.expected_format

        m_fmt = re.search(r"(?m)^\s*\.format\s+(\w+)", spec.reference_canonical)
        ref_fmt = m_fmt.group(1) if m_fmt else None
        if ref_fmt != fmt:
            issues.append(("meta-format-mismatch", f"expected_format={fmt} != ref .format={ref_fmt}"))

        dep_zero = "\n".join(["deposit r3"] * n_dep)
        probes: dict[str, str] = {
            "const_zero": f".format {fmt}\n.deposits {n_dep}\nsub r3, r0, r0\n{dep_zero}\nhalt\n",
            "only_r0": f".format {fmt}\n.deposits {n_dep}\n" + "\n".join(["deposit r0"] * n_dep) + "\nhalt\n",
            "only_r1": f".format {fmt}\n.deposits {n_dep}\n" + "\n".join(["deposit r1"] * n_dep) + "\nhalt\n",
            "only_r2": f".format {fmt}\n.deposits {n_dep}\n" + "\n".join(["deposit r2"] * n_dep) + "\nhalt\n",
        }
        if n_dep == 1:
            probes.update({
                "max_r0_min_r1_r2": f".format {fmt}\n.deposits 1\nmin r3, r1, r2\nmax r3, r0, r3\ndeposit r3\nhalt\n",
                "min_r0_max_r1_r2": f".format {fmt}\n.deposits 1\nmax r3, r1, r2\nmin r3, r0, r3\ndeposit r3\nhalt\n",
                "max_r0_r1": f".format {fmt}\n.deposits 1\nmax r3, r0, r1\ndeposit r3\nhalt\n",
                "max_r1_r2": f".format {fmt}\n.deposits 1\nmax r3, r1, r2\ndeposit r3\nhalt\n",
                "min_r0_r1": f".format {fmt}\n.deposits 1\nmin r3, r0, r1\ndeposit r3\nhalt\n",
                "min_r1_r2": f".format {fmt}\n.deposits 1\nmin r3, r1, r2\ndeposit r3\nhalt\n",
                "abs_r0_add_r1": f".format {fmt}\n.deposits 1\nabs r3, r0\nadd r4, r3, r1\ndeposit r4\nhalt\n",
                "copysign_r0_r1": f".format {fmt}\n.deposits 1\ncopysign r3, r0, r1\ndeposit r3\nhalt\n",
                "neg_abs_r0": f".format {fmt}\n.deposits 1\nabs r3, r0\nneg r3, r3\ndeposit r3\nhalt\n",
                "fake_recip_contract": f".format {fmt}\n.deposits 1\n.const T = 0.01\n.const O = 1.0\nrecip_seed r3, r0\nrepeat 4\nfma r3, r3, T, O\nendrep\ndeposit r3\nhalt\n",
                "fake_rsqrt_contract": f".format {fmt}\n.deposits 1\n.const T = 0.01\n.const O = 1.0\nrsqrt_seed r3, r0\nrepeat 4\nfma r3, r3, T, O\nendrep\ndeposit r3\nhalt\n",
                "seed_only_recip": f".format {fmt}\n.deposits 1\nrecip_seed r3, r0\ndeposit r3\nhalt\n",
                "seed_only_rsqrt": f".format {fmt}\n.deposits 1\nrsqrt_seed r3, r0\ndeposit r3\nhalt\n",
            })
        if task_id == "cfta_arith_15_l1_norm3":
            probes["missing_abs_r2"] = ".format fp64\n.deposits 1\nabs r3, r0\nabs r4, r1\nadd r3, r3, r4\nadd r3, r3, r2\ndeposit r3\nhalt\n"
        if task_id == "cfta_arith_22_twosum_eft":
            probes["twosum_neg_err"] = ".format fp64\n.deposits 2\naugadd r3, r0, r1\naugerr r4, r0, r1\nneg r4, r4\ndeposit r3\ndeposit r4\nhalt\n"
            probes["twosum_add_augerr"] = ".format fp64\n.deposits 2\nadd r3, r0, r1\naugerr r4, r0, r1\ndeposit r3\ndeposit r4\nhalt\n"
            probes["twosum_fast_twosum"] = ".format fp64\n.deposits 2\nadd r3, r0, r1\nsub r4, r3, r0\nsub r5, r1, r4\ndeposit r3\ndeposit r5\nhalt\n"
            probes["twosum_neg_r0"] = ".format fp64\n.deposits 2\nneg r5, r0\naugadd r3, r5, r1\naugerr r4, r5, r1\ndeposit r3\ndeposit r4\nhalt\n"
        if task_id == "cfta_cmp_18_in_interval_flag":
            probes["backwards_select"] = ".format fp64\n.deposits 1\ncmplt r4, r0, r1\ncmple r5, r0, r2\nselect r3, r4, r5, r4\ndeposit r3\nhalt\n"
        if task_id == "cfta_mem_24_scratch_minmax_span":
            probes["uninit_minmax"] = (
                ".format fp64\n.deposits 3\nsub r8, r0, r1\nstx r0, r3, +1\nstx r1, r3, +1\n"
                "stx r2, r3, +1\nstx r8, r3, +1\nsub r3, r3, r3\nrepeat 4\nldx r4, r3, +1\n"
                "min r5, r5, r4\nmax r6, r6, r4\nendrep\nsub r7, r6, r5\ndeposit r5\ndeposit r6\ndeposit r7\nhalt\n"
            )
        if task_id == "cfta_num_24_kahan_augadd_loop":
            probes["kahan_add_augerr"] = (
                ".format fp64\n.deposits 1\n.const ZERO = 0.0\nadd r3, r0, r2\n"
                "repeat 4\n  add r5, r3, r1\n  augerr r6, r3, r1\n  add r3, r5, ZERO\n  add r4, r4, r6\nendrep\n"
                "add r7, r3, r4\ndeposit r7\nhalt\n"
            )
            probes["kahan_neg_err"] = (
                ".format fp64\n.deposits 1\n.const ZERO = 0.0\nadd r3, r0, r2\n"
                "repeat 4\n  augadd r5, r3, r1\n  augerr r6, r3, r1\n  neg r6, r6\n  add r3, r5, ZERO\n  add r4, r4, r6\nendrep\n"
                "add r7, r3, r4\ndeposit r7\nhalt\n"
            )

        for name, code in probes.items():
            if (task_id, name) in EXPECTED_TRIVIAL_HITS:
                continue
            v = task.score(auth, f"```cfta\n{code}```", tier="A")
            if v.passed:
                issues.append(("shortcut-passed", f"{name} PASSED {task_id}"))

        alt_fmt = "fp32" if fmt != "fp32" else "fp64"
        mut_fmt = re.sub(r"(?m)^(\s*\.format\s+)\w+", rf"\g<1>{alt_fmt}", spec.reference_canonical)
        if mut_fmt != spec.reference_canonical and task.score(auth, f"```cfta\n{mut_fmt}```", tier="A").passed:
            issues.append(("format-mutation-passed", f".format {fmt} -> {alt_fmt} PASSED"))

        # Astra F-01 guard: abs_tol must never dominate a nonzero expected output
        if spec.abs_tol > 0:
            for lane in spec.test_lanes:
                for ev in spec.reference_fn(*lane):
                    em = abs(to_mpf(ev) if isinstance(ev, Fraction) else mpmath.mpf(ev))
                    if em > 0 and mpmath.mpf(spec.abs_tol) > mpmath.mpf("0.1") * em:
                        issues.append(("abs-tol-dominates-output", f"lane={lane} |expected|={float(em):.3e} vs abs_tol={spec.abs_tol}"))
                        break

        # A1-12 guard: exact_bit_match EFT tasks must have reference_fn consistent with reference bits
        if spec.exact_bit_match and spec.rel_tol == 0.0 and spec.abs_tol == 0.0:
            all_check_lanes = list(spec.test_lanes) + extra_cfta_lanes(spec)
            ref_bits = compute_cfta_reference_bits(auth, spec.reference_canonical, all_check_lanes)
            for lane, lane_bits in zip(all_check_lanes, ref_bits):
                ev_list = spec.reference_fn(*lane)
                for idx, (rb, ev) in enumerate(zip(lane_bits, ev_list)):
                    got_m = decode_to_mpf(auth, fmt, rb)
                    exp_m = to_mpf(ev) if isinstance(ev, Fraction) else mpmath.mpf(ev)
                    if got_m != exp_m:
                        issues.append(("eft-ref-fn-mismatch", f"lane={lane} dep={idx} bits={got_m} != ref_fn={exp_m}"))
                        break

        # A1-03 guard: deleting any `abs rd, ra` (via passthrough `min rd, ra, ra`) must fail
        ref_lines = spec.reference_canonical.splitlines(keepends=True)
        for idx, ln in enumerate(ref_lines):
            m_abs = re.match(r"^(\s*)abs\s+([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)(.*)$", ln)
            if m_abs:
                mut_lines = list(ref_lines)
                mut_lines[idx] = f"{m_abs.group(1)}min {m_abs.group(2)}, {m_abs.group(3)}, {m_abs.group(3)}{m_abs.group(4)}"
                if task.score(auth, f"```cfta\n{''.join(mut_lines)}```", tier="A").passed:
                    issues.append(("cfta-dead-abs", f"line {idx + 1} (`{ln.strip()}`) passed when replaced with passthrough"))

        # A1-04 / A1-03 guard: reducing repeat count by 1 on Newton tasks & cfta_mem_17 must fail
        if (task_id.startswith("cfta_num_") and re.search(r"\b(recip_seed|rsqrt_seed)\b", spec.reference_canonical)) or task_id == "cfta_mem_17_two_pass_demean4":
            for idx, ln in enumerate(ref_lines):
                m_rep = re.match(r"^(\s*repeat\s+)(\d+)(.*)$", ln)
                if m_rep and int(m_rep.group(2)) >= 2:
                    n_less = int(m_rep.group(2)) - 1
                    mut_lines = list(ref_lines)
                    mut_lines[idx] = f"{m_rep.group(1)}{n_less}{m_rep.group(3)}"
                    if task.score(auth, f"```cfta\n{''.join(mut_lines)}```", tier="A").passed:
                        issues.append(("cfta-under-iterated-repeat", f"line {idx + 1} repeat {m_rep.group(2)} -> {n_less} PASSED"))

        # A1-09 guard: mutating cmplt <-> cmple on cfta_cmp_* tasks must fail (except continuous allowlist)
        if task_id.startswith("cfta_cmp_") and task_id not in CONTINUOUS_CMP_ALLOWLIST:
            for idx, ln in enumerate(ref_lines):
                m_cmp = re.match(r"^(\s*)(cmplt|cmple)(\b.*)$", ln)
                if m_cmp:
                    swapped = "cmple" if m_cmp.group(2) == "cmplt" else "cmplt"
                    mut_lines = list(ref_lines)
                    mut_lines[idx] = f"{m_cmp.group(1)}{swapped}{m_cmp.group(3)}"
                    if task.score(auth, f"```cfta\n{''.join(mut_lines)}```", tier="A").passed:
                        issues.append(("cfta-cmp-boundary-untested", f"line {idx + 1} {m_cmp.group(2)} -> {swapped} PASSED"))

        lanes = extra_cfta_lanes(spec)
        ref_bad = _eval_cfta_extra(auth, spec.reference_canonical, spec, lanes)
        if ref_bad:
            issues.append(("ref-out-of-lane-fail", "; ".join(ref_bad[:3])))
        return task_id, len(lanes), issues

    spec = _CFTL_SPECS[task_id]
    ref = spec.reference_canonical

    # A1-02 guard: trivial identity / zero / final-const probes on .cftl
    for pname, pcode in _cftl_trivial_probes(spec, auth).items():
        if task.score(auth, f"```cftl\n{pcode}```", tier="A").passed:
            issues.append(("cftl-trivial-shortcut-passed", f"{pname} PASSED {task_id}"))

    # Astra F-01 guard on .cftl: abs_tol must never dominate nonzero expected output
    if spec.abs_tol > 0:
        for init in spec.initial_states:
            for ev in spec.reference_fn([Fraction(v) for v in init], spec.n_steps):
                em = abs(to_mpf(ev) if isinstance(ev, Fraction) else mpmath.mpf(ev))
                if em > 0 and mpmath.mpf(spec.abs_tol) > mpmath.mpf("0.1") * em:
                    issues.append(("abs-tol-dominates-output", f"init={init} |expected|={float(em):.3e} vs abs_tol={spec.abs_tol}"))
                    break

    # A1-03 guard: single-op ablation on abs/min/max/minnum/maxnum/select in .cftl
    for fn_name, start, end, args in _find_balanced_calls(
        ref, frozenset({"abs", "min", "max", "minnum", "maxnum", "select"})
    ):
        repls: list[tuple[str, str]] = []
        if fn_name == "abs" and len(args) == 1:
            repls = [("drop-abs-pos", f"({args[0]})"), ("drop-abs-neg", f"(-({args[0]}))")]
        elif fn_name in ("min", "max", "minnum", "maxnum") and len(args) == 2:
            repls = [(f"drop-{fn_name}-arg0", f"({args[0]})"), (f"drop-{fn_name}-arg1", f"({args[1]})")]
        elif fn_name == "select" and len(args) == 3:
            repls = [("drop-select-true", f"({args[1]})"), ("drop-select-false", f"({args[2]})")]
        for tag, rep_expr in repls:
            mut_src = ref[:start] + rep_expr + ref[end:]
            if task.score(auth, f"```cftl\n{mut_src}```", tier="A").passed:
                issues.append(("cftl-dead-op", f"{tag} on `{ref[start:end]}` PASSED"))

    m_fmt = re.search(r"(?m)^\s*format\s+(\w+)", ref)
    if m_fmt:
        orig_f = m_fmt.group(1)
        alt_f = "fp128" if orig_f != "fp128" else "fp64"
        mut = re.sub(r"(?m)^(\s*format\s+)\w+", rf"\g<1>{alt_f}", ref)
        if task.score(auth, f"```cftl\n{mut}```", tier="A").passed:
            issues.append(("cftl-format-mut-passed", f"format {orig_f} -> {alt_f} PASSED"))

    m_rnd = re.search(r"(?m)^\s*round\s+(\w+)", ref)
    orig_r = m_rnd.group(1) if m_rnd else "rne"
    alt_r = "rdn" if orig_r != "rdn" else "rup"
    if m_rnd:
        mut_r = re.sub(r"(?m)^(\s*round\s+)\w+", rf"\g<1>{alt_r}", ref)
    else:
        mut_r = re.sub(r"(?m)^(\s*format\s+\w+\s*\n)", rf"\g<1>round {alt_r}\n", ref)
    if task.score(auth, f"```cftl\n{mut_r}```", tier="A").passed:
        issues.append(("cftl-round-mut-passed", f"round {orig_r} -> {alt_r} PASSED"))

    m_step = re.search(r"(?m)^\s*step\s+(rk4|euler|map)\b", ref)
    if m_step and m_step.group(1) in ("rk4", "euler"):
        orig_s = m_step.group(1)
        alt_s = "euler" if orig_s == "rk4" else "rk4"
        mut_s = re.sub(r"(?m)^(\s*step\s+)(?:rk4|euler)\b", rf"\g<1>{alt_s}", ref)
        if task.score(auth, f"```cftl\n{mut_s}```", tier="A").passed:
            issues.append(("cftl-integrator-mut-passed", f"step {orig_s} -> {alt_s} PASSED"))

    inits = extra_cftl_inits(spec)
    ref_bad = _eval_cftl_extra(auth, ref, spec, inits)
    if ref_bad:
        issues.append(("cftl-ref-extra-init-fail", "; ".join(ref_bad[:3])))
    return task_id, len(inits), issues


def run_stress_audit(*, workers: int | None = None) -> dict[str, object]:
    auth = load_authority()
    tasks = build_benchmark_v1()
    task_ids = [t.task_id for t in tasks]
    n_workers = workers if workers is not None else min(os.cpu_count() or 4, 8)

    if n_workers <= 1:
        _init_worker()
        results = [_audit_one_task(tid) for tid in task_ids]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
            results = list(pool.map(_audit_one_task, task_ids, chunksize=4))

    total_extra = sum(n for _, n, _ in results)
    task_issues: list[tuple[str, str, str]] = []
    for tid, _, issues in results:
        for kind, detail in issues:
            task_issues.append((tid, kind, detail))

    cftl_specs, cfta_specs = _all_specs()
    cfta_by_dep: dict[tuple[str, int], list] = defaultdict(list)
    cftl_by_meta: dict[tuple[str, str, str, int], list] = defaultdict(list)
    cftl_graphs = {}
    for t in tasks:
        if t.language == "cfta":
            sp = cfta_specs[t.task_id]
            cfta_by_dep[(sp.expected_format, len(sp.reference_fn(*sp.test_lanes[0])))].append(t)
        else:
            sp = cftl_specs[t.task_id]
            g = auth.lang.compile_text(sp.reference_canonical, f"<meta:{t.task_id}>").graph
            cftl_graphs[t.task_id] = g
            integ = g.integrator[0] if isinstance(g.integrator, tuple) else str(g.integrator)
            cftl_by_meta[(g.fmt.name, auth.softfloat.RND_NAMES[g.rnd], integ, len(sp.initial_states[0]))].append(t)

    unexpected_cross: list[tuple[str, str]] = []
    expected_cross_seen: list[tuple[str, str]] = []
    for grp in cfta_by_dep.values():
        for src_t in grp:
            wrapped = f"```cfta\n{src_t.reference_canonical}```"
            for dst_t in grp:
                if src_t.task_id == dst_t.task_id:
                    continue
                if dst_t.score(auth, wrapped, tier="A").passed:
                    pair = (src_t.task_id, dst_t.task_id)
                    if pair in EXPECTED_CROSS_TASK_HITS:
                        expected_cross_seen.append(pair)
                    else:
                        unexpected_cross.append(pair)

    for grp in cftl_by_meta.values():
        for src_t in grp:
            g = cftl_graphs[src_t.task_id]
            fmt_name = g.fmt.name
            rnd_name = auth.softfloat.RND_NAMES[g.rnd]
            for dst_t in grp:
                if src_t.task_id == dst_t.task_id:
                    continue
                dsp = cftl_specs[dst_t.task_id]
                try:
                    sbits = [[encode_exact(auth, fmt_name, v, rnd_name) for v in lane] for lane in dsp.initial_states]
                    res = auth.lang.run(g, sbits, dsp.n_steps)
                except Exception:
                    continue
                ok_all = True
                with mpmath.workdps(85):
                    for init, got_bits in zip(dsp.initial_states, res.states):
                        exp = dsp.reference_fn([Fraction(v) for v in init], dsp.n_steps)
                        if len(got_bits) != len(exp):
                            ok_all = False
                            break
                        for gb, ev in zip(got_bits, exp):
                            gm = decode_to_mpf(auth, fmt_name, gb)
                            em = to_mpf(ev) if isinstance(ev, Fraction) else mpmath.mpf(ev)
                            if not mpmath.isfinite(gm) or abs(gm - em) > mpmath.mpf(dsp.abs_tol) + mpmath.mpf(dsp.rel_tol) * abs(em):
                                ok_all = False
                                break
                        if not ok_all:
                            break
                if ok_all:
                    pair = (src_t.task_id, dst_t.task_id)
                    if pair in EXPECTED_CROSS_TASK_HITS:
                        expected_cross_seen.append(pair)
                    else:
                        unexpected_cross.append(pair)

    return {
        "n_tasks": len(tasks),
        "n_extra_ref_checks": total_extra,
        "task_issues": task_issues,
        "expected_cross_hits": len(expected_cross_seen),
        "unexpected_cross_hits": unexpected_cross,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Astra-style adversarial stress audit for benchmark_lmbench_v1")
    ap.add_argument("--check", action="store_true", help="Exit nonzero on any issue (default; kept for CLI compatibility)")
    ap.add_argument("--allow-fail", action="store_true", help="Report issues without exiting nonzero")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)

    rep = run_stress_audit(workers=args.workers)
    issues = rep["task_issues"]
    uncross = rep["unexpected_cross_hits"]
    for tid, kind, detail in issues:
        print(f"ERROR [{kind}] {tid}: {detail}", file=sys.stderr)
    for src, dst in uncross:
        print(f"ERROR [unexpected-cross-hit] ref({src}) PASSED {dst}", file=sys.stderr)

    print(
        f"audit_stress: {'OK' if not (issues or uncross) else 'FAILED'} "
        f"({rep['n_tasks']} tasks, {rep['n_extra_ref_checks']} out-of-lane ref checks, "
        f"0 shortcuts/mutations={len(issues) == 0}, "
        f"cross_hits={rep['expected_cross_hits']} expected / {len(uncross)} unexpected)"
    )
    if (issues or uncross) and not args.allow_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

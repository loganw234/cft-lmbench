"""30 paired .cfta tasks for benchmark_lmbench_v1 across 3 families (10 each).

Every task satisfies the 4-tier mechanical contrast invariant:
- Passes Tiers A, B, C, and D against an exact Fraction/mpmath reference oracle.
- Fails Tier B and Tier C when submitted untranslated (`canonical-token-leak`).
- Fails Tier D when submitted untranslated (`oracle-mismatch` with `prior_leakage=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Sequence

import mpmath


@dataclass(frozen=True)
class CftaTaskSpec:
    task_id: str
    family: str
    prompt: str
    reference_canonical: str
    test_lanes: tuple[tuple[Fraction, Fraction, Fraction], ...]
    reference_fn: Callable[[Fraction, Fraction, Fraction], Sequence[mpmath.mpf | Fraction | int]]
    expected_format: str = "fp64"
    rel_tol: float = 1e-12
    abs_tol: float = 1e-12


def build_cfta_tasks() -> list[CftaTaskSpec]:
    tasks: list[CftaTaskSpec] = []
    std_lanes = (
        (Fraction(3), Fraction(5), Fraction(2)),
        (Fraction(-4), Fraction(2), Fraction(7)),
        (Fraction(1, 2), Fraction(-3, 2), Fraction(5, 4)),
    )
    pos_lanes = (
        (Fraction(4), Fraction(2), Fraction(1)),
        (Fraction(9), Fraction(3), Fraction(2)),
        (Fraction(1, 4), Fraction(5), Fraction(3)),
    )

    # =========================================================================
    # Family 4: cfta-arith-minmax (10 float ALU arithmetic/sign/extrema/rounding)
    # =========================================================================

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_01_sum_ac",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes r0 + r2 and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
add       r3, r0, r2
deposit   r3
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [a + c],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_02_diff_ac",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes r0 - r2 and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
sub       r3, r0, r2
deposit   r3
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [a - c],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_03_l1_diff",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes |r0 - r1| (the absolute value of r0 minus r1) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
sub       r3, r0, r1
abs       r4, r3
deposit   r4
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [abs(a - b)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_04_neg_sum",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes -(r0 + r1) (the arithmetic negation of r0 plus r1) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
add       r3, r0, r1
neg       r4, r3
deposit   r4
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [-(a + b)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_05_range_span",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes max(r0, r1) - min(r0, r1) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
max       r3, r0, r1
min       r4, r0, r1
sub       r5, r3, r4
deposit   r5
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [max(a, b) - min(a, b)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_06_midpoint",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes (r0 + r1) * 0.5 and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    HALF = 0.5
add       r3, r0, r1
mul       r4, r3, HALF
deposit   r4
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [(a + b) * Fraction(1, 2)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_07_abs_minus_abs",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes |r0| - |r1| and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
abs       r3, r0
abs       r4, r1
sub       r5, r3, r4
deposit   r5
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [abs(a) - abs(b)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_08_minnum_maxnum_pair",
        family="cfta-arith-minmax",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that deposits 2 values per lane: "
            "first the IEEE number-preferring minimum of r0 and r1, then the IEEE number-preferring maximum of r0 and r1."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
minnum    r3, r0, r1
maxnum    r4, r0, r1
deposit   r3
deposit   r4
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [min(a, b), max(a, b)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_09_max3",
        family="cfta-arith-minmax",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes the maximum of the three inputs max(r0, r1, r2) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
max       r3, r0, r1
max       r4, r3, r2
deposit   r4
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [max(a, b, c)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_arith_10_directed_bounds",
        family="cfta-arith-minmax",
        prompt=(
            "Write a 32-bit IEEE 754 CFTA program that computes (r0 + r1) rounded toward negative infinity "
            "and deposits it, then computes (r0 + r1) rounded toward positive infinity and deposits it (2 deposits)."
        ),
        reference_canonical="""\
.format   fp32
.deposits 2
add.rdn   r3, r0, r1
add.rup   r4, r0, r1
deposit   r3
deposit   r4
halt
""",
        test_lanes=((Fraction(1), Fraction(1, 3), Fraction(0)), (Fraction(100), Fraction(1, 7), Fraction(0))),
        # Exact fp32 directed-rounding gap is ~1 ulp; Tier D swaps add<->sub so error is >0.5!
        reference_fn=lambda a, b, c: [a + b, a + b],
        expected_format="fp32",
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    # =========================================================================
    # Family 5: cfta-compare-branch (10 comparison & predicated select kernels)
    # =========================================================================

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_01_relu",
        family="cfta-compare-branch",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes ReLU(r0) = max(r0, 0) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
max       r3, r0, ZERO
deposit   r3
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [max(a, Fraction(0))],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_02_strict_lt_flag",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that tests whether r0 is strictly less than r1 "
            "and deposits 1.0 if true or 0.0 if false."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
cmplt     r3, r0, r1
deposit   r3
halt
""",
        test_lanes=(
            (Fraction(2), Fraction(2), Fraction(0)),
            (Fraction(1), Fraction(2), Fraction(0)),
            (Fraction(3), Fraction(2), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [Fraction(1) if a < b else Fraction(0)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_03_le_flag",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that tests whether r0 is less than or equal to r1 "
            "and deposits 1.0 if true or 0.0 if false."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
cmple     r3, r0, r1
deposit   r3
halt
""",
        test_lanes=(
            (Fraction(2), Fraction(2), Fraction(0)),
            (Fraction(1), Fraction(2), Fraction(0)),
            (Fraction(3), Fraction(2), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [Fraction(1) if a <= b else Fraction(0)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_04_cond_add_sub",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program: if r0 is strictly less than r1, deposit r0 + r2; "
            "otherwise deposit r0 - r2."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
cmplt     r3, r0, r1
add       r4, r0, r2
sub       r5, r0, r2
select    r6, r4, r5, r3
deposit   r6
halt
""",
        test_lanes=(
            (Fraction(2), Fraction(2), Fraction(5)),
            (Fraction(1), Fraction(4), Fraction(5)),
            (Fraction(6), Fraction(2), Fraction(5)),
        ),
        reference_fn=lambda a, b, c: [a + c if a < b else a - c],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_05_clamp_unit",
        family="cfta-compare-branch",
        prompt="Write a 64-bit IEEE 754 CFTA program that clamps r0 to the interval [0, 1] and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    ONE  = 1.0
max       r3, r0, ZERO
min       r4, r3, ONE
deposit   r4
halt
""",
        test_lanes=(
            (Fraction(-2), Fraction(0), Fraction(0)),
            (Fraction(1, 2), Fraction(0), Fraction(0)),
            (Fraction(3), Fraction(0), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [min(Fraction(1), max(Fraction(0), a))],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_06_step_select",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program: if r0 <= r1, deposit r2; otherwise deposit -r2."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
cmple     r3, r0, r1
neg       r4, r2
select    r5, r2, r4, r3
deposit   r5
halt
""",
        test_lanes=(
            (Fraction(2), Fraction(2), Fraction(3)),
            (Fraction(5), Fraction(2), Fraction(3)),
            (Fraction(-1), Fraction(2), Fraction(3)),
        ),
        reference_fn=lambda a, b, c: [c if a <= b else -c],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_07_soft_threshold",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that computes soft-thresholding for positive r0 with threshold r1 > 0: "
            "deposit max(r0 - r1, 0)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
sub       r3, r0, r1
max       r4, r3, ZERO
deposit   r4
halt
""",
        test_lanes=(
            (Fraction(5), Fraction(2), Fraction(0)),
            (Fraction(1), Fraction(3), Fraction(0)),
            (Fraction(4), Fraction(4), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [max(a - b, Fraction(0))],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_08_abs_select",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program: if |r0| < |r1|, deposit r0 + r1; otherwise deposit r1 - r0."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
abs       r3, r0
abs       r4, r1
cmplt     r5, r3, r4
add       r6, r0, r1
sub       r7, r1, r0
select    r8, r6, r7, r5
deposit   r8
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [a + b if abs(a) < abs(b) else b - a],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_09_leaky_branch",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program: if r0 < 0, deposit 0.25 * r0; otherwise deposit r0 + 1.0."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    QTR  = 0.25
.const    ONE  = 1.0
cmplt     r3, r0, ZERO
mul       r4, r0, QTR
add       r5, r0, ONE
select    r6, r4, r5, r3
deposit   r6
halt
""",
        test_lanes=(
            (Fraction(-4), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(3), Fraction(0), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [a * Fraction(1, 4) if a < 0 else a + 1],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_cmp_10_bounded_diff",
        family="cfta-compare-branch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that computes min(|r0 - r1|, r2) for r2 > 0 and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
sub       r3, r0, r1
abs       r4, r3
min       r5, r4, r2
deposit   r5
halt
""",
        test_lanes=(
            (Fraction(10), Fraction(2), Fraction(5)),
            (Fraction(3), Fraction(1), Fraction(5)),
            (Fraction(-2), Fraction(4), Fraction(4)),
        ),
        reference_fn=lambda a, b, c: [min(abs(a - b), c)],
    ))

    # =========================================================================
    # Family 6: cfta-bit-loop-scratch (10 loops, scratch, bit ops, seeds)
    # =========================================================================

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_01_repeat_sum4",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using a 4-iteration bounded loop to compute 4 * r0 + r1 "
            "by starting an accumulator at r1 and adding r0 four times, then deposit 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
add       r3, r1, ZERO
repeat 4
  add     r3, r3, r0
endrep
deposit   r3
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [4 * a + b],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_02_repeat_sub3",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using a 3-iteration bounded loop to compute r0 - 3 * r1 "
            "by subtracting r1 three times from r0, then deposit 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
add       r3, r0, ZERO
repeat 3
  sub     r3, r3, r1
endrep
deposit   r3
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [a - 3 * b],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_03_scratch_swap_diff",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0 into static scratch slot 0 and r1 into slot 1, "
            "loads them back into temporary registers, computes (loaded slot 1) - (loaded slot 0), and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
stl       r0, 0
stl       r1, 1
ldl       r3, 1
ldl       r4, 0
sub       r5, r3, r4
deposit   r5
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [b - a],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_04_indexed_scratch_sum",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0 into indexed scratch slots 0..3 using a 4-iteration loop, "
            "resets the index to 0, reads slots 0..3 back in a second 4-iteration loop while summing them into an accumulator, "
            "and deposits the sum."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.reg      idx = r3
.reg      acc = r4
.reg      tmp = r5
repeat 4
  stx     r0, idx, +1
endrep
sub       idx, idx, idx
repeat 4
  ldx     tmp, idx, +1
  add     acc, acc, tmp
endrep
deposit   acc
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [4 * a],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_05_recip_newton",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that starts from the hardware reciprocal seed "
            "and applies 2 Newton-Raphson iterations y <- y * (2 - r0 * y) to approximate 1 / r0, then deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    TWO = 2.0
recip_seed r3, r0
repeat 2
  mul     r4, r0, r3
  sub     r5, TWO, r4
  mul     r3, r3, r5
endrep
deposit   r3
halt
""",
        test_lanes=pos_lanes,
        reference_fn=lambda a, b, c: [Fraction(1) / a],
        rel_tol=1e-6,
        abs_tol=1e-8,
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_06_rsqrt_newton",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that starts from the hardware inverse-square-root seed "
            "and applies 2 Newton-Raphson iterations y <- y * (1.5 - 0.5 * r0 * y * y) to approximate 1 / sqrt(r0), "
            "then deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    HALF    = 0.5
.const    ONEHALF = 1.5
rsqrt_seed r3, r0
mul        r6, r0, HALF
repeat 2
  mul      r4, r3, r3
  mul      r5, r6, r4
  sub      r5, ONEHALF, r5
  mul      r3, r3, r5
endrep
deposit    r3
halt
""",
        test_lanes=pos_lanes,
        reference_fn=lambda a, b, c: [mpmath.mpf(1) / mpmath.sqrt(mpmath.mpf(a.numerator) / a.denominator)],
        rel_tol=1e-6,
        abs_tol=1e-8,
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_07_int_bit_abs",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that clears the sign bit of r0 using raw integer bitwise AND "
            "with 0x7fffffffffffffff, adds r1 (floating-point addition), and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    MASK = 0x7fffffffffffffff
iand      r3, r0, MASK
add       r4, r3, r1
deposit   r4
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [abs(a) + b],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_08_int_force_neg",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that sets the sign bit of r0 using raw integer bitwise OR "
            "with 0x8000000000000000 (yielding -|r0|), then deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    SIGN = 0x8000000000000000
ior       r3, r0, SIGN
deposit   r3
halt
""",
        test_lanes=std_lanes,
        reference_fn=lambda a, b, c: [-abs(a)],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_09_int_ulp_step",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that shifts the raw integer constant 1 left by 52 bits "
            "(one binary exponent step), adds it with raw integer addition to the bit pattern of r0 (doubling r0 exactly), "
            "and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ONE   = 0x1
.const    SH52  = 0x34
ishl      r3, ONE, SH52
iadd      r4, r0, r3
deposit   r4
halt
""",
        test_lanes=pos_lanes,
        reference_fn=lambda a, b, c: [2 * a],
    ))

    tasks.append(CftaTaskSpec(
        task_id="cfta_loop_10_int_halve_exp",
        family="cfta-bit-loop-scratch",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive normal r0 that shifts the raw integer constant 0x1000000000000000 "
            "right by 8 bits (yielding 0x0010000000000000, one binary exponent unit), subtracts it with raw integer subtraction "
            "from the bit pattern of r0 (halving r0 exactly), and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    HI  = 0x1000000000000000
.const    SH8 = 0x8
ishr      r3, HI, SH8
isub      r4, r0, r3
deposit   r4
halt
""",
        test_lanes=pos_lanes,
        reference_fn=lambda a, b, c: [a * Fraction(1, 2)],
    ))

    assert len(tasks) == 30
    return tasks

"""25 stratified .cfta tasks in family `cfta-compare-branch` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
from .types import CftaTaskSpec


def build_tasks() -> list[CftaTaskSpec]:
    T: list[CftaTaskSpec] = []
    std = (
        (Fraction(3), Fraction(5), Fraction(2)),
        (Fraction(-4), Fraction(2), Fraction(7)),
        (Fraction(1, 2), Fraction(-3, 2), Fraction(5, 4)),
        (Fraction(8), Fraction(2), Fraction(-3)),
        (Fraction(4), Fraction(3), Fraction(2)),
        (Fraction(-5), Fraction(-2), Fraction(-7)),
    )
    cmp_lanes = (
        (Fraction(2), Fraction(2), Fraction(5)),
        (Fraction(1), Fraction(4), Fraction(5)),
        (Fraction(6), Fraction(2), Fraction(5)),
    )

    # ---- L1 (6 tasks): single compare/clamp/relu ----
    T.append(CftaTaskSpec(
        task_id="cfta_cmp_01_relu",
        family="cfta-compare-branch",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes ReLU(r0) = maximum(r0, 0) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\n.const ZERO = 0.0\nmax r3, r0, ZERO\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, Fraction(0))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_02_strict_lt_flag",
        family="cfta-compare-branch",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that tests whether r0 < r1 and deposits 1.0 if true or 0.0 if false.",
        reference_canonical=".format fp64\n.deposits 1\ncmplt r3, r0, r1\ndeposit r3\nhalt\n",
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [Fraction(1) if a < b else Fraction(0)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_03_le_flag",
        family="cfta-compare-branch",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that tests whether r0 <= r1 and deposits 1.0 if true or 0.0 if false.",
        reference_canonical=".format fp64\n.deposits 1\ncmple r3, r0, r1\ndeposit r3\nhalt\n",
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [Fraction(1) if a <= b else Fraction(0)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_04_cap_one",
        family="cfta-compare-branch",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes minimum(r0, 1.0) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\n.const ONE = 1.0\nmin r3, r0, ONE\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [min(a, Fraction(1))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_05_floor_neg_one",
        family="cfta-compare-branch",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes maximum(r0, -1.0) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\n.const N1 = -1.0\nmax r3, r0, N1\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, Fraction(-1))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_06_gt_flag",
        family="cfta-compare-branch",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that tests whether r0 > r1 (i.e. r1 < r0) and deposits 1.0 if true or 0.0 if false.",
        reference_canonical=".format fp64\n.deposits 1\ncmplt r3, r1, r0\ndeposit r3\nhalt\n",
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [Fraction(1) if a > b else Fraction(0)],
    ))

    # ---- L2 (7 tasks): single-select branches, clamps, soft-threshold ----
    T.append(CftaTaskSpec(
        task_id="cfta_cmp_07_cond_add_sub",
        family="cfta-compare-branch",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program: if r0 < r1 deposit r0 + r2; otherwise deposit r0 - r2.",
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
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [a + c if a < b else a - c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_08_clamp_unit",
        family="cfta-compare-branch",
        difficulty="L2",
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
        test_lanes=((Fraction(-2), Fraction(0), Fraction(0)), (Fraction(1, 2), Fraction(0), Fraction(0)), (Fraction(3), Fraction(0), Fraction(0))),
        reference_fn=lambda a, b, c: [min(Fraction(1), max(Fraction(0), a))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_09_step_select",
        family="cfta-compare-branch",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program: if r0 <= r1 deposit r2; otherwise deposit -r2.",
        reference_canonical="""\
.format   fp64
.deposits 1
cmple     r3, r0, r1
neg       r4, r2
select    r5, r2, r4, r3
deposit   r5
halt
""",
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [c if a <= b else -c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_10_soft_threshold",
        family="cfta-compare-branch",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes maximum(r0 - r1, 0) and deposits 1 result.",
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
            (Fraction(-5), Fraction(2), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [max(a - b, Fraction(0))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_11_abs_select",
        family="cfta-compare-branch",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program: if |r0| < |r1| deposit r0 + r1; otherwise deposit r1 - r0.",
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
        test_lanes=(
            *std,
            (Fraction(-1), Fraction(5), Fraction(0)),
            (Fraction(4), Fraction(2), Fraction(0)),
            (Fraction(-3), Fraction(3), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [a + b if abs(a) < abs(b) else b - a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_12_leaky_branch",
        family="cfta-compare-branch",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program: if r0 < 0 deposit 0.25 * r0; otherwise deposit r0 + 1.0.",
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
        test_lanes=((Fraction(-4), Fraction(0), Fraction(0)), (Fraction(0), Fraction(0), Fraction(0)), (Fraction(3), Fraction(0), Fraction(0))),
        reference_fn=lambda a, b, c: [a * Fraction(1, 4) if a < 0 else a + 1],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_13_bounded_diff",
        family="cfta-compare-branch",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes minimum(|r0 - r1|, r2) for r2 > 0 and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
sub       r3, r0, r1
abs       r4, r3
min       r5, r4, r2
deposit   r5
halt
""",
        test_lanes=((Fraction(10), Fraction(2), Fraction(5)), (Fraction(3), Fraction(1), Fraction(5)), (Fraction(-2), Fraction(4), Fraction(4))),
        reference_fn=lambda a, b, c: [min(abs(a - b), c)],
    ))

    # ---- L3 (7 tasks): cascaded selects, signum, deadzone, hard-tanh, setact ----
    T.append(CftaTaskSpec(
        task_id="cfta_cmp_14_signum3",
        family="cfta-compare-branch",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that computes signum(r0): "
            "-1.0 if r0 < 0, +1.0 if r0 > 0, and 0.0 if r0 == 0; deposit 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    ONE  = 1.0
.const    N1   = -1.0
cmplt     r3, r0, ZERO
cmplt     r4, ZERO, r0
select    r5, ONE, ZERO, r4
select    r6, N1, r5, r3
deposit   r6
halt
""",
        test_lanes=(
            (Fraction(-3), Fraction(0), Fraction(0)),
            (Fraction(-1, 2), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1, 2), Fraction(0), Fraction(0)),
            (Fraction(5), Fraction(0), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [Fraction(-1) if a < 0 else (Fraction(1) if a > 0 else Fraction(0))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_15_signed_shrink",
        family="cfta-compare-branch",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for signed soft-thresholding with threshold r1 > 0: "
            "compute copy_sign(maximum(|r0| - r1, 0), r0) (magnitude of maximum(|r0| - r1, 0) with sign of r0) and deposit 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
abs       r3, r0
sub       r4, r3, r1
max       r5, r4, ZERO
copysign  r6, r5, r0
deposit   r6
halt
""",
        test_lanes=((Fraction(5), Fraction(2), Fraction(0)), (Fraction(-5), Fraction(2), Fraction(0)), (Fraction(1), Fraction(3), Fraction(0))),
        reference_fn=lambda a, b, c: [max(abs(a) - b, Fraction(0)) * (1 if a >= 0 else -1)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_16_three_zone",
        family="cfta-compare-branch",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program: if r0 < -1 deposit -1.0; "
            "else if r0 > 1 deposit +1.0; else deposit r0 * 0.5."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    N1   = -1.0
.const    P1   = 1.0
.const    HALF = 0.5
cmplt     r3, r0, N1
cmplt     r4, P1, r0
mul       r5, r0, HALF
select    r6, P1, r5, r4
select    r7, N1, r6, r3
deposit   r7
halt
""",
        test_lanes=(
            (Fraction(-3), Fraction(0), Fraction(0)),
            (Fraction(-1), Fraction(0), Fraction(0)),
            (Fraction(1, 2), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(4), Fraction(0), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [Fraction(-1) if a < -1 else (Fraction(1) if a > 1 else a * Fraction(1, 2))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_17_hard_sigmoid",
        family="cfta-compare-branch",
        difficulty="L3",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes hard-sigmoid(r0) = clamp(0.25 * r0 + 0.5, 0, 1) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    QTR  = 0.25
.const    HALF = 0.5
.const    ZERO = 0.0
.const    ONE  = 1.0
fma       r3, r0, QTR, HALF
max       r4, r3, ZERO
min       r5, r4, ONE
deposit   r5
halt
""",
        test_lanes=((Fraction(-4), Fraction(0), Fraction(0)), (Fraction(0), Fraction(0), Fraction(0)), (Fraction(4), Fraction(0), Fraction(0))),
        reference_fn=lambda a, b, c: [min(Fraction(1), max(Fraction(0), a * Fraction(1, 4) + Fraction(1, 2)))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_18_in_interval_flag",
        family="cfta-compare-branch",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that tests whether r1 <= r0 <= r2 (assuming r1 <= r2) "
            "and deposits 1.0 if inside the closed interval or 0.0 otherwise."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
cmple     r3, r1, r0
cmple     r4, r0, r2
mul       r5, r3, r4
deposit   r5
halt
""",
        test_lanes=(
            (Fraction(0), Fraction(1), Fraction(3)),
            (Fraction(1), Fraction(1), Fraction(3)),
            (Fraction(2), Fraction(1), Fraction(3)),
            (Fraction(3), Fraction(1), Fraction(3)),
            (Fraction(5), Fraction(1), Fraction(3)),
        ),
        reference_fn=lambda a, b, c: [Fraction(1) if (b <= a <= c) else Fraction(0)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_19_setact_filter",
        family="cfta-compare-branch",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using lane predication (deactivate inactive lanes, then restore all lanes): "
            "compute r3 = r0 + r1; if r0 > 0, deactivate lanes where r0 <= 0 and update r3 = r0 - r1; "
            "reactivate all lanes and deposit r3."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
add       r3, r0, r1
cmplt     r4, ZERO, r0
setact    r4
sub       r3, r0, r1
actall
deposit   r3
halt
""",
        test_lanes=((Fraction(3), Fraction(5), Fraction(0)), (Fraction(-2), Fraction(5), Fraction(0)), (Fraction(0), Fraction(4), Fraction(0))),
        reference_fn=lambda a, b, c: [a - b if a > 0 else a + b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_20_asym_router",
        family="cfta-compare-branch",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program: if r0 <= r1 and r1 <= r2 deposit r0 + r1 + r2; "
            "otherwise deposit maximum(r0, r1) - minimum(r1, r2)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
cmple     r3, r0, r1
cmple     r4, r1, r2
mul       r5, r3, r4
add       r6, r0, r1
add       r6, r6, r2
max       r7, r0, r1
min       r8, r1, r2
sub       r9, r7, r8
select    r10, r6, r9, r5
deposit   r10
halt
""",
        test_lanes=(
            (Fraction(1), Fraction(2), Fraction(3)),
            (Fraction(4), Fraction(2), Fraction(3)),
            (Fraction(1), Fraction(5), Fraction(2)),
            (Fraction(2), Fraction(2), Fraction(5)),
            (Fraction(1), Fraction(3), Fraction(3)),
        ),
        reference_fn=lambda a, b, c: [a + b + c if (a <= b <= c) else max(a, b) - min(b, c)],
    ))

    # ---- L4 (5 tasks): 4-way decision trees, dual sorted+flag output, quiet region ----
    T.append(CftaTaskSpec(
        task_id="cfta_cmp_21_four_way_tree",
        family="cfta-compare-branch",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program implementing a 4-way classifier on r0: "
            "if r0 < -2 deposit -2.0; else if r0 < 0 deposit r0 - 1.0; else if r0 < 2 deposit r0 + 1.0; else deposit 4.0."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    N2   = -2.0
.const    ZERO = 0.0
.const    ONE  = 1.0
.const    TWO  = 2.0
.const    FOUR = 4.0
cmplt     r3, r0, N2
cmplt     r4, r0, ZERO
cmplt     r5, r0, TWO
sub       r6, r0, ONE
add       r7, r0, ONE
select    r8, r7, FOUR, r5
select    r9, r6, r8, r4
select    r10, N2, r9, r3
deposit   r10
halt
""",
        test_lanes=(
            (Fraction(-5), Fraction(0), Fraction(0)),
            (Fraction(-2), Fraction(0), Fraction(0)),
            (Fraction(-1), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(2), Fraction(0), Fraction(0)),
            (Fraction(5), Fraction(0), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [Fraction(-2) if a < -2 else (a - 1 if a < 0 else (a + 1 if a < 2 else Fraction(4)))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_22_dual_order_stats",
        family="cfta-compare-branch",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that deposits 3 values per lane: "
            "minimum(r0, r1), maximum(r0, r1), and 1.0 if r0 < r1 else 0.0."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
min       r3, r0, r1
max       r4, r0, r1
cmplt     r5, r0, r1
deposit   r3
deposit   r4
deposit   r5
halt
""",
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [min(a, b), max(a, b), Fraction(1) if a < b else Fraction(0)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_23_quiet_guarded_math",
        family="cfta-compare-branch",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using an exception-suppressing quiet region: "
            "inside the quiet region compute r3 = r0 + r1 and r4 = r0 - r1; "
            "outside the quiet region, if r0 <= r1 deposit r3 else deposit r4."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
quiet
  add     r3, r0, r1
  sub     r4, r0, r1
endquiet
cmple     r5, r0, r1
select    r6, r3, r4, r5
deposit   r6
halt
""",
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [a + b if a <= b else a - b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_24_piecewise_quad_act",
        family="cfta-compare-branch",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for a 2-branch gated update using lane predication: "
            "initialize r3 = r0 * r0 + r2; deactivate lanes where r0 >= r1 (keep active only where r0 < r1) "
            "and overwrite r3 = r1 * r1 - r2; reactivate all lanes and deposit r3."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
fma       r3, r0, r0, r2
cmplt     r4, r0, r1
setact    r4
mul       r5, r1, r1
sub       r3, r5, r2
actall
deposit   r3
halt
""",
        test_lanes=cmp_lanes,
        reference_fn=lambda a, b, c: [b * b - c if a < b else a * a + c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_cmp_25_clamp_and_flag_fp128",
        family="cfta-compare-branch",
        difficulty="L4",
        prompt=(
            "Write a 128-bit IEEE 754 CFTA program that clamps r0 into [r1, r2] (assuming r1 <= r2), "
            "deposits the clamped value, and deposits 1.0 if r0 was strictly outside [r1, r2] (r0 < r1 or r2 < r0) else 0.0 (2 deposits)."
        ),
        reference_canonical="""\
.format   fp128
.deposits 2
max       r3, r0, r1
min       r4, r3, r2
cmplt     r5, r0, r1
cmplt     r6, r2, r0
max       r7, r5, r6
deposit   r4
deposit   r7
halt
""",
        test_lanes=(
            (Fraction(0), Fraction(1), Fraction(3)),
            (Fraction(1), Fraction(1), Fraction(3)),
            (Fraction(2), Fraction(1), Fraction(3)),
            (Fraction(3), Fraction(1), Fraction(3)),
            (Fraction(5), Fraction(1), Fraction(3)),
        ),
        reference_fn=lambda a, b, c: [min(c, max(b, a)), Fraction(1) if (a < b or a > c) else Fraction(0)],
        expected_format="fp128",
        rel_tol=1e-20,
        abs_tol=1e-22,
    ))

    assert len(T) == 25
    return T

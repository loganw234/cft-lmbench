"""25 stratified .cfta tasks in family `cfta-arith-minmax` (L1:6, L2:7, L3:7, L4:5)."""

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

    # ---- L1 (6 tasks): 1-2 instruction float ALU kernels ----
    T.append(CftaTaskSpec(
        task_id="cfta_arith_01_sum_ac",
        family="cfta-arith-minmax",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes r0 + r2 and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nadd r3, r0, r2\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a + c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_02_diff_ac",
        family="cfta-arith-minmax",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes r0 - r2 and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nsub r3, r0, r2\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a - c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_03_abs_a",
        family="cfta-arith-minmax",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes |r0| (absolute value of r0) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nabs r3, r0\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_04_neg_b",
        family="cfta-arith-minmax",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes -r1 (negation of r1) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nneg r3, r1\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [-b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_05_min_ab",
        family="cfta-arith-minmax",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes minimum(r0, r1) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nmin r3, r0, r1\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [min(a, b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_06_max_ab",
        family="cfta-arith-minmax",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes maximum(r0, r1) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nmax r3, r0, r1\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, b)],
    ))

    # ---- L2 (7 tasks): 3-5 instruction float expressions ----
    T.append(CftaTaskSpec(
        task_id="cfta_arith_07_l1_diff",
        family="cfta-arith-minmax",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes |r0 - r1| and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nsub r3, r0, r1\nabs r4, r3\ndeposit r4\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a - b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_08_neg_sum",
        family="cfta-arith-minmax",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes -(r0 + r1) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nadd r3, r0, r1\nneg r4, r3\ndeposit r4\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [-(a + b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_09_range_span",
        family="cfta-arith-minmax",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes maximum(r0, r1) - minimum(r0, r1) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nmax r3, r0, r1\nmin r4, r0, r1\nsub r5, r3, r4\ndeposit r5\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, b) - min(a, b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_10_midpoint",
        family="cfta-arith-minmax",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes (r0 + r1) * 0.5 and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\n.const HALF = 0.5\nadd r3, r0, r1\nmul r4, r3, HALF\ndeposit r4\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [(a + b) * Fraction(1, 2)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_11_abs_minus_abs",
        family="cfta-arith-minmax",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes |r0| - |r1| and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nabs r3, r0\nabs r4, r1\nsub r5, r3, r4\ndeposit r5\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a) - abs(b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_12_minnum_maxnum_pair",
        family="cfta-arith-minmax",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that deposits 2 values per lane: "
            "first the IEEE number-preferring minimum of r0 and r1, then the IEEE number-preferring maximum of r0 and r1."
        ),
        reference_canonical=".format fp64\n.deposits 2\nminnum r3, r0, r1\nmaxnum r4, r0, r1\ndeposit r3\ndeposit r4\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [min(a, b), max(a, b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_13_max3",
        family="cfta-arith-minmax",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes maximum(r0, r1, r2) and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nmax r3, r0, r1\nmax r4, r3, r2\ndeposit r4\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, b, c)],
    ))

    # ---- L3 (7 tasks): multi-stage expressions, polynomials, directed rounding ----
    T.append(CftaTaskSpec(
        task_id="cfta_arith_14_min3_plus_max3",
        family="cfta-arith-minmax",
        difficulty="L3",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes 2 * maximum(r0, r1, r2) - minimum(r0, r1, r2) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    TWO = 2.0
max       r3, r0, r1
max       r3, r3, r2
min       r4, r0, r1
min       r4, r4, r2
mul       r5, r3, TWO
sub       r6, r5, r4
deposit   r6
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [2 * max(a, b, c) - min(a, b, c)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_15_l1_norm3",
        family="cfta-arith-minmax",
        difficulty="L3",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes the 3D L1 norm |r0| + |r1| + |r2| and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
abs       r3, r0
abs       r4, r1
abs       r5, r2
add       r6, r3, r4
add       r7, r6, r5
deposit   r7
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a) + abs(b) + abs(c)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_16_linf_norm3",
        family="cfta-arith-minmax",
        difficulty="L3",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes the 3D L-infinity norm maximum(|r0|, |r1|, |r2|) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
abs       r3, r0
abs       r4, r1
abs       r5, r2
max       r6, r3, r4
max       r7, r6, r5
deposit   r7
halt
""",
        test_lanes=(
            *std,
            (Fraction(-9), Fraction(2), Fraction(3)),
            (Fraction(2), Fraction(-9), Fraction(3)),
            (Fraction(2), Fraction(3), Fraction(-9)),
        ),
        reference_fn=lambda a, b, c: [max(abs(a), abs(b), abs(c))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_17_directed_bounds_add",
        family="cfta-arith-minmax",
        difficulty="L3",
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
        reference_fn=lambda a, b, c: [a + b, a + b],
        expected_format="fp32",
        rel_tol=1e-5,
        abs_tol=1e-6,
        exact_bit_match=True,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_18_asymmetric_prod",
        family="cfta-arith-minmax",
        difficulty="L3",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes (r0 + r1) * (r0 - r2) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
add       r3, r0, r1
sub       r4, r0, r2
mul       r5, r3, r4
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [(a + b) * (a - c)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_19_affine_lerp",
        family="cfta-arith-minmax",
        difficulty="L3",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes linear interpolation r0 + r2 * (r1 - r0) and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
sub       r3, r1, r0
fma       r4, r2, r3, r0
deposit   r4
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a + c * (b - a)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_20_chebyshev_t3",
        family="cfta-arith-minmax",
        difficulty="L3",
        prompt="Write a 64-bit IEEE 754 CFTA program that computes the Chebyshev polynomial T_3(r0) = 4 * r0^3 - 3 * r0 and deposits 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    FOUR  = 4.0
.const    THREE = 3.0
mul       r3, r0, r0
mul       r4, r3, r0
mul       r5, r4, FOUR
mul       r6, r0, THREE
sub       r7, r5, r6
deposit   r7
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [4 * a ** 3 - 3 * a],
    ))

    # ---- L4 (5 tasks): fp128/fp256, multi-deposit intervals, TwoSum/EFT ----
    T.append(CftaTaskSpec(
        task_id="cfta_arith_21_interval_add_sub",
        family="cfta-arith-minmax",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that deposits 4 values per lane: "
            "(r0 + r1) rounded toward -inf, (r0 + r1) rounded toward +inf, "
            "(r0 - r1) rounded toward -inf, and (r0 - r1) rounded toward +inf."
        ),
        reference_canonical="""\
.format   fp64
.deposits 4
add.rdn   r3, r0, r1
add.rup   r4, r0, r1
sub.rdn   r5, r0, r1
sub.rup   r6, r0, r1
deposit   r3
deposit   r4
deposit   r5
deposit   r6
halt
""",
        test_lanes=((Fraction(1), Fraction(1, 3), Fraction(0)), (Fraction(7), Fraction(1, 9), Fraction(0))),
        reference_fn=lambda a, b, c: [a + b, a + b, a - b, a - b],
        rel_tol=1e-12,
        abs_tol=1e-12,
        exact_bit_match=True,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_22_twosum_eft",
        family="cfta-arith-minmax",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program implementing Knuth's TwoSum error-free transformation on (r0, r1): "
            "s = r0 + r1; v = s - r0; e = (r0 - (s - v)) + (r1 - v); deposit s then e (2 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
add       r3, r0, r1
sub       r4, r3, r0
sub       r5, r3, r4
sub       r6, r0, r5
sub       r7, r1, r4
add       r8, r6, r7
deposit   r3
deposit   r8
halt
""",
        test_lanes=(
            (Fraction(1), Fraction(1, 1 << 53), Fraction(0)),
            (Fraction(1_000_000), Fraction(1, 3), Fraction(0)),
            (Fraction(1, 3), Fraction(1_000_000), Fraction(0)),
            (Fraction((1 << 52) + 1), Fraction(1, 2), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: (
            lambda fa, fb: (
                lambda s: [s, (fa + fb) - s]
            )(Fraction(float(fa + fb)))
        )(Fraction(float(a)), Fraction(float(b))),
        rel_tol=0.0,
        abs_tol=0.0,
        exact_bit_match=True,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_23_fp128_poly_span",
        family="cfta-arith-minmax",
        difficulty="L4",
        prompt=(
            "Write a 128-bit IEEE 754 CFTA program that deposits 2 values per lane: "
            "(r0 + r1)^2 - (r1 - r2)^2, and maximum(|r0|, |r1|) - minimum(|r0|, |r2|)."
        ),
        reference_canonical="""\
.format   fp128
.deposits 2
add       r3, r0, r1
mul       r3, r3, r3
sub       r4, r1, r2
mul       r4, r4, r4
sub       r5, r3, r4
abs       r6, r0
abs       r7, r1
abs       r8, r2
max       r9, r6, r7
min       r10, r6, r8
sub       r11, r9, r10
deposit   r5
deposit   r11
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [(a + b) ** 2 - (b - c) ** 2, max(abs(a), abs(b)) - min(abs(a), abs(c))],
        expected_format="fp128",
        rel_tol=1e-20,
        abs_tol=1e-22,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_24_fp256_sum_diff_norm",
        family="cfta-arith-minmax",
        difficulty="L4",
        prompt=(
            "Write a 256-bit IEEE 754 CFTA program that deposits 3 values per lane: "
            "r0 + r1 + r2, (r0 - r1) - r2, and |r0| + |r1| + |r2|."
        ),
        reference_canonical="""\
.format   fp256
.deposits 3
add       r3, r0, r1
add       r3, r3, r2
sub       r4, r0, r1
sub       r4, r4, r2
abs       r5, r0
abs       r6, r1
abs       r7, r2
add       r8, r5, r6
add       r8, r8, r7
deposit   r3
deposit   r4
deposit   r8
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a + b + c, a - b - c, abs(a) + abs(b) + abs(c)],
        expected_format="fp256",
        rel_tol=1e-30,
        abs_tol=1e-32,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_arith_25_discriminant_pair",
        family="cfta-arith-minmax",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that deposits 2 values per lane: "
            "the quadratic discriminant r1^2 - 4 * r0 * r2, and maximum(0, r1^2 - 4 * r0 * r2)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
.const    FOUR = 4.0
.const    ZERO = 0.0
mul       r3, r1, r1
mul       r4, r0, r2
mul       r5, r4, FOUR
sub       r6, r3, r5
max       r7, ZERO, r6
deposit   r6
deposit   r7
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [b * b - 4 * a * c, max(Fraction(0), b * b - 4 * a * c)],
    ))

    assert len(T) == 25
    return T

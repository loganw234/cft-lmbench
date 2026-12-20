"""25 stratified .cfta tasks in family `cfta-bits-seeds-numerical` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
import mpmath
from .types import CftaTaskSpec, to_mpf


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
    pos = (
        (Fraction(4), Fraction(2), Fraction(1)),
        (Fraction(9), Fraction(3), Fraction(2)),
        (Fraction(1, 4), Fraction(5), Fraction(3)),
        (Fraction(5), Fraction(7), Fraction(3)),
        (Fraction(17, 13), Fraction(19, 11), Fraction(23, 17)),
        (Fraction(31, 19), Fraction(29, 23), Fraction(37, 29)),
    )

    # ---- L1 (6 tasks): raw integer bit operations ----
    T.append(CftaTaskSpec(
        task_id="cfta_num_01_bit_abs_add",
        family="cfta-bits-seeds-numerical",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that clears the sign bit of r0 via raw integer bitwise AND "
            "with 0x7fffffffffffffff, adds r1 (floating-point addition), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\n.const MASK = 0x7fffffffffffffff\niand r3, r0, MASK\nadd r4, r3, r1\ndeposit r4\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a) + b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_02_bit_force_neg",
        family="cfta-bits-seeds-numerical",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that forces the sign bit of r0 to 1 via raw integer bitwise OR "
            "with 0x8000000000000000 (yielding -|r0|), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\n.const SIGN = 0x8000000000000000\nior r3, r0, SIGN\ndeposit r3\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [-abs(a)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_03_bit_double_exp",
        family="cfta-bits-seeds-numerical",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive normal r0 that shifts 0x1 left by 52 bits (0x34), "
            "adds it via raw integer addition to r0's bit pattern (doubling r0 exactly), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\n.const ONE = 0x1\n.const SH52 = 0x34\nishl r3, ONE, SH52\niadd r4, r0, r3\ndeposit r4\nhalt\n",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [2 * a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_04_bit_halve_exp",
        family="cfta-bits-seeds-numerical",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive normal r0 that shifts 0x1000000000000000 right by 8 bits (0x8) "
            "(yielding 0x0010000000000000), subtracts it via raw integer subtraction from r0 (halving r0), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\n.const HI = 0x1000000000000000\n.const SH8 = 0x8\nishr r3, HI, SH8\nisub r4, r0, r3\ndeposit r4\nhalt\n",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [a * Fraction(1, 2)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_05_bit_quad_exp",
        family="cfta-bits-seeds-numerical",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive normal r0 that shifts 0x2 left by 52 bits (0x34), "
            "adds it via raw integer addition to r0 (multiplying r0 by 4 exactly), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\n.const TWO = 0x2\n.const SH52 = 0x34\nishl r3, TWO, SH52\niadd r4, r0, r3\ndeposit r4\nhalt\n",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [4 * a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_06_bit_quarter_exp",
        family="cfta-bits-seeds-numerical",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive normal r0 that shifts 0x2000000000000000 right by 8 bits (0x8) "
            "(yielding 2 exponent units), subtracts it via raw integer subtraction from r0 (dividing r0 by 4), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\n.const HI = 0x2000000000000000\n.const SH8 = 0x8\nishr r3, HI, SH8\nisub r4, r0, r3\ndeposit r4\nhalt\n",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [a * Fraction(1, 4)],
    ))

    # ---- L2 (7 tasks): recip_seed, rsqrt_seed, 1-2 Newton refinements, division, sqrt ----
    T.append(CftaTaskSpec(
        task_id="cfta_num_07_recip_nr2",
        family="cfta-bits-seeds-numerical",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that starts from the hardware reciprocal seed "
            "and runs 2 Newton-Raphson iterations y <- y * (2 - r0 * y) to approximate 1 / r0, then deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     TWO = 2.0
recip_seed r3, r0
repeat 2
  mul      r4, r0, r3
  sub      r5, TWO, r4
  mul      r3, r3, r5
endrep
deposit    r3
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [Fraction(1) / a],
        rel_tol=1e-9,
        abs_tol=1e-11,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_08_rsqrt_nr2",
        family="cfta-bits-seeds-numerical",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that starts from the hardware inverse-square-root seed "
            "and runs 2 Newton-Raphson iterations y <- y * (1.5 - 0.5 * r0 * y * y) to approximate 1 / sqrt(r0), then deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     HALF    = 0.5
.const     ONEHALF = 1.5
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
        test_lanes=pos,
        reference_fn=lambda a, b, c: [mpmath.mpf(1) / mpmath.sqrt(to_mpf(a))],
        rel_tol=1e-9,
        abs_tol=1e-11,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_09_sqrt_via_rsqrt",
        family="cfta-bits-seeds-numerical",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that computes square_root(r0) = r0 * (1 / square_root(r0)) "
            "using the hardware inverse-square-root seed with 2 Newton iterations, and deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     HALF    = 0.5
.const     ONEHALF = 1.5
rsqrt_seed r3, r0
mul        r6, r0, HALF
repeat 2
  mul      r4, r3, r3
  mul      r5, r6, r4
  sub      r5, ONEHALF, r5
  mul      r3, r3, r5
endrep
mul        r7, r0, r3
deposit    r7
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [mpmath.sqrt(to_mpf(a))],
        rel_tol=1e-9,
        abs_tol=1e-11,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_10_div_via_recip",
        family="cfta-bits-seeds-numerical",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r1 that computes r0 / r1 using the hardware reciprocal seed on r1 "
            "with 2 Newton iterations followed by multiplication by r0, and deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     TWO = 2.0
recip_seed r3, r1
repeat 2
  mul      r4, r1, r3
  sub      r5, TWO, r4
  mul      r3, r3, r5
endrep
mul        r6, r0, r3
deposit    r6
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [a / b],
        rel_tol=1e-9,
        abs_tol=1e-11,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_11_bit_copysign_manual",
        family="cfta-bits-seeds-numerical",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that constructs copy_sign(r0, r1) using ONLY raw integer bitwise ops "
            "(bitwise-AND r0 with 0x7fffffffffffffff, bitwise-AND r1 with 0x8000000000000000, bitwise-OR them), then deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    MAG  = 0x7fffffffffffffff
.const    SIGN = 0x8000000000000000
iand      r3, r0, MAG
iand      r4, r1, SIGN
ior       r5, r3, r4
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a) if b >= 0 else -abs(a)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_12_recip_fp32_nr2",
        family="cfta-bits-seeds-numerical",
        difficulty="L2",
        prompt=(
            "Write a 32-bit IEEE 754 CFTA program for positive r0 that computes 1 / r0 using hardware reciprocal seed "
            "and 2 Newton-Raphson iterations, then deposits 1 result."
        ),
        reference_canonical="""\
.format    fp32
.deposits  1
.const     TWO = 2.0
recip_seed r3, r0
repeat 2
  mul      r4, r0, r3
  sub      r5, TWO, r4
  mul      r3, r3, r5
endrep
deposit    r3
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [Fraction(1) / a],
        expected_format="fp32",
        rel_tol=5e-7,
        abs_tol=1e-7,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_13_rsqrt_fp32_nr2",
        family="cfta-bits-seeds-numerical",
        difficulty="L2",
        prompt=(
            "Write a 32-bit IEEE 754 CFTA program for positive r0 that computes 1 / sqrt(r0) using the hardware inverse-square-root seed "
            "and 2 Newton-Raphson iterations, then deposits 1 result."
        ),
        reference_canonical="""\
.format    fp32
.deposits  1
.const     HALF    = 0.5
.const     ONEHALF = 1.5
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
        test_lanes=pos,
        reference_fn=lambda a, b, c: [mpmath.mpf(1) / mpmath.sqrt(to_mpf(a))],
        expected_format="fp32",
        rel_tol=5e-7,
        abs_tol=1e-7,
    ))

    # ---- L3 (7 tasks): 3-step full-precision Newton, Halley, dual seeds, bit-scale + arith ----
    T.append(CftaTaskSpec(
        task_id="cfta_num_14_recip_nr3_full",
        family="cfta-bits-seeds-numerical",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that computes 1 / r0 to full 64-bit accuracy (~1e-14) "
            "using hardware reciprocal seed and 3 Newton-Raphson iterations, then deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     TWO = 2.0
recip_seed r3, r0
repeat 3
  mul      r4, r0, r3
  sub      r5, TWO, r4
  mul      r3, r3, r5
endrep
deposit    r3
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [Fraction(1) / a],
        rel_tol=1e-14,
        abs_tol=1e-15,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_15_rsqrt_nr3_full",
        family="cfta-bits-seeds-numerical",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that computes 1 / sqrt(r0) to full 64-bit accuracy (~1e-14) "
            "using the hardware inverse-square-root seed and 3 Newton-Raphson iterations, then deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     HALF    = 0.5
.const     ONEHALF = 1.5
rsqrt_seed r3, r0
mul        r6, r0, HALF
repeat 3
  mul      r4, r3, r3
  mul      r5, r6, r4
  sub      r5, ONEHALF, r5
  mul      r3, r3, r5
endrep
deposit    r3
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [mpmath.mpf(1) / mpmath.sqrt(to_mpf(a))],
        rel_tol=1e-14,
        abs_tol=1e-15,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_16_halley_recip",
        family="cfta-bits-seeds-numerical",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that refines 1 / r0 via 2 cubic-convergence iterations "
            "from the hardware reciprocal seed: e = 1 - r0 * y, y <- y * (1 + e + e * e); deposit 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     ONE = 1.0
recip_seed r3, r0
repeat 2
  mul      r4, r0, r3
  sub      r5, ONE, r4
  fma      r6, r5, r5, r5
  add      r6, r6, ONE
  mul      r3, r3, r6
endrep
deposit    r3
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [Fraction(1) / a],
        rel_tol=1e-14,
        abs_tol=1e-15,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_17_joint_recip_rsqrt",
        family="cfta-bits-seeds-numerical",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive r0 that computes both 1 / r0 and 1 / sqrt(r0) "
            "via 2 Newton iterations from their respective hardware seeds and deposits both (2 deposits)."
        ),
        reference_canonical="""\
.format    fp64
.deposits  2
.const     TWO     = 2.0
.const     HALF    = 0.5
.const     ONEHALF = 1.5
recip_seed r3, r0
repeat 2
  mul      r4, r0, r3
  sub      r5, TWO, r4
  mul      r3, r3, r5
endrep
rsqrt_seed r6, r0
mul        r7, r0, HALF
repeat 2
  mul      r4, r6, r6
  mul      r5, r7, r4
  sub      r5, ONEHALF, r5
  mul      r6, r6, r5
endrep
deposit    r3
deposit    r6
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [Fraction(1) / a, mpmath.mpf(1) / mpmath.sqrt(to_mpf(a))],
        rel_tol=1e-9,
        abs_tol=1e-11,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_18_harmonic_mean",
        family="cfta-bits-seeds-numerical",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive (r0, r1) that computes the harmonic mean "
            "2 * r0 * r1 / (r0 + r1) using hardware reciprocal seed + 3 Newton iterations, and deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     TWO = 2.0
add        r3, r0, r1
recip_seed r4, r3
repeat 3
  mul      r5, r3, r4
  sub      r6, TWO, r5
  mul      r4, r4, r6
endrep
mul        r7, r0, r1
mul        r7, r7, TWO
mul        r8, r7, r4
deposit    r8
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [2 * a * b / (a + b)],
        rel_tol=1e-14,
        abs_tol=1e-14,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_19_hypot2d_via_rsqrt",
        family="cfta-bits-seeds-numerical",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for non-zero (r0, r1) that computes sqrt(r0^2 + r1^2) "
            "via the hardware inverse-square-root seed + 3 Newton iterations multiplied by (r0^2 + r1^2), and deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     HALF    = 0.5
.const     ONEHALF = 1.5
mul        r3, r0, r0
fma        r3, r1, r1, r3
rsqrt_seed r4, r3
mul        r5, r3, HALF
repeat 3
  mul      r6, r4, r4
  mul      r7, r5, r6
  sub      r7, ONEHALF, r7
  mul      r4, r4, r7
endrep
mul        r8, r3, r4
deposit    r8
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [mpmath.sqrt(to_mpf(a) ** 2 + to_mpf(b) ** 2)],
        rel_tol=1e-14,
        abs_tol=1e-14,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_20_bit_scale_diff",
        family="cfta-bits-seeds-numerical",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive normal (r0, r1) that doubles r0 via raw integer exponent addition "
            "(logical left shift 0x1 by 52 bits (0x34) then raw integer addition), halves r1 via raw integer exponent subtraction (logical right shift 0x1000000000000000 by 8 bits (0x8) then raw integer subtraction), "
            "and deposits (2 * r0) - (0.5 * r1)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ONE  = 0x1
.const    SH52 = 0x34
.const    HI   = 0x1000000000000000
.const    SH8  = 0x8
ishl      r3, ONE, SH52
iadd      r4, r0, r3
ishr      r5, HI, SH8
isub      r6, r1, r5
sub       r7, r4, r6
deposit   r7
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [2 * a - b * Fraction(1, 2)],
    ))

    # ---- L4 (5 tasks): 2D vector normalize, quadratic root, geometric mean, compensated Kahan, 3D inv-norm ----
    T.append(CftaTaskSpec(
        task_id="cfta_num_21_normalize_vec2",
        family="cfta-bits-seeds-numerical",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for non-zero (r0, r1) that normalizes the 2D vector (r0, r1) to unit length "
            "(r0 / sqrt(r0^2 + r1^2), r1 / sqrt(r0^2 + r1^2)) using the hardware inverse-square-root seed + 3 Newton iterations, "
            "and deposits both normalized components (2 deposits)."
        ),
        reference_canonical="""\
.format    fp64
.deposits  2
.const     HALF    = 0.5
.const     ONEHALF = 1.5
mul        r3, r0, r0
fma        r3, r1, r1, r3
rsqrt_seed r4, r3
mul        r5, r3, HALF
repeat 3
  mul      r6, r4, r4
  mul      r7, r5, r6
  sub      r7, ONEHALF, r7
  mul      r4, r4, r7
endrep
mul        r8, r0, r4
mul        r9, r1, r4
deposit    r8
deposit    r9
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: (lambda inv: [to_mpf(a) * inv, to_mpf(b) * inv])(mpmath.mpf(1) / mpmath.sqrt(to_mpf(a) ** 2 + to_mpf(b) ** 2)),
        rel_tol=1e-14,
        abs_tol=1e-14,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_22_quadratic_pos_root",
        family="cfta-bits-seeds-numerical",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program solving a * x^2 + b * x - c = 0 with positive (a, b, c) = (r0, r1, r2) "
            "for the positive root (-b + sqrt(b^2 + 4*a*c)) / (2*a) using the hardware inverse-square-root seed and hardware reciprocal seed with 3 Newton iterations each; "
            "deposit 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     TWO     = 2.0
.const     FOUR    = 4.0
.const     HALF    = 0.5
.const     ONEHALF = 1.5
mul        r3, r0, r2
mul        r3, r3, FOUR
fma        r3, r1, r1, r3
rsqrt_seed r4, r3
mul        r5, r3, HALF
repeat 3
  mul      r6, r4, r4
  mul      r7, r5, r6
  sub      r7, ONEHALF, r7
  mul      r4, r4, r7
endrep
mul        r8, r3, r4
sub        r9, r8, r1
mul        r10, r0, TWO
recip_seed r11, r10
repeat 3
  mul      r6, r10, r11
  sub      r7, TWO, r6
  mul      r11, r11, r7
endrep
mul        r12, r9, r11
deposit    r12
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [(-to_mpf(b) + mpmath.sqrt(to_mpf(b) ** 2 + 4 * to_mpf(a) * to_mpf(c))) / (2 * to_mpf(a))],
        rel_tol=1e-14,
        abs_tol=1e-14,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_23_geom_arith_gap",
        family="cfta-bits-seeds-numerical",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for positive (r0, r1) that computes the AM-GM gap "
            "0.5 * (r0 + r1) - sqrt(r0 * r1) using the hardware inverse-square-root seed + 3 Newton iterations, and deposits 1 result."
        ),
        reference_canonical="""\
.format    fp64
.deposits  1
.const     HALF    = 0.5
.const     ONEHALF = 1.5
add        r3, r0, r1
mul        r3, r3, HALF
mul        r4, r0, r1
rsqrt_seed r5, r4
mul        r6, r4, HALF
repeat 3
  mul      r7, r5, r5
  mul      r8, r6, r7
  sub      r8, ONEHALF, r8
  mul      r5, r5, r8
endrep
mul        r9, r4, r5
sub        r10, r3, r9
deposit    r10
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: [(to_mpf(a) + to_mpf(b)) / 2 - mpmath.sqrt(to_mpf(a) * to_mpf(b))],
        rel_tol=1e-14,
        abs_tol=1e-14,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_24_kahan_augadd_loop",
        family="cfta-bits-seeds-numerical",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that initializes s = r0 + r2 and performs a 4-iteration compensated accumulation of r1 onto s "
            "using the hardware augmented-addition sum and rounding-error instructions (s_new = augmented_sum(s, r1), err = augmented_error(s, r1), c <- c + err) and finally deposits s + c (= r0 + r2 + 4*r1)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
add       r3, r0, r2
repeat 4
  augadd  r5, r3, r1
  augerr  r6, r3, r1
  add     r3, r5, ZERO
  add     r4, r4, r6
endrep
add       r7, r3, r4
deposit   r7
halt
""",
        test_lanes=(
            *std,
            (Fraction(1 << 52), Fraction(1, 2), Fraction(0)),
            (Fraction((1 << 52) + 1), Fraction(1, 2), Fraction(0)),
        ),
        reference_fn=lambda a, b, c: [a + c + 4 * b],
        rel_tol=1e-16,
        abs_tol=0.0,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_num_25_vec3_normalize_l2",
        family="cfta-bits-seeds-numerical",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for non-zero (r0, r1, r2) that computes the unit 3D vector "
            "(r0, r1, r2) / sqrt(r0^2 + r1^2 + r2^2) via the hardware inverse-square-root seed + 3 Newton iterations and deposits all 3 components (3 deposits)."
        ),
        reference_canonical="""\
.format    fp64
.deposits  3
.const     HALF    = 0.5
.const     ONEHALF = 1.5
mul        r3, r0, r0
fma        r3, r1, r1, r3
fma        r3, r2, r2, r3
rsqrt_seed r4, r3
mul        r5, r3, HALF
repeat 3
  mul      r6, r4, r4
  mul      r7, r5, r6
  sub      r7, ONEHALF, r7
  mul      r4, r4, r7
endrep
mul        r8, r0, r4
mul        r9, r1, r4
mul        r10, r2, r4
deposit    r8
deposit    r9
deposit    r10
halt
""",
        test_lanes=pos,
        reference_fn=lambda a, b, c: (lambda inv: [to_mpf(a) * inv, to_mpf(b) * inv, to_mpf(c) * inv])(
            mpmath.mpf(1) / mpmath.sqrt(to_mpf(a) ** 2 + to_mpf(b) ** 2 + to_mpf(c) ** 2)
        ),
        rel_tol=1e-14,
        abs_tol=1e-14,
    ))

    assert len(T) == 25
    return T

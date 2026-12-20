"""25 stratified .cfta tasks in family `cfta-loops-recurrence` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
from .types import CftaTaskSpec


def _geo_sum(a: Fraction, r: Fraction, n: int) -> Fraction:
    s = Fraction(0)
    t = a
    for _ in range(n):
        s += t
        t *= r
    return s


def _lin_rec(x0: Fraction, alpha: Fraction, beta: Fraction, n: int) -> Fraction:
    x = x0
    for _ in range(n):
        x = alpha * x + beta
    return x


def _fib_like(a: Fraction, b: Fraction, n: int) -> tuple[Fraction, Fraction]:
    x, y = a, b
    for _ in range(n):
        x, y = y, x + y
    return x, y


def _osc_euler(x0: Fraction, v0: Fraction, n: int) -> tuple[Fraction, Fraction]:
    x, v = x0, v0
    h = Fraction(1, 8)
    for _ in range(n):
        xn = x + h * v
        vn = v - h * x
        x, v = xn, vn
    return x, v


def _clamped_rec(x0: Fraction, b: Fraction, n: int) -> Fraction:
    x = x0
    for _ in range(n):
        x = min(Fraction(4), max(Fraction(-4), x + b))
    return x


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
    small = (
        (Fraction(1), Fraction(1, 2), Fraction(1, 4)),
        (Fraction(2), Fraction(-1, 2), Fraction(1, 2)),
        (Fraction(-1), Fraction(1, 4), Fraction(3, 4)),
    )

    # ---- L1 (6 tasks): simple single repeat loops ----
    T.append(CftaTaskSpec(
        task_id="cfta_loop_01_sum4",
        family="cfta-loops-recurrence",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program using a 4-iteration loop to compute r1 + 4 * r0 and deposit 1 result.",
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
        test_lanes=std,
        reference_fn=lambda a, b, c: [b + 4 * a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_02_sub3",
        family="cfta-loops-recurrence",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program using a 3-iteration loop to compute r0 - 3 * r1 and deposit 1 result.",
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
        test_lanes=std,
        reference_fn=lambda a, b, c: [a - 3 * b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_03_sum6_single",
        family="cfta-loops-recurrence",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program using a 6-iteration loop to compute 6 * r0 by repeated addition into r3 (starting at 0), and deposit 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
repeat 6
  add     r3, r3, r0
endrep
deposit   r3
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [6 * a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_04_neg_sub5",
        family="cfta-loops-recurrence",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program using a 5-iteration loop to compute -5 * r0 by repeated subtraction from 0 into r3, and deposit 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
repeat 5
  sub     r3, r3, r0
endrep
deposit   r3
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [-5 * a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_05_halve_add4",
        family="cfta-loops-recurrence",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that starts x = r0 and repeats 4 times: x <- 0.5 * x + r1; deposit final x.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    HALF = 0.5
add       r3, r0, ZERO
repeat 4
  mul     r3, r3, HALF
  add     r3, r3, r1
endrep
deposit   r3
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [_lin_rec(a, Fraction(1, 2), b, 4)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_06_scale_sub3",
        family="cfta-loops-recurrence",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that starts x = r0 and repeats 3 times: x <- 2.0 * x - r1; deposit final x.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    TWO  = 2.0
add       r3, r0, ZERO
repeat 3
  mul     r3, r3, TWO
  sub     r3, r3, r1
endrep
deposit   r3
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [_lin_rec(a, Fraction(2), -b, 3)],
    ))

    # ---- L2 (7 tasks): geometric series, multi-deposit trajectories, alternating loops ----
    T.append(CftaTaskSpec(
        task_id="cfta_loop_07_geo_series5",
        family="cfta-loops-recurrence",
        difficulty="L2",
        prompt="Write a 64-bit IEEE 754 CFTA program using a 5-iteration loop to compute the geometric series sum_{k=0}^{4} r0 * r1^k and deposit 1 result.",
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
add       r3, r0, ZERO
repeat 5
  add     r4, r4, r3
  mul     r3, r3, r1
endrep
deposit   r4
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [_geo_sum(a, b, 5)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_08_running_sum_dep4",
        family="cfta-loops-recurrence",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program with a 4-iteration loop that adds r0 to an accumulator (initially 0) "
            "and deposits the running total on every iteration (4 deposits: r0, 2*r0, 3*r0, 4*r0)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 4
repeat 4
  add     r3, r3, r0
  deposit r3
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a, 2 * a, 3 * a, 4 * a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_09_countdown_dep4",
        family="cfta-loops-recurrence",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program with a 4-iteration loop that starts at r0, subtracts r1 on each iteration, "
            "and deposits the value after each subtraction (4 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 4
.const    ZERO = 0.0
add       r3, r0, ZERO
repeat 4
  sub     r3, r3, r1
  deposit r3
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a - b, a - 2 * b, a - 3 * b, a - 4 * b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_10_horner_all_ones",
        family="cfta-loops-recurrence",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using a 5-iteration loop to evaluate 1 + r0 + r0^2 + r0^3 + r0^4 "
            "via Horner's rule (start acc=0, for 5 iterations: acc = acc * r0 + 1.0) and deposit 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ONE = 1.0
repeat 5
  mul     r3, r3, r0
  add     r3, r3, ONE
endrep
deposit   r3
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [1 + a + a ** 2 + a ** 3 + a ** 4],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_11_alternating_sum",
        family="cfta-loops-recurrence",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using a 4-iteration loop to compute r0 - r1 + r0 - r1 + r0 - r1 + r0 - r1 "
            "by alternating addition of r0 and subtraction of r1 inside the loop, then deposit 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
repeat 4
  add     r3, r3, r0
  sub     r3, r3, r1
endrep
deposit   r3
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [4 * (a - b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_12_power_sum_diff",
        family="cfta-loops-recurrence",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using a 4-iteration loop starting at t = 1.0, acc = 0: "
            "each iteration set acc = acc + t, then t = t * r0; finally deposit acc - r1."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    ONE  = 1.0
add       r3, ONE, ZERO
repeat 4
  add     r4, r4, r3
  mul     r3, r3, r0
endrep
sub       r5, r4, r1
deposit   r5
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [1 + a + a ** 2 + a ** 3 - b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_13_abs_decay_loop",
        family="cfta-loops-recurrence",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that starts x = r0 and repeats 4 times: "
            "x <- |x| * 0.5 - r1; deposit final x."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    HALF = 0.5
add       r3, r0, ZERO
repeat 4
  abs     r3, r3
  mul     r3, r3, HALF
  sub     r3, r3, r1
endrep
deposit   r3
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [
            (lambda x: [x := abs(x) * Fraction(1, 2) - b for _ in range(4)][-1])(a)
        ],
    ))

    # ---- L3 (7 tasks): 2-state recurrences, Euler ODE in asm, nested loops, clamped loops ----
    T.append(CftaTaskSpec(
        task_id="cfta_loop_14_fibonacci5",
        family="cfta-loops-recurrence",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that starts (x, y) = (r0, r1) and repeats 5 times: "
            "(x, y) <- (y, x + y); deposit final x then final y (2 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
.const    ZERO = 0.0
add       r3, r0, ZERO
add       r4, r1, ZERO
repeat 5
  add     r5, r3, r4
  add     r3, r4, ZERO
  add     r4, r5, ZERO
endrep
deposit   r3
deposit   r4
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: list(_fib_like(a, b, 5)),
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_15_euler_osc6",
        family="cfta-loops-recurrence",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program implementing 6 explicit Euler steps (h = 0.125) "
            "of the harmonic oscillator (x, v) = (r0, r1): x_next = x + h * v, v_next = v - h * x; "
            "deposit final x then final v (2 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
.const    ZERO = 0.0
.const    H    = 0.125
add       r3, r0, ZERO
add       r4, r1, ZERO
repeat 6
  mul     r5, r4, H
  add     r6, r3, r5
  mul     r7, r3, H
  sub     r4, r4, r7
  add     r3, r6, ZERO
endrep
deposit   r3
deposit   r4
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: list(_osc_euler(a, b, 6)),
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_16_clamped_walk6",
        family="cfta-loops-recurrence",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that starts x = r0 and repeats 6 times: "
            "x <- clamp(x + r1, -4.0, 4.0); deposit final x."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    LO   = -4.0
.const    HI   = 4.0
add       r3, r0, ZERO
repeat 6
  add     r3, r3, r1
  max     r3, r3, LO
  min     r3, r3, HI
endrep
deposit   r3
halt
""",
        test_lanes=((Fraction(1), Fraction(1), Fraction(0)), (Fraction(-2), Fraction(-1), Fraction(0)), (Fraction(0), Fraction(1, 2), Fraction(0))),
        reference_fn=lambda a, b, c: [_clamped_rec(a, b, 6)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_17_nested_3x2",
        family="cfta-loops-recurrence",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using a nested loop (outer 3 iterations, inner 2 iterations): "
            "inner loop adds r0 to acc, and after each inner loop outer loop subtracts r1 from acc; deposit final acc (= 6*r0 - 3*r1)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
repeat 3
  repeat 2
    add   r3, r3, r0
  endrep
  sub     r3, r3, r1
endrep
deposit   r3
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [6 * a - 3 * b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_18_max_trajectory",
        family="cfta-loops-recurrence",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that starts x = r0, best = r0 and repeats 5 times: "
            "x <- 0.5 * x + r1, best <- maximum(best, x); deposit final best."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    HALF = 0.5
add       r3, r0, ZERO
add       r4, r0, ZERO
repeat 5
  mul     r3, r3, HALF
  add     r3, r3, r1
  max     r4, r4, r3
endrep
deposit   r4
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [
            (lambda x, m: [((x := x * Fraction(1, 2) + b), (m := max(m, x))) for _ in range(5)][-1][1])(a, a)
        ],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_19_arith_mean_series",
        family="cfta-loops-recurrence",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that starts x = r0, sum = 0 and repeats 4 times: "
            "sum <- sum + x, x <- x + r1; finally deposit sum * 0.25 (the 4-term arithmetic mean)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    QTR  = 0.25
add       r3, r0, ZERO
repeat 4
  add     r4, r4, r3
  add     r3, r3, r1
endrep
mul       r5, r4, QTR
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [(4 * a + 6 * b) * Fraction(1, 4)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_20_branch_loop5",
        family="cfta-loops-recurrence",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that starts x = r0 and repeats 5 times: "
            "if x < r1 then x <- x + 1.0 else x <- x - 0.5; deposit final x."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    ONE  = 1.0
.const    HALF = 0.5
add       r3, r0, ZERO
repeat 5
  cmplt   r4, r3, r1
  add     r5, r3, ONE
  sub     r6, r3, HALF
  select  r3, r5, r6, r4
endrep
deposit   r3
halt
""",
        test_lanes=((Fraction(0), Fraction(1), Fraction(0)), (Fraction(2), Fraction(1), Fraction(0)), (Fraction(-1), Fraction(0), Fraction(0))),
        reference_fn=lambda a, b, c: [
            (lambda x: [x := (x + 1 if x < b else x - Fraction(1, 2)) for _ in range(5)][-1])(a)
        ],
    ))

    # ---- L4 (5 tasks): RK2 in assembly, nested trajectory deposits, fp128 recurrence ----
    T.append(CftaTaskSpec(
        task_id="cfta_loop_21_rk2_exp_decay",
        family="cfta-loops-recurrence",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program implementing 4 explicit midpoint (RK2) steps with h = 0.25 "
            "for dx/dt = r1 - x starting from x = r0: k1 = r1 - x, xmid = x + 0.125 * k1, k2 = r1 - xmid, x <- x + 0.25 * k2; "
            "deposit final x."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.const    H    = 0.25
.const    HH   = 0.125
add       r3, r0, ZERO
repeat 4
  sub     r4, r1, r3
  fma     r5, r4, HH, r3
  sub     r6, r1, r5
  fma     r3, r6, H, r3
endrep
deposit   r3
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [
            (lambda x: [x := x + Fraction(1, 4) * (b - (x + Fraction(1, 8) * (b - x))) for _ in range(4)][-1])(a)
        ],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_22_nested_dep3",
        family="cfta-loops-recurrence",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program with an outer 3-iteration loop and inner 2-iteration loop: "
            "start x = r0; inner loop does x <- x + r1; after each inner loop deposit x and then set x <- x - r2 (3 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
.const    ZERO = 0.0
add       r3, r0, ZERO
repeat 3
  repeat 2
    add   r3, r3, r1
  endrep
  deposit r3
  sub     r3, r3, r2
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a + 2 * b, a + 4 * b - c, a + 6 * b - 2 * c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_23_damped_osc_rk2",
        family="cfta-loops-recurrence",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program for 4 symplectic-Euler steps (h = 0.25) of a damped oscillator "
            "starting from (x, v) = (r0, r1) with damping d = 0.25: "
            "v <- v - h * (x + d * v), x <- x + h * v; deposit final x then final v (2 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
.const    ZERO = 0.0
.const    H    = 0.25
.const    D    = 0.25
add       r3, r0, ZERO
add       r4, r1, ZERO
repeat 4
  fma     r5, r4, D, r3
  mul     r6, r5, H
  sub     r4, r4, r6
  fma     r3, r4, H, r3
endrep
deposit   r3
deposit   r4
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: (
            lambda x, v: [((v := v - Fraction(1, 4) * (x + Fraction(1, 4) * v)), (x := x + Fraction(1, 4) * v)) for _ in range(4)][-1]
        )(a, b)[::-1],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_24_fp128_fib6",
        family="cfta-loops-recurrence",
        difficulty="L4",
        prompt=(
            "Write a 128-bit IEEE 754 CFTA program starting (x, y) = (r0, r1) and repeating 6 times: "
            "(x, y) <- (y, x + y); deposit final y - x."
        ),
        reference_canonical="""\
.format   fp128
.deposits 1
.const    ZERO = 0.0
add       r3, r0, ZERO
add       r4, r1, ZERO
repeat 6
  add     r5, r3, r4
  add     r3, r4, ZERO
  add     r4, r5, ZERO
endrep
sub       r6, r4, r3
deposit   r6
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: [(lambda xy: xy[1] - xy[0])(_fib_like(a, b, 6))],
        expected_format="fp128",
        rel_tol=1e-20,
        abs_tol=1e-22,
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_loop_25_minmax_envelope",
        family="cfta-loops-recurrence",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program starting x = r0, lo = r0, hi = r0 and repeating 5 times: "
            "x <- r1 - 1.5 * x, lo <- minimum(lo, x), hi <- maximum(hi, x); deposit lo then hi (2 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
.const    ZERO    = 0.0
.const    ONEHALF = 1.5
add       r3, r0, ZERO
add       r4, r0, ZERO
add       r5, r0, ZERO
repeat 5
  mul     r6, r3, ONEHALF
  sub     r3, r1, r6
  min     r4, r4, r3
  max     r5, r5, r3
endrep
deposit   r4
deposit   r5
halt
""",
        test_lanes=small,
        reference_fn=lambda a, b, c: (
            lambda x, lo, hi: list(
                [((x := b - x * Fraction(3, 2)), (lo := min(lo, x)), (hi := max(hi, x))) for _ in range(5)][-1][1:]
            )
        )(a, a, a),
    ))

    assert len(T) == 25
    return T

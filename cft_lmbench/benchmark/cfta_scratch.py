"""25 stratified .cfta tasks in family `cfta-scratch-memory` (L1:6, L2:7, L3:7, L4:5)."""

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

    # ---- L1 (6 tasks): static 2-slot stl/ldl + ALU ----
    T.append(CftaTaskSpec(
        task_id="cfta_mem_01_swap_diff",
        family="cfta-scratch-memory",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0 into static scratch slot 0 and r1 into slot 1, "
            "loads slot 1 and slot 0 back, computes (slot 1) - (slot 0), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\nstl r0, 0\nstl r1, 1\nldl r3, 1\nldl r4, 0\nsub r5, r3, r4\ndeposit r5\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [b - a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_02_slot_sum",
        family="cfta-scratch-memory",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0 into slot 0 and r2 into slot 2, "
            "loads both back, computes their sum, and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\nstl r0, 0\nstl r2, 2\nldl r3, 0\nldl r4, 2\nadd r5, r3, r4\ndeposit r5\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a + c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_03_slot_max",
        family="cfta-scratch-memory",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program using named scratch slot directives to store r0 and r1, "
            "load them back, compute maximum(r0, r1), and deposit 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\n.slot S0 = 0\n.slot S1 = 1\nstl r0, S0\nstl r1, S1\nldl r3, S0\nldl r4, S1\nmax r5, r3, r4\ndeposit r5\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_04_slot_min",
        family="cfta-scratch-memory",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r1 into slot 3 and r2 into slot 4, "
            "loads them back, computes minimum(r1, r2), and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\nstl r1, 3\nstl r2, 4\nldl r3, 3\nldl r4, 4\nmin r5, r3, r4\ndeposit r5\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [min(b, c)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_05_slot_abs",
        family="cfta-scratch-memory",
        difficulty="L1",
        prompt="Write a 64-bit IEEE 754 CFTA program that stores r0 into slot 0, loads it back, computes |slot 0|, and deposits 1 result.",
        reference_canonical=".format fp64\n.deposits 1\nstl r0, 0\nldl r3, 0\nabs r4, r3\ndeposit r4\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_06_slot_neg_add",
        family="cfta-scratch-memory",
        difficulty="L1",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores -r0 into slot 0, loads it back, "
            "adds r1, and deposits 1 result."
        ),
        reference_canonical=".format fp64\n.deposits 1\nneg r3, r0\nstl r3, 0\nldl r4, 0\nadd r5, r4, r1\ndeposit r5\nhalt\n",
        test_lanes=std,
        reference_fn=lambda a, b, c: [-a + b],
    ))

    # ---- L2 (7 tasks): 3-4 slot buffers, indexed stx/ldx loops ----
    T.append(CftaTaskSpec(
        task_id="cfta_mem_07_indexed_sum4",
        family="cfta-scratch-memory",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0 into indexed scratch slots 0..3 using a 4-iteration loop "
            "(indexed scratch store with +1 post-step), resets the index to 0, reads slots 0..3 back in a second 4-iteration loop while summing them, "
            "and deposits 1 result."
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
        test_lanes=std,
        reference_fn=lambda a, b, c: [4 * a],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_08_indexed_sub4",
        family="cfta-scratch-memory",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r1 into indexed scratch slots 0..3, "
            "initializes acc = r0, reads slots 0..3 back via indexed scratch loads while subtracting each from acc, "
            "and deposits acc (= r0 - 4*r1)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
.reg      idx = r3
.reg      acc = r4
.reg      tmp = r5
repeat 4
  stx     r1, idx, +1
endrep
sub       idx, idx, idx
add       acc, r0, ZERO
repeat 4
  ldx     tmp, idx, +1
  sub     acc, acc, tmp
endrep
deposit   acc
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a - 4 * b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_09_static_3sum",
        family="cfta-scratch-memory",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0, r1, r2 into scratch slots 0, 1, 2, "
            "then sums slots 0..2 using an indexed loop (indexed scratch load with +1 post-step) and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
stl       r0, 0
stl       r1, 1
stl       r2, 2
repeat 3
  ldx     r4, r3, +1
  add     r5, r5, r4
endrep
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a + b + c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_10_static_3max",
        family="cfta-scratch-memory",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0, r1, r2 into scratch slots 0, 1, 2, "
            "scans slots 0..2 with an indexed loop to find maximum(r0, r1, r2), and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
stl       r0, 0
stl       r1, 1
stl       r2, 2
add       r5, r0, ZERO
repeat 3
  ldx     r4, r3, +1
  max     r5, r5, r4
endrep
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, b, c)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_11_static_3min",
        family="cfta-scratch-memory",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0, r1, r2 into scratch slots 0, 1, 2, "
            "scans slots 0..2 with an indexed loop to find minimum(r0, r1, r2), and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
stl       r0, 0
stl       r1, 1
stl       r2, 2
add       r5, r0, ZERO
repeat 3
  ldx     r4, r3, +1
  min     r5, r5, r4
endrep
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [min(a, b, c)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_12_fill_ramp_sum",
        family="cfta-scratch-memory",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that writes the sequence (r0, r0+r1, r0+2*r1, r0+3*r1) "
            "into indexed scratch slots 0..3, then reads them back via indexed scratch loads and sums them into 1 deposited result (= 4*r0 + 6*r1)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
add       r4, r0, ZERO
repeat 4
  stx     r4, r3, +1
  add     r4, r4, r1
endrep
sub       r3, r3, r3
repeat 4
  ldx     r5, r3, +1
  add     r6, r6, r5
endrep
deposit   r6
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [4 * a + 6 * b],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_13_abs_buffer_sum",
        family="cfta-scratch-memory",
        difficulty="L2",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0, r1, r2 into slots 0..2, "
            "reads slots 0..2 in an indexed loop summing |slot[k]|, and deposits |r0| + |r1| + |r2|."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
stl       r0, 0
stl       r1, 1
stl       r2, 2
repeat 3
  ldx     r4, r3, +1
  abs     r4, r4
  add     r5, r5, r4
endrep
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [abs(a) + abs(b) + abs(c)],
    ))

    # ---- L3 (7 tasks): reverse readback, prefix sums, 2-pass shift-by-mean, running max ----
    T.append(CftaTaskSpec(
        task_id="cfta_mem_14_reverse_dep3",
        family="cfta-scratch-memory",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores r0+1, r1+1, r2+1 into slots 0, 1, 2, "
            "then reads them in reverse order (slot 2, slot 1, slot 0) using an indexed scratch load with -1 post-step and deposits all 3."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
.const    ONE  = 1.0
.const    IDX2 = 0x2
.const    I0   = 0x0
add       r4, r0, ONE
stl       r4, 0
add       r4, r1, ONE
stl       r4, 1
add       r4, r2, ONE
stl       r4, 2
iadd      r3, IDX2, I0
repeat 3
  ldx     r5, r3, -1
  deposit r5
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [c + 1, b + 1, a + 1],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_15_prefix_sum_dep4",
        family="cfta-scratch-memory",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2, r0-r1) into slots 0..3, "
            "then computes and deposits the 4 prefix sums in an indexed loop (4 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 4
sub       r6, r0, r1
stl       r0, 0
stl       r1, 1
stl       r2, 2
stl       r6, 3
repeat 4
  ldx     r4, r3, +1
  add     r5, r5, r4
  deposit r5
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a, a + b, a + b + c, a + b + c + (a - b)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_16_running_max_dep3",
        family="cfta-scratch-memory",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2) into scratch slots 0..2, "
            "then loads slots 0..2 back from scratch to compute and deposit the running maximum at each index 0, 1, 2 (3 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
.const    ZERO = 0.0
stl       r0, 0
stl       r1, 1
stl       r2, 2
add       r5, r0, ZERO
repeat 3
  ldx     r4, r3, +1
  max     r5, r5, r4
  deposit r5
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a, max(a, b), max(a, b, c)],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_17_two_pass_demean4",
        family="cfta-scratch-memory",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2, 1.0) into scratch slots 0..3, "
            "computes mean = 0.25 * (sum of slots 0..3) in pass 1, then in pass 2 reads slots 0..3, "
            "subtracts mean from each, and deposits all 4 centered values (4 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 4
.const    ONE  = 1.0
.const    ZERO = 0.0
.const    QTR  = 0.25
stl       r0, 0
stl       r1, 1
stl       r2, 2
add       r7, ONE, ZERO
stl       r7, 3
repeat 4
  ldx     r4, r3, +1
  add     r5, r5, r4
endrep
mul       r6, r5, QTR
sub       r3, r3, r3
repeat 4
  ldx     r4, r3, +1
  sub     r4, r4, r6
  deposit r4
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: (lambda m: [a - m, b - m, c - m, Fraction(1) - m])((a + b + c + 1) * Fraction(1, 4)),
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_18_pairwise_diffs",
        family="cfta-scratch-memory",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2, r0+r2) into slots 0..3, "
            "then computes first differences (slot[k+1] - slot[k]) for k = 0, 1, 2 and deposits all 3 differences."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
add       r7, r0, r2
stl       r0, 0
stl       r1, 1
stl       r2, 2
stl       r7, 3
ldx       r4, r3, +1
repeat 3
  ldx     r5, r3, +1
  sub     r6, r5, r4
  deposit r6
  add     r4, r5, r8
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [b - a, c - b, (a + c) - c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_19_threshold_store",
        family="cfta-scratch-memory",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2) into slots 0..2, "
            "reads each slot in an indexed loop, replaces negative entries with 0.0 (ReLU), "
            "and accumulates the sum of rectified entries into 1 deposited result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    ZERO = 0.0
stl       r0, 0
stl       r1, 1
stl       r2, 2
repeat 3
  ldx     r4, r3, +1
  max     r4, r4, ZERO
  add     r5, r5, r4
endrep
deposit   r5
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [max(a, Fraction(0)) + max(b, Fraction(0)) + max(c, Fraction(0))],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_20_dot_scratch_consts",
        family="cfta-scratch-memory",
        difficulty="L3",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2) into slots 0..2 and weights (1.0, -2.0, 3.0) into slots 4..6, "
            "computes their dot product r0 - 2*r1 + 3*r2 using an indexed loop (multiplying each pair and summing), and deposits 1 result."
        ),
        reference_canonical="""\
.format   fp64
.deposits 1
.const    W0 = 1.0
.const    W1 = -2.0
.const    W2 = 3.0
.const    I4 = 0x4
.const    I0 = 0x0
stl       r0, 0
stl       r1, 1
stl       r2, 2
add       r8, W0, r9
stl       r8, 4
add       r8, W1, r9
stl       r8, 5
add       r8, W2, r9
stl       r8, 6
iadd      r4, I4, I0
repeat 3
  ldx     r5, r3, +1
  ldx     r6, r4, +1
  mul     r10, r5, r6
  add     r7, r7, r10
endrep
deposit   r7
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a - 2 * b + 3 * c],
    ))

    # ---- L4 (5 tasks): in-place 3-sort, 2x2 matvec in scratch, 3-tap FIR, scratch minmax+span ----
    T.append(CftaTaskSpec(
        task_id="cfta_mem_21_sort3_inplace",
        family="cfta-scratch-memory",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2) into slots 0..2, "
            "sorts the 3 slots in ascending order via compare-exchange (min/max) updates to slots 0..2, "
            "and deposits slots 0, 1, 2 in sorted ascending order (3 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
stl       r0, 0
stl       r1, 1
stl       r2, 2
ldl       r3, 0
ldl       r4, 1
min       r5, r3, r4
max       r6, r3, r4
stl       r5, 0
stl       r6, 1
ldl       r3, 1
ldl       r4, 2
min       r5, r3, r4
max       r6, r3, r4
stl       r5, 1
stl       r6, 2
ldl       r3, 0
ldl       r4, 1
min       r5, r3, r4
max       r6, r3, r4
stl       r5, 0
stl       r6, 1
ldl       r7, 0
ldl       r8, 1
ldl       r9, 2
deposit   r7
deposit   r8
deposit   r9
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: sorted([a, b, c]),
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_22_matvec_2x2",
        family="cfta-scratch-memory",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores the 2x2 matrix [[2, -1], [1, 3]] in scratch slots 0..3 "
            "and vector [r0, r1] in slots 4..5, computes y = A * x + [r2, -r2] by loading from scratch, and deposits y[0] then y[1] (2 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 2
.const    A00 = 2.0
.const    A01 = -1.0
.const    A10 = 1.0
.const    A11 = 3.0
add       r3, A00, r10
stl       r3, 0
add       r3, A01, r10
stl       r3, 1
add       r3, A10, r10
stl       r3, 2
add       r3, A11, r10
stl       r3, 3
stl       r0, 4
stl       r1, 5
ldl       r4, 0
ldl       r5, 1
ldl       r6, 4
ldl       r7, 5
mul       r8, r4, r6
fma       r8, r5, r7, r8
add       r8, r8, r2
ldl       r4, 2
ldl       r5, 3
mul       r9, r4, r6
fma       r9, r5, r7, r9
sub       r9, r9, r2
deposit   r8
deposit   r9
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [2 * a - b + c, a + 3 * b - c],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_23_fir3_filter",
        family="cfta-scratch-memory",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores the 5-sample signal [0, r0, r1, r2, 0] in scratch slots 0..4, "
            "loads those samples back from scratch to apply the 3-tap filter y[k] = 0.25*(s[k] + s[k+2]) + 0.5*s[k+1] for k = 0, 1, 2, "
            "and deposits y[0], y[1], y[2] (3 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
.const    QTR  = 0.25
.const    HALF = 0.5
stl       r10, 0
stl       r0, 1
stl       r1, 2
stl       r2, 3
stl       r10, 4
ldl       r3, 0
ldl       r4, 1
ldl       r5, 2
add       r6, r3, r5
mul       r6, r6, QTR
fma       r6, r4, HALF, r6
deposit   r6
ldl       r3, 1
ldl       r4, 2
ldl       r5, 3
add       r6, r3, r5
mul       r6, r6, QTR
fma       r6, r4, HALF, r6
deposit   r6
ldl       r3, 2
ldl       r4, 3
ldl       r5, 4
add       r6, r3, r5
mul       r6, r6, QTR
fma       r6, r4, HALF, r6
deposit   r6
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [
            Fraction(1, 2) * a + Fraction(1, 4) * b,
            Fraction(1, 4) * a + Fraction(1, 2) * b + Fraction(1, 4) * c,
            Fraction(1, 4) * b + Fraction(1, 2) * c,
        ],
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_24_scratch_minmax_span",
        family="cfta-scratch-memory",
        difficulty="L4",
        prompt=(
            "Write a 64-bit IEEE 754 CFTA program that stores (r0, r1, r2, r0-r1) into slots 0..3, "
            "computes min, max, and (max - min) in a single indexed loop over slots 0..3, and deposits min, max, span (3 deposits)."
        ),
        reference_canonical="""\
.format   fp64
.deposits 3
sub       r9, r0, r1
stl       r0, 0
stl       r1, 1
stl       r2, 2
stl       r9, 3
add       r5, r0, r10
add       r6, r0, r10
repeat 4
  ldx     r4, r3, +1
  min     r5, r5, r4
  max     r6, r6, r4
endrep
sub       r7, r6, r5
deposit   r5
deposit   r6
deposit   r7
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: (lambda vs: [min(vs), max(vs), max(vs) - min(vs)])([a, b, c, a - b]),
    ))

    T.append(CftaTaskSpec(
        task_id="cfta_mem_25_inplace_double_sum_fp128",
        family="cfta-scratch-memory",
        difficulty="L4",
        prompt=(
            "Write a 128-bit IEEE 754 CFTA program that stores (r0, r1, r2) into slots 0..2, "
            "performs an in-place pass updating slot[k] <- slot[k] + r0 for k=0..2 via indexed scratch loads and stores, "
            "then reads slots 0..2 back and deposits all 3 updated values (3 deposits)."
        ),
        reference_canonical="""\
.format   fp128
.deposits 3
stl       r0, 0
stl       r1, 1
stl       r2, 2
repeat 3
  ldx     r5, r3, 0
  add     r5, r5, r0
  stx     r5, r3, +1
endrep
sub       r3, r3, r3
repeat 3
  ldx     r5, r3, +1
  deposit r5
endrep
halt
""",
        test_lanes=std,
        reference_fn=lambda a, b, c: [a + a, b + a, c + a],
        expected_format="fp128",
        rel_tol=1e-20,
        abs_tol=1e-22,
    ))

    assert len(T) == 25
    return T

"""25 stratified .cftl tasks in family `cftl-branch-compare` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
import mpmath

from .types import CftlTaskSpec, map_oracle


def build_tasks() -> list[CftlTaskSpec]:
    T: list[CftlTaskSpec] = []

    # ---- L1 (6 tasks): single select/min/max/minnum/maxnum ----
    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_01_tent",
        family="cftl-branch-compare",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the tent map on state x: if x is strictly less than 1/2, next x = 2 * x; otherwise next x = 2 * (1 - x)."
        ),
        reference_canonical="""\
system tent
format fp64
round rne
state x
next x = select(x < 1/2, 2 * x, 2 * (1 - x))
step map
""",
        n_steps=4,
        initial_states=((Fraction(3, 10),), (Fraction(7, 10),), (Fraction(1, 7),)),
        reference_fn=map_oracle(lambda s: [2 * s[0] if s[0] < mpmath.mpf("0.5") else 2 * (1 - s[0])]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_02_upper_cap",
        family="cftl-branch-compare",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: next x = minimum(2 * x + 1/4, 3)."
        ),
        reference_canonical="""\
system upper_cap
format fp64
round rne
state x
next x = min(2 * x + 1/4, 3)
step map
""",
        n_steps=2,
        initial_states=((Fraction(1, 2),), (Fraction(2),), (Fraction(-1, 2),)),
        reference_fn=map_oracle(lambda s: [min(2 * s[0] + mpmath.mpf("0.25"), mpmath.mpf(3))]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_03_lower_floor",
        family="cftl-branch-compare",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: next x = maximum(x / 2 - 1, -1/2)."
        ),
        reference_canonical="""\
system lower_floor
format fp64
round rne
state x
next x = max(x / 2 - 1, -1/2)
step map
""",
        n_steps=2,
        initial_states=((Fraction(2),), (Fraction(-2),), (Fraction(8),)),
        reference_fn=map_oracle(lambda s: [max(s[0] / 2 - 1, mpmath.mpf("-0.5"))]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_04_asym_le",
        family="cftl-branch-compare",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: if x is less than or equal to 1, next x = x / 2 + 1; otherwise next x = x / 4."
        ),
        reference_canonical="""\
system asym_le
format fp64
round rne
state x
next x = select(x <= 1, x / 2 + 1, x / 4)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(2),)),
        reference_fn=map_oracle(lambda s: [s[0] / 2 + 1 if s[0] <= 1 else s[0] / 4]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_05_thresh_ge",
        family="cftl-branch-compare",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: if x is greater than or equal to 1, next x = x - 3/4; otherwise next x = x + 1/2."
        ),
        reference_canonical="""\
system thresh_ge
format fp64
round rne
state x
next x = select(x >= 1, x - 3/4, x + 1/2)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(1, 4),), (Fraction(3, 8),)),
        reference_fn=map_oracle(lambda s: [s[0] - mpmath.mpf("0.75") if s[0] >= 1 else s[0] + mpmath.mpf("0.5")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_06_minnum_maxnum",
        family="cftl-branch-compare",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): next x = minimum_number(x, y) + 1/4, next y = maximum_number(x, y) / 2 "
            "(using the IEEE 754 number-preferring minimum and maximum built-ins)."
        ),
        reference_canonical="""\
system minmaxnum_map
format fp64
round rne
state x, y
next x = minnum(x, y) + 1/4
next y = maxnum(x, y) / 2
step map
""",
        n_steps=4,
        initial_states=((Fraction(2), Fraction(1, 2)), (Fraction(-1), Fraction(3))),
        reference_fn=map_oracle(lambda s: [min(s[0], s[1]) + mpmath.mpf("0.25"), max(s[0], s[1]) / 2]),
    ))

    # ---- L2 (7 tasks): clamps, leaky ReLU, deadzone, sawtooth, directed rounding ----
    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_07_clamp_minmax",
        family="cftl-branch-compare",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: compute y = 3 * x / 2 - 1/4, then clamp y to [-1, 1] using the maximum and minimum built-ins."
        ),
        reference_canonical="""\
system clamp_map
format fp64
round rne
state x
let y = 3 * x / 2 - 1/4
next x = min(1, max(-1, y))
step map
""",
        n_steps=4,
        initial_states=((Fraction(3, 4),), (Fraction(-3, 4),)),
        reference_fn=map_oracle(lambda s: [min(mpmath.mpf(1), max(mpmath.mpf(-1), mpmath.mpf("1.5") * s[0] - mpmath.mpf("0.25")))]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_08_leaky_relu",
        family="cftl-branch-compare",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: let z = x - 1/2; if z is strictly greater than 0, next x = z / 2; otherwise next x = z / 8."
        ),
        reference_canonical="""\
system leaky_relu
format fp64
round rne
state x
let z = x - 1/2
next x = select(z > 0, z / 2, z / 8)
step map
""",
        n_steps=4,
        initial_states=((Fraction(2),), (Fraction(0),)),
        reference_fn=map_oracle(lambda s: [(s[0] - mpmath.mpf("0.5")) / 2 if (s[0] - mpmath.mpf("0.5")) > 0 else (s[0] - mpmath.mpf("0.5")) / 8]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_09_deadzone",
        family="cftl-branch-compare",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: if absolute_value(x) is strictly less than 1/2, next x = x + 3/4; otherwise next x = x / 2."
        ),
        reference_canonical="""\
system deadzone
format fp64
round rne
state x
next x = select(abs(x) < 1/2, x + 3/4, x / 2)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 4),), (Fraction(2),), (Fraction(-1, 4),), (Fraction(-2),)),
        reference_fn=map_oracle(lambda s: [s[0] + mpmath.mpf("0.75") if abs(s[0]) < mpmath.mpf("0.5") else s[0] / 2]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_10_coupled_sort",
        family="cftl-branch-compare",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): next x = minimum(x, y) / 2 + 1, next y = maximum(x, y) - 1/2."
        ),
        reference_canonical="""\
system sort_map
format fp64
round rne
state x, y
next x = min(x, y) / 2 + 1
next y = max(x, y) - 1/2
step map
""",
        n_steps=4,
        initial_states=((Fraction(3), Fraction(1)), (Fraction(0), Fraction(4))),
        reference_fn=map_oracle(lambda s: [min(s[0], s[1]) / 2 + 1, max(s[0], s[1]) - mpmath.mpf("0.5")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_11_sawtooth_fold",
        family="cftl-branch-compare",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: let y = 2 * x; if y is strictly greater than 1, next x = y - 1; otherwise next x = y + 1/8."
        ),
        reference_canonical="""\
system sawtooth_fold
format fp64
round rne
state x
let y = 2 * x
next x = select(y > 1, y - 1, y + 1/8)
step map
""",
        n_steps=4,
        initial_states=((Fraction(3, 8),), (Fraction(7, 8),)),
        reference_fn=map_oracle(lambda s: [2 * s[0] - 1 if 2 * s[0] > 1 else 2 * s[0] + mpmath.mpf("0.125")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_12_rdn_max",
        family="cftl-branch-compare",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 32-bit IEEE 754 floating-point using round-toward-negative-infinity "
            "with state x: next x = (maximum(x, 0) + 1/3) / 3."
        ),
        reference_canonical="""\
system rdn_third
format fp32
round rdn
state x
next x = (max(x, 0) + 1/3) / 3
step map
""",
        n_steps=3,
        initial_states=((Fraction(1),), (Fraction(-1),)),
        reference_fn=map_oracle(lambda s: [(max(s[0], mpmath.mpf(0)) + mpmath.mpf(1) / 3) / 3]),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_13_rup_min",
        family="cftl-branch-compare",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 32-bit IEEE 754 floating-point using round-toward-positive-infinity "
            "with state x: next x = (minimum(x, 2) + 1/7) / 2."
        ),
        reference_canonical="""\
system rup_min
format fp32
round rup
state x
next x = (min(x, 2) + 1/7) / 2
step map
""",
        n_steps=3,
        initial_states=((Fraction(3),), (Fraction(1),)),
        reference_fn=map_oracle(lambda s: [(min(s[0], mpmath.mpf(2)) + mpmath.mpf(1) / 7) / 2]),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    # ---- L3 (7 tasks): nested 3-way piecewise maps, hysteresis, conditional math ----
    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_14_three_region",
        family="cftl-branch-compare",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: if x < -1, next x = x / 2 + 1; else if x > 1, next x = x / 2 - 1; otherwise next x = 3 * x / 2."
        ),
        reference_canonical="""\
system three_region
format fp64
round rne
state x
next x = select(x < -1, x / 2 + 1, select(x > 1, x / 2 - 1, 3 * x / 2))
step map
""",
        n_steps=4,
        initial_states=((Fraction(-2),), (Fraction(-1),), (Fraction(1, 2),), (Fraction(1),), (Fraction(3),)),
        reference_fn=map_oracle(lambda s: [s[0] / 2 + 1 if s[0] < -1 else (s[0] / 2 - 1 if s[0] > 1 else mpmath.mpf("1.5") * s[0])]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_15_soft_shrink",
        family="cftl-branch-compare",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for signed soft-thresholding on state x with threshold t = 1/4: "
            "let mag = maximum(absolute_value(x) - t, 0); next x = copy_sign(mag, x) + 1/2."
        ),
        reference_canonical="""\
system soft_shrink
format fp64
round rne
state x
param t = 1/4
let mag = max(abs(x) - t, 0)
next x = copysign(mag, x) + 1/2
step map
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(-1),), (Fraction(1, 8),), (Fraction(-1, 8),)),
        reference_fn=map_oracle(lambda s: [(max(abs(s[0]) - mpmath.mpf("0.25"), mpmath.mpf(0)) * (1 if s[0] >= 0 else -1)) + mpmath.mpf("0.5")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_16_hysteresis_2d",
        family="cftl-branch-compare",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 2D state-switched system (x, mode): "
            "next x = x / 2 + 1 if mode > 0 else x / 2 - 1; "
            "next mode = -1 if x >= 1, else 1 if x <= -1, otherwise mode."
        ),
        reference_canonical="""\
system hyst_2d
format fp64
round rne
state x, mode
next x = select(mode > 0, x / 2 + 1, x / 2 - 1)
next mode = select(x >= 1, -1, select(x <= -1, 1, mode))
step map
""",
        n_steps=5,
        initial_states=(
            (Fraction(0), Fraction(1)),
            (Fraction(3, 2), Fraction(1)),
            (Fraction(1), Fraction(0)),
            (Fraction(-1), Fraction(0)),
        ),
        reference_fn=map_oracle(
            lambda s: [
                s[0] / 2 + 1 if s[1] > 0 else s[0] / 2 - 1,
                mpmath.mpf(-1) if s[0] >= 1 else (mpmath.mpf(1) if s[0] <= -1 else s[1]),
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_17_piecewise_quad",
        family="cftl-branch-compare",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: if x <= 0, next x = fused-multiply-add(x, x, 1/2) / 2; otherwise next x = (x - x * x / 4) / 2."
        ),
        reference_canonical="""\
system pw_quad
format fp64
round rne
state x
next x = select(x <= 0, fma(x, x, 1/2) / 2, (x - x * x / 4) / 2)
step map
""",
        n_steps=4,
        initial_states=((Fraction(-1),), (Fraction(0),), (Fraction(2),)),
        reference_fn=map_oracle(lambda s: [(s[0] * s[0] + mpmath.mpf("0.5")) / 2 if s[0] <= 0 else (s[0] - s[0] * s[0] / 4) / 2]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_18_cond_trig",
        family="cftl-branch-compare",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): "
            "if x < y then next x = sine(x) + 1/2 else next x = cosine(y) - 1/4; "
            "next y = (x + y) / 2."
        ),
        reference_canonical="""\
system cond_trig
format fp64
round rne
state x, y
next x = select(x < y, sin(x) + 1/2, cos(y) - 1/4)
next y = (x + y) / 2
step map
""",
        n_steps=4,
        initial_states=((Fraction(0), Fraction(1)), (Fraction(2), Fraction(1))),
        reference_fn=map_oracle(
            lambda s: [
                mpmath.sin(s[0]) + mpmath.mpf("0.5") if s[0] < s[1] else mpmath.cos(s[1]) - mpmath.mpf("0.25"),
                (s[0] + s[1]) / 2,
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_19_guarded_exp",
        family="cftl-branch-compare",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: let c = minimum(maximum(x, -2), 2); next x = natural_exponential(-c / 2) - 1/2."
        ),
        reference_canonical="""\
system guarded_exp
format fp64
round rne
state x
let c = min(max(x, -2), 2)
next x = exp(-c / 2) - 1/2
step map
""",
        n_steps=1,
        initial_states=((Fraction(5),), (Fraction(-5),), (Fraction(1),)),
        reference_fn=map_oracle(lambda s: [mpmath.exp(-min(max(s[0], mpmath.mpf(-2)), mpmath.mpf(2)) / 2) - mpmath.mpf("0.5")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_20_minmax_ratio",
        family="cftl-branch-compare",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: "
            "let lo = minimum(x, y), let hi = maximum(x, y); "
            "next x = lo / (hi + 1) + 1/2, next y = (hi - lo) / 2 + 1."
        ),
        reference_canonical="""\
system minmax_ratio
format fp64
round rne
state x, y
let lo = min(x, y)
let hi = max(x, y)
next x = lo / (hi + 1) + 1/2
next y = (hi - lo) / 2 + 1
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(4)), (Fraction(3), Fraction(1))),
        reference_fn=map_oracle(
            lambda s: [
                min(s[0], s[1]) / (max(s[0], s[1]) + 1) + mpmath.mpf("0.5"),
                (max(s[0], s[1]) - min(s[0], s[1])) / 2 + 1,
            ]
        ),
    ))

    # ---- L4 (5 tasks): 4-region nested trees, 3D routers, fp128 piecewise ----
    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_21_four_zone_quant",
        family="cftl-branch-compare",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-zone piecewise contraction on state x: "
            "if x < -1 then next x = x / 2 + 3/4; "
            "else if x < 0 then next x = x / 4 + 1/2; "
            "else if x < 1 then next x = 1 - x / 2; "
            "else next x = x / 4 - 1/2."
        ),
        reference_canonical="""\
system four_zone
format fp64
round rne
state x
next x = select(x < -1, x / 2 + 3/4, select(x < 0, x / 4 + 1/2, select(x < 1, 1 - x / 2, x / 4 - 1/2)))
step map
""",
        n_steps=5,
        initial_states=((Fraction(-3, 2),), (Fraction(-1, 2),), (Fraction(0),), (Fraction(1),), (Fraction(3, 2),)),
        reference_fn=map_oracle(
            lambda s: [
                s[0] / 2 + mpmath.mpf("0.75") if s[0] < -1 else (
                    s[0] / 4 + mpmath.mpf("0.5") if s[0] < 0 else (
                        1 - s[0] / 2 if s[0] < 1 else s[0] / 4 - mpmath.mpf("0.5")
                    )
                )
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_22_router_3d",
        family="cftl-branch-compare",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y, z): "
            "let lo = minimum(x, minimum(y, z)), let hi = maximum(x, maximum(y, z)); "
            "next x = (x + lo) / 2 + 1/4, next y = y - z / 4 if y > z else z - y / 4, next z = (hi - lo) / 2."
        ),
        reference_canonical="""\
system router_3d
format fp64
round rne
state x, y, z
let lo = min(x, min(y, z))
let hi = max(x, max(y, z))
next x = (x + lo) / 2 + 1/4
next y = select(y > z, y - z / 4, z - y / 4)
next z = (hi - lo) / 2
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(1), Fraction(3), Fraction(2)),
            (Fraction(4), Fraction(1), Fraction(2)),
            (Fraction(3), Fraction(2), Fraction(1)),
            (Fraction(2), Fraction(1), Fraction(4)),
        ),
        reference_fn=map_oracle(
            lambda s: [
                (s[0] + min(s[0], s[1], s[2])) / 2 + mpmath.mpf("0.25"),
                s[1] - s[2] / 4 if s[1] > s[2] else s[2] - s[1] / 4,
                (max(s[0], s[1], s[2]) - min(s[0], s[1], s[2])) / 2,
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_23_pown_rootn_switch",
        family="cftl-branch-compare",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0: if x >= 1, next x = integer_root(x, 3) / 2 using the dedicated integer-root built-in; "
            "otherwise next x = integer_power(x + 1/2, 2) using the dedicated integer-power built-in."
        ),
        reference_canonical="""\
system pr_switch
format fp64
round rne
state x
next x = select(x >= 1, rootn(x, 3) / 2, pown(x + 1/2, 2))
step map
""",
        n_steps=4,
        initial_states=((Fraction(2),), (Fraction(1, 2),)),
        reference_fn=map_oracle(lambda s: [mpmath.root(s[0], 3) / 2 if s[0] >= 1 else (s[0] + mpmath.mpf("0.5")) ** 2]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_24_fp128_piecewise",
        family="cftl-branch-compare",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): using the IEEE 754 number-preferring minimum and maximum built-ins, "
            "let lo = minimum_number(x, y), let hi = maximum_number(x, y); "
            "if x <= y then next x = natural_exponential(-lo / 4) else next x = natural_logarithm(hi + 2) / 2; "
            "next y = (lo + hi) / 2."
        ),
        reference_canonical="""\
system fp128_pw
format fp128
round rne
state x, y
let lo = minnum(x, y)
let hi = maxnum(x, y)
next x = select(x <= y, exp(-lo / 4), log(hi + 2) / 2)
next y = (lo + hi) / 2
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(2)), (Fraction(3), Fraction(1)), (Fraction(1), Fraction(1))),
        reference_fn=map_oracle(
            lambda s: [
                mpmath.exp(-min(s[0], s[1]) / 4) if s[0] <= s[1] else mpmath.log(max(s[0], s[1]) + 2) / 2,
                (min(s[0], s[1]) + max(s[0], s[1])) / 2,
            ]
        ),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_bcmp_25_nested_clamp_osc",
        family="cftl-branch-compare",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, v): "
            "let acc = -(x + v / 2) if x > 1/2, else -(x - v / 2) if x < -1/2, otherwise sine(x) - v / 4; "
            "let v_new = minimum(2, maximum(-2, v + acc / 4)); "
            "next x = x + v_new / 4, next v = v_new."
        ),
        reference_canonical="""\
system clamp_osc
format fp64
round rne
state x, v
let acc = select(x > 1/2, -(x + v / 2), select(x < -1/2, -(x - v / 2), sin(x) - v / 4))
let v_new = min(2, max(-2, v + acc / 4))
next x = x + v_new / 4
next v = v_new
step map
""",
        n_steps=5,
        initial_states=(
            (Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(1)),
            (Fraction(4), Fraction(-2)),
            (Fraction(-4), Fraction(2)),
            (Fraction(1, 2), Fraction(0)),
            (Fraction(-1, 2), Fraction(0)),
        ),
        reference_fn=map_oracle(
            lambda s: (lambda vn: [s[0] + vn / 4, vn])(
                min(
                    mpmath.mpf(2),
                    max(
                        mpmath.mpf(-2),
                        s[1] + (
                            -(s[0] + s[1] / 2) if s[0] > mpmath.mpf("0.5") else (
                                -(s[0] - s[1] / 2) if s[0] < mpmath.mpf("-0.5") else mpmath.sin(s[0]) - s[1] / 4
                            )
                        ) / 4,
                    ),
                )
            )
        ),
    ))

    assert len(T) == 25
    return T

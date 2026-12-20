"""25 stratified .cftl tasks in family `cftl-multiblock-mixed` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
import mpmath

from .types import CftlTaskSpec, map_oracle, rk4_oracle


def build_tasks() -> list[CftlTaskSpec]:
    T: list[CftlTaskSpec] = []

    # ---- L1 (6 tasks): fp32/fp64 directed rounding + const/param maps & flows ----
    T.append(CftlTaskSpec(
        task_id="cftl_mix_01_fp32_sin_rdn",
        family="cftl-multiblock-mixed",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 32-bit IEEE 754 floating-point with round-toward-negative-infinity "
            "with state x and constant c = 1/4: next x = sine(x) / 2 + c."
        ),
        reference_canonical="""\
system fp32_sin_rdn
format fp32
round rdn
state x
const c = 1/4
next x = sin(x) / 2 + c
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2),), (Fraction(1),)),
        reference_fn=map_oracle(lambda s: [mpmath.sin(s[0]) / 2 + mpmath.mpf("0.25")]),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_02_fp32_cos_rup",
        family="cftl-multiblock-mixed",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 32-bit IEEE 754 floating-point with round-toward-positive-infinity "
            "with state x and constant c = 1/8: next x = cosine(x) / 2 + c."
        ),
        reference_canonical="""\
system fp32_cos_rup
format fp32
round rup
state x
const c = 1/8
next x = cos(x) / 2 + c
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2),), (Fraction(0),)),
        reference_fn=map_oracle(lambda s: [mpmath.cos(s[0]) / 2 + mpmath.mpf("0.125")]),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_03_fp32_exp_rk4",
        family="cftl-multiblock-mixed",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 32-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x and parameter a = 1/2: dx/dt = natural_exponential(-x / 2) - a * x. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system fp32_exp_rk4
format fp32
round rne
state x
param a = 1/2
d/dt x = exp(-x / 2) - a * x
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(0),), (Fraction(1),)),
        reference_fn=rk4_oracle(lambda s: [mpmath.exp(-s[0] / 2) - mpmath.mpf("0.5") * s[0]], Fraction(1, 8)),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_04_const_param_log",
        family="cftl-multiblock-mixed",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0, constant shift = 3, and parameter scale = 1/2: "
            "next x = scale * natural_logarithm(x + shift)."
        ),
        reference_canonical="""\
system cp_log
format fp64
round rne
state x
const shift = 3
param scale = 1/2
next x = scale * log(x + shift)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(4),)),
        reference_fn=map_oracle(lambda s: [mpmath.mpf("0.5") * mpmath.log(s[0] + 3)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_05_const_minmax",
        family="cftl-multiblock-mixed",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x, constants lo = -1/2 and hi = 3/2: next x = minimum(hi, maximum(lo, x + 1/3))."
        ),
        reference_canonical="""\
system const_clamp
format fp64
round rne
state x
const lo = -1/2, hi = 3/2
next x = min(hi, max(lo, x + 1/3))
step map
""",
        n_steps=4,
        initial_states=((Fraction(-1),), (Fraction(1),)),
        reference_fn=map_oracle(lambda s: [min(mpmath.mpf("1.5"), max(mpmath.mpf("-0.5"), s[0] + mpmath.mpf(1) / 3))]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_06_fp32_rdn_flow",
        family="cftl-multiblock-mixed",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 32-bit IEEE 754 floating-point with round-toward-negative-infinity "
            "with state x and parameter k = 1/3: dx/dt = fused-multiply-add(-k, x, 1). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system fp32_rdn_flow
format fp32
round rdn
state x
param k = 1/3
d/dt x = fma(-k, x, 1)
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(0),), (Fraction(2),)),
        reference_fn=rk4_oracle(lambda s: [-mpmath.mpf(1) / 3 * s[0] + 1], Fraction(1, 8)),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    # ---- L2 (7 tasks): multi-let DAGs mixing arithmetic, trig, exp/log, and select ----
    T.append(CftlTaskSpec(
        task_id="cftl_mix_07_dag_trig_sqrt",
        family="cftl-multiblock-mixed",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: let a = sine(x), let b = cosine(x), let r = square_root(a * a + 2 * b * b + 1); "
            "next x = (a + r) / 2."
        ),
        reference_canonical="""\
system dag_ts
format fp64
round rne
state x
let a = sin(x)
let b = cos(x)
let r = sqrt(a * a + 2 * b * b + 1)
next x = (a + r) / 2
step map
""",
        n_steps=4,
        initial_states=((Fraction(0),), (Fraction(1),)),
        reference_fn=map_oracle(lambda s: [(mpmath.sin(s[0]) + mpmath.sqrt(mpmath.sin(s[0]) ** 2 + 2 * mpmath.cos(s[0]) ** 2 + 1)) / 2]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_08_dag_exp_select",
        family="cftl-multiblock-mixed",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: let e = natural_exponential(-absolute_value(x)), let y = fused-multiply-add(e, 1/2, x / 4); "
            "if x < 1/2 then next x = y + 1/4 else next x = y - 1/4."
        ),
        reference_canonical="""\
system dag_es
format fp64
round rne
state x
let e = exp(-abs(x))
let y = fma(e, 1/2, x / 4)
next x = select(x < 1/2, y + 1/4, y - 1/4)
step map
""",
        n_steps=4,
        initial_states=((Fraction(0),), (Fraction(1),), (Fraction(-1),), (Fraction(1, 2),)),
        reference_fn=map_oracle(
            lambda s: [
                (mpmath.exp(-abs(s[0])) * mpmath.mpf("0.5") + s[0] / 4)
                + (mpmath.mpf("0.25") if s[0] < mpmath.mpf("0.5") else mpmath.mpf("-0.25"))
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_09_dag_log_minmax",
        family="cftl-multiblock-mixed",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: let m = minimum(x, y), let M = maximum(x, y); "
            "next x = natural_logarithm(m + 2) / 2, next y = natural_logarithm(M + 2)."
        ),
        reference_canonical="""\
system dag_lm
format fp64
round rne
state x, y
let m = min(x, y)
let M = max(x, y)
next x = log(m + 2) / 2
next y = log(M + 2)
step map
""",
        n_steps=4,
        initial_states=((Fraction(3), Fraction(1)), (Fraction(1, 2), Fraction(2))),
        reference_fn=map_oracle(lambda s: [mpmath.log(min(s[0], s[1]) + 2) / 2, mpmath.log(max(s[0], s[1]) + 2)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_10_flow_select_drag",
        family="cftl-multiblock-mixed",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, v): let drag = 1/2 if v > 0 else 1/8; "
            "dx/dt = v, dv/dt = -(x + drag * v). Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system sel_drag
format fp64
round rne
state x, v
let drag = select(v > 0, 1/2, 1/8)
d/dt x = v
d/dt v = -(x + drag * v)
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(1)), (Fraction(1), Fraction(-1))),
        reference_fn=rk4_oracle(lambda s: [s[1], -(s[0] + (mpmath.mpf("0.5") if s[1] > 0 else mpmath.mpf("0.125")) * s[1])], Fraction(1, 16)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_11_pown_trig_flow",
        family="cftl-multiblock-mixed",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: dx/dt = cosine(x) - integer_power(x, 3) / 4 using the dedicated integer-power built-in. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system pown_trig
format fp64
round rne
state x
d/dt x = cos(x) - pown(x, 3) / 4
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(0),), (Fraction(1),)),
        reference_fn=rk4_oracle(lambda s: [mpmath.cos(s[0]) - s[0] ** 3 / 4], Fraction(1, 16)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_12_exp2_select_2d",
        family="cftl-multiblock-mixed",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): next x = base2_exponential(-absolute_value(y) / 2) using the dedicated base-2 exponential built-in, "
            "if x >= 1/2 then next y = y / 2 + 1/4 else next y = y / 2 - 1/4."
        ),
        reference_canonical="""\
system exp2_sel2d
format fp64
round rne
state x, y
next x = exp2(-abs(y) / 2)
next y = select(x >= 1/2, y / 2 + 1/4, y / 2 - 1/4)
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(1), Fraction(1)),
            (Fraction(1, 4), Fraction(-1)),
            (Fraction(1, 4), Fraction(-4)),
            (Fraction(1, 2), Fraction(-4)),
        ),
        reference_fn=map_oracle(
            lambda s: [mpmath.power(2, -abs(s[1]) / 2), s[1] / 2 + (mpmath.mpf("0.25") if s[0] >= mpmath.mpf("0.5") else mpmath.mpf("-0.25"))]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_13_rootn_flow",
        family="cftl-multiblock-mixed",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0: dx/dt = 1 - integer_root(x, 3) / 2 using the dedicated integer-root built-in. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system rootn_flow
format fp64
round rne
state x
d/dt x = 1 - rootn(x, 3) / 2
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(8),)),
        reference_fn=rk4_oracle(lambda s: [1 - mpmath.root(s[0], 3) / 2], Fraction(1, 8)),
    ))

    # ---- L3 (7 tasks): fp128 high-precision flows & maps ----
    T.append(CftlTaskSpec(
        task_id="cftl_mix_14_fp128_sin_cos_flow",
        family="cftl-multiblock-mixed",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): dx/dt = sine(y) - x / 4, dy/dt = cosine(x) - y / 4. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system fp128_sc
format fp128
round rne
state x, y
d/dt x = sin(y) - x / 4
d/dt y = cos(x) - y / 4
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(-1, 2)),),
        reference_fn=rk4_oracle(lambda s: [mpmath.sin(s[1]) - s[0] / 4, mpmath.cos(s[0]) - s[1] / 4], Fraction(1, 16)),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_15_fp128_exp_log_map",
        family="cftl-multiblock-mixed",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: next x = natural_exponential(-y / 4) + 1/2, next y = natural_logarithm(x + 2) + 1/4."
        ),
        reference_canonical="""\
system fp128_el
format fp128
round rne
state x, y
next x = exp(-y / 4) + 1/2
next y = log(x + 2) + 1/4
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(2)), (Fraction(3), Fraction(1, 2))),
        reference_fn=map_oracle(lambda s: [mpmath.exp(-s[1] / 4) + mpmath.mpf("0.5"), mpmath.log(s[0] + 2) + mpmath.mpf("0.25")]),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_16_fp128_expm1_flow",
        family="cftl-multiblock-mixed",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0: dx/dt = exp_minus_one(-x / 4) + log_one_plus(x / 2) / 2 "
            "(using the dedicated e^u - 1 and ln(1 + u) built-ins). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system fp128_e1l1
format fp128
round rne
state x
d/dt x = expm1(-x / 4) + log1p(x / 2) / 2
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1),),),
        reference_fn=rk4_oracle(lambda s: [mpmath.expm1(-s[0] / 4) + mpmath.log1p(s[0] / 2) / 2], Fraction(1, 16)),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_17_fp128_pown_rootn",
        family="cftl-multiblock-mixed",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: using the dedicated integer-power and integer-root built-ins, "
            "next x = integer_power(x / 2, 3) + 1/2, next y = integer_root(y + x, 3)."
        ),
        reference_canonical="""\
system fp128_pr
format fp128
round rne
state x, y
next x = pown(x / 2, 3) + 1/2
next y = rootn(y + x, 3)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(2)), (Fraction(2), Fraction(1))),
        reference_fn=map_oracle(lambda s: [(s[0] / 2) ** 3 + mpmath.mpf("0.5"), mpmath.root(s[1] + s[0], 3)]),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_18_fp128_rdn_map",
        family="cftl-multiblock-mixed",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 128-bit IEEE 754 floating-point with round-toward-negative-infinity "
            "with state x: next x = (sine(x) + 1/3) / 2."
        ),
        reference_canonical="""\
system fp128_rdn
format fp128
round rdn
state x
next x = (sin(x) + 1/3) / 2
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2),), (Fraction(-1, 2),)),
        reference_fn=map_oracle(lambda s: [(mpmath.sin(s[0]) + mpmath.mpf(1) / 3) / 2]),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_19_fp128_asin_acos",
        family="cftl-multiblock-mixed",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) in [-1, 1]: next x = arcsine(x / 3) + 1/8, next y = arccosine(y / 3) / 4."
        ),
        reference_canonical="""\
system fp128_aa
format fp128
round rne
state x, y
next x = asin(x / 3) + 1/8
next y = acos(y / 3) / 4
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1, 2)), (Fraction(-1, 2), Fraction(1, 4))),
        reference_fn=map_oracle(lambda s: [mpmath.asin(s[0] / 3) + mpmath.mpf("0.125"), mpmath.acos(s[1] / 3) / 4]),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_20_fp128_exp2_log2",
        family="cftl-multiblock-mixed",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: using the dedicated base-2 exponential and base-2 logarithm built-ins, "
            "next x = base2_exponential(-x / 3), next y = base2_logarithm(y + x + 1) / 2 + 1."
        ),
        reference_canonical="""\
system fp128_b2
format fp128
round rne
state x, y
next x = exp2(-x / 3)
next y = log2(y + x + 1) / 2 + 1
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(2)), (Fraction(2), Fraction(1))),
        reference_fn=map_oracle(lambda s: [mpmath.power(2, -s[0] / 3), mpmath.log(s[1] + s[0] + 1, 2) / 2 + 1]),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    # ---- L4 (5 tasks): fp256 ultra-precision flows & maps ----
    T.append(CftlTaskSpec(
        task_id="cftl_mix_21_fp256_pendulum",
        family="cftl-multiblock-mixed",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 256-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the damped nonlinear pendulum with states (theta, omega), parameters g = 3, b = 1/4: "
            "dtheta/dt = omega, domega/dt = -(g * sine(theta)) - b * omega. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system pend_fp256
format fp256
round rne
state theta, omega
param g = 3, b = 1/4
d/dt theta = omega
d/dt omega = -(g * sin(theta)) - b * omega
step rk4, h = 1/16
""",
        n_steps=3,
        initial_states=((Fraction(1, 2), Fraction(0)),),
        reference_fn=rk4_oracle(lambda s: [s[1], -3 * mpmath.sin(s[0]) - mpmath.mpf("0.25") * s[1]], Fraction(1, 16)),
        rel_tol=1e-30,
        abs_tol=1e-32,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_22_fp256_expm1_log1p",
        family="cftl-multiblock-mixed",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 256-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: "
            "let e = exp_minus_one(x / 8), let l = log_one_plus(y / 4) (using the dedicated e^u - 1 and ln(1 + u) built-ins); "
            "next x = (e + l) / 2 + 1/4, next y = natural_logarithm(2 + e) / 2 + 1/8."
        ),
        reference_canonical="""\
system e1l1_fp256
format fp256
round rne
state x, y
let e = expm1(x / 8)
let l = log1p(y / 4)
next x = (e + l) / 2 + 1/4
next y = log(2 + e) / 2 + 1/8
step map
""",
        n_steps=3,
        initial_states=((Fraction(1, 2), Fraction(1)), (Fraction(1), Fraction(2))),
        reference_fn=map_oracle(
            lambda s: [
                (mpmath.expm1(s[0] / 8) + mpmath.log1p(s[1] / 4)) / 2 + mpmath.mpf("0.25"),
                mpmath.log(2 + mpmath.expm1(s[0] / 8)) / 2 + mpmath.mpf("0.125"),
            ]
        ),
        rel_tol=1e-30,
        abs_tol=1e-32,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_23_fp256_rossler",
        family="cftl-multiblock-mixed",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 256-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 3D Rossler system with states (x, y, z) and parameters a = 1/5, b = 1/5, c = 5: "
            "dx/dt = -(y + z), dy/dt = fused-multiply-add(a, y, x), dz/dt = fused-multiply-add(z, x - c, b). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/32."
        ),
        reference_canonical="""\
system ross_fp256
format fp256
round rne
state x, y, z
param a = 1/5, b = 1/5, c = 5
d/dt x = -(y + z)
d/dt y = fma(a, y, x)
d/dt z = fma(z, x - c, b)
step rk4, h = 1/32
""",
        n_steps=3,
        initial_states=((Fraction(1), Fraction(1), Fraction(1)),),
        reference_fn=rk4_oracle(
            lambda s: [-(s[1] + s[2]), mpmath.mpf("0.2") * s[1] + s[0], s[2] * (s[0] - 5) + mpmath.mpf("0.2")],
            Fraction(1, 32),
        ),
        rel_tol=1e-30,
        abs_tol=1e-32,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_24_fp256_piecewise_trig",
        family="cftl-multiblock-mixed",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 256-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): "
            "let lo = minimum(x, y), let hi = maximum(x, y); "
            "if x < y then next x = sine(lo) + 1/2 else next x = cosine(hi) + 1/4; "
            "next y = (lo + hi) / 2."
        ),
        reference_canonical="""\
system pwtrig_fp256
format fp256
round rne
state x, y
let lo = min(x, y)
let hi = max(x, y)
next x = select(x < y, sin(lo) + 1/2, cos(hi) + 1/4)
next y = (lo + hi) / 2
step map
""",
        n_steps=3,
        initial_states=((Fraction(1, 2), Fraction(3, 2)), (Fraction(2), Fraction(1, 2)), (Fraction(1), Fraction(1))),
        reference_fn=map_oracle(
            lambda s: [
                mpmath.sin(min(s[0], s[1])) + mpmath.mpf("0.5") if s[0] < s[1] else mpmath.cos(max(s[0], s[1])) + mpmath.mpf("0.25"),
                (min(s[0], s[1]) + max(s[0], s[1])) / 2,
            ]
        ),
        rel_tol=1e-30,
        abs_tol=1e-32,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_mix_25_fp256_pown_rootn_flow",
        family="cftl-multiblock-mixed",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 256-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: using the dedicated integer-root and integer-power built-ins, "
            "dx/dt = integer_root(y + 1, 3) - x / 2, "
            "dy/dt = 1 - integer_power(x / 2, 2) - y / 4. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system prflow_fp256
format fp256
round rne
state x, y
d/dt x = rootn(y + 1, 3) - x / 2
d/dt y = 1 - pown(x / 2, 2) - y / 4
step rk4, h = 1/16
""",
        n_steps=3,
        initial_states=((Fraction(1), Fraction(1)),),
        reference_fn=rk4_oracle(
            lambda s: [mpmath.root(s[1] + 1, 3) - s[0] / 2, 1 - (s[0] / 2) ** 2 - s[1] / 4],
            Fraction(1, 16),
        ),
        rel_tol=1e-30,
        abs_tol=1e-32,
    ))

    assert len(T) == 25
    return T

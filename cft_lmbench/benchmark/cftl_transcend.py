"""25 stratified .cftl tasks in family `cftl-transcend-map` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
import mpmath

from .types import CftlTaskSpec, map_oracle


def build_tasks() -> list[CftlTaskSpec]:
    T: list[CftlTaskSpec] = []

    # ---- L1 (6 tasks): single-builtin 1D transcendental maps ----
    T.append(CftlTaskSpec(
        task_id="cftl_tmap_01_circle",
        family="cftl-transcend-map",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x and parameters omega = 1/4, K = 3/4: next x = x + omega - K * sine(x)."
        ),
        reference_canonical="""\
system circle_map
format fp64
round rne
state x
param omega = 1/4, K = 3/4
next x = x + omega - K * sin(x)
step map
""",
        n_steps=5,
        initial_states=((Fraction(1, 2),), (Fraction(1),)),
        reference_fn=map_oracle(lambda s: [s[0] + mpmath.mpf("0.25") - mpmath.mpf("0.75") * mpmath.sin(s[0])]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_02_cosine_fixed",
        family="cftl-transcend-map",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: next x = cosine(x / 2) + x / 4."
        ),
        reference_canonical="""\
system cos_iter
format fp64
round rne
state x
next x = cos(x / 2) + x / 4
step map
""",
        n_steps=5,
        initial_states=((Fraction(1, 2),), (Fraction(3, 2),)),
        reference_fn=map_oracle(lambda s: [mpmath.cos(s[0] / 2) + s[0] / 4]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_03_exp_relax",
        family="cftl-transcend-map",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: next x = (x + natural_exponential(-x)) / 2."
        ),
        reference_canonical="""\
system exp_relax
format fp64
round rne
state x
next x = (x + exp(-x)) / 2
step map
""",
        n_steps=5,
        initial_states=((Fraction(1),), (Fraction(1, 4),)),
        reference_fn=map_oracle(lambda s: [(s[0] + mpmath.exp(-s[0])) / 2]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_04_log_shift",
        family="cftl-transcend-map",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0: next x = natural_logarithm(x + 2) + 1/2."
        ),
        reference_canonical="""\
system log_shift
format fp64
round rne
state x
next x = log(x + 2) + 1/2
step map
""",
        n_steps=5,
        initial_states=((Fraction(1),), (Fraction(3),)),
        reference_fn=map_oracle(lambda s: [mpmath.log(s[0] + 2) + mpmath.mpf("0.5")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_05_expm1_step",
        family="cftl-transcend-map",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: next x = exp_minus_one(x / 4) + 1/4 (using the dedicated e^u - 1 built-in)."
        ),
        reference_canonical="""\
system expm1_map
format fp64
round rne
state x
next x = expm1(x / 4) + 1/4
step map
""",
        n_steps=5,
        initial_states=((Fraction(1, 2),), (Fraction(1),)),
        reference_fn=map_oracle(lambda s: [mpmath.expm1(s[0] / 4) + mpmath.mpf("0.25")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_06_log1p_step",
        family="cftl-transcend-map",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x >= 0: next x = log_one_plus(x) / 2 + 1/2 (using the dedicated ln(1 + u) built-in)."
        ),
        reference_canonical="""\
system log1p_map
format fp64
round rne
state x
next x = log1p(x) / 2 + 1/2
step map
""",
        n_steps=5,
        initial_states=((Fraction(1),), (Fraction(1, 4),)),
        reference_fn=map_oracle(lambda s: [mpmath.log1p(s[0]) / 2 + mpmath.mpf("0.5")]),
    ))

    # ---- L2 (7 tasks): exp2, log2, asin, acos, pown, rootn, 2-builtin 1D ----
    T.append(CftlTaskSpec(
        task_id="cftl_tmap_07_exp2_contraction",
        family="cftl-transcend-map",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: next x = base2_exponential(-x / 2) + 1/4 using the dedicated base-2 exponential built-in."
        ),
        reference_canonical="""\
system exp2_map
format fp64
round rne
state x
next x = exp2(-x / 2) + 1/4
step map
""",
        n_steps=5,
        initial_states=((Fraction(1),), (Fraction(2),)),
        reference_fn=map_oracle(lambda s: [mpmath.power(2, -s[0] / 2) + mpmath.mpf("0.25")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_08_log2_growth",
        family="cftl-transcend-map",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0: next x = base2_logarithm(x + 2) / 2 + 1 using the dedicated base-2 logarithm built-in."
        ),
        reference_canonical="""\
system log2_map
format fp64
round rne
state x
next x = log2(x + 2) / 2 + 1
step map
""",
        n_steps=5,
        initial_states=((Fraction(1),), (Fraction(4),)),
        reference_fn=map_oracle(lambda s: [mpmath.log(s[0] + 2, 2) / 2 + 1]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_09_asin_damped",
        family="cftl-transcend-map",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x in [-1, 1]: next x = arcsine(x / 2) / 2 + 1/8."
        ),
        reference_canonical="""\
system asin_map
format fp64
round rne
state x
next x = asin(x / 2) / 2 + 1/8
step map
""",
        n_steps=5,
        initial_states=((Fraction(1, 2),), (Fraction(-1, 2),)),
        reference_fn=map_oracle(lambda s: [mpmath.asin(s[0] / 2) / 2 + mpmath.mpf("0.125")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_10_acos_contraction",
        family="cftl-transcend-map",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x in [-1, 1]: next x = arccosine(x / 3) / 4."
        ),
        reference_canonical="""\
system acos_map
format fp64
round rne
state x
next x = acos(x / 3) / 4
step map
""",
        n_steps=5,
        initial_states=((Fraction(1, 2),), (Fraction(0),)),
        reference_fn=map_oracle(lambda s: [mpmath.acos(s[0] / 3) / 4]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_11_pown_cube",
        family="cftl-transcend-map",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0: next x = integer_power(x / 2, 3) + 1/2 (using the integer-exponent power built-in with exponent 3)."
        ),
        reference_canonical="""\
system pown_map
format fp64
round rne
state x
next x = pown(x / 2, 3) + 1/2
step map
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(3, 2),)),
        reference_fn=map_oracle(lambda s: [(s[0] / 2) ** 3 + mpmath.mpf("0.5")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_12_rootn_cbrt",
        family="cftl-transcend-map",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x > 0: next x = integer_root(x + 1, 3) (using the integer-degree root built-in with degree 3)."
        ),
        reference_canonical="""\
system rootn_map
format fp64
round rne
state x
next x = rootn(x + 1, 3)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(7),)),
        reference_fn=map_oracle(lambda s: [mpmath.root(s[0] + 1, 3)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_13_ricker_pop",
        family="cftl-transcend-map",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the Ricker population map with state x > 0 and parameter r = 2: "
            "next x = x * natural_exponential(r * (1 - x))."
        ),
        reference_canonical="""\
system ricker
format fp64
round rne
state x
param r = 2
next x = x * exp(r * (1 - x))
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2),), (Fraction(3, 2),)),
        reference_fn=map_oracle(lambda s: [s[0] * mpmath.exp(2 * (1 - s[0]))]),
    ))

    # ---- L3 (7 tasks): 2D coupled transcendental maps ----
    T.append(CftlTaskSpec(
        task_id="cftl_tmap_14_chirikov_standard",
        family="cftl-transcend-map",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the Chirikov standard map with states (q, p) and parameter K = 4/5: "
            "let p_next = p + K * sine(q); next p = p_next, next q = q + p_next."
        ),
        reference_canonical="""\
system chirikov
format fp64
round rne
state q, p
param K = 4/5
let p_next = p + K * sin(q)
next p = p_next
next q = q + p_next
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1, 4)), (Fraction(1), Fraction(-1, 2))),
        reference_fn=map_oracle(lambda s: [s[0] + (s[1] + mpmath.mpf("0.8") * mpmath.sin(s[0])), s[1] + mpmath.mpf("0.8") * mpmath.sin(s[0])]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_15_base2_coupled",
        family="cftl-transcend-map",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) where y > 0: using the dedicated base-2 exponential and base-2 logarithm built-ins, "
            "next x = base2_exponential(-x / 2) + y / 8, next y = base2_logarithm(y + 1 + x / 4) + 1."
        ),
        reference_canonical="""\
system base2_coupled
format fp64
round rne
state x, y
next x = exp2(-x / 2) + y / 8
next y = log2(y + 1 + x / 4) + 1
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(2)), (Fraction(1, 2), Fraction(3))),
        reference_fn=map_oracle(lambda s: [mpmath.power(2, -s[0] / 2) + s[1] / 8, mpmath.log(s[1] + 1 + s[0] / 4, 2) + 1]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_16_invtrig_coupled",
        family="cftl-transcend-map",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) in [-1, 1]: next x = arcsine((x + y) / 4), next y = arccosine((y - x) / 4) / 4."
        ),
        reference_canonical="""\
system invtrig_coupled
format fp64
round rne
state x, y
next x = asin((x + y) / 4)
next y = acos((y - x) / 4) / 4
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1, 2)), (Fraction(-1, 2), Fraction(1, 4))),
        reference_fn=map_oracle(lambda s: [mpmath.asin((s[0] + s[1]) / 4), mpmath.acos((s[1] - s[0]) / 4) / 4]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_17_expm1_log1p_pair",
        family="cftl-transcend-map",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) >= 0: next x = exp_minus_one(y / 8) + 1/4, next y = log_one_plus(x) + 1/4 "
            "(using the dedicated e^u - 1 and ln(1 + u) built-ins)."
        ),
        reference_canonical="""\
system expm1_log1p_pair
format fp64
round rne
state x, y
next x = expm1(y / 8) + 1/4
next y = log1p(x) + 1/4
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1)), (Fraction(2), Fraction(1, 4))),
        reference_fn=map_oracle(lambda s: [mpmath.expm1(s[1] / 8) + mpmath.mpf("0.25"), mpmath.log1p(s[0]) + mpmath.mpf("0.25")]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_18_rot_trig",
        family="cftl-transcend-map",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for nonlinear rotation-contraction on states (x, y): "
            "let theta = (x * x + y * y) / 4, let c = cosine(theta), let s = sine(theta); "
            "next x = (c * x - s * y) * 7/8, next y = (s * x + c * y) * 7/8."
        ),
        reference_canonical="""\
system rot_trig
format fp64
round rne
state x, y
let theta = (x * x + y * y) / 4
let c = cos(theta)
let s = sin(theta)
next x = (c * x - s * y) * 7/8
next y = (s * x + c * y) * 7/8
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(1, 2)), (Fraction(-1, 2), Fraction(1))),
        reference_fn=map_oracle(
            lambda s: [
                (mpmath.cos((s[0] ** 2 + s[1] ** 2) / 4) * s[0] - mpmath.sin((s[0] ** 2 + s[1] ** 2) / 4) * s[1]) * mpmath.mpf("0.875"),
                (mpmath.sin((s[0] ** 2 + s[1] ** 2) / 4) * s[0] + mpmath.cos((s[0] ** 2 + s[1] ** 2) / 4) * s[1]) * mpmath.mpf("0.875"),
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_19_pown_rootn_dual",
        family="cftl-transcend-map",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: using the dedicated integer-power and integer-root built-ins, "
            "next x = integer_power(y / 2, 2) + 1/2, next y = integer_root(x + 2, 3)."
        ),
        reference_canonical="""\
system pown_rootn
format fp64
round rne
state x, y
next x = pown(y / 2, 2) + 1/2
next y = rootn(x + 2, 3)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(2)), (Fraction(3), Fraction(1))),
        reference_fn=map_oracle(lambda s: [(s[1] / 2) ** 2 + mpmath.mpf("0.5"), mpmath.root(s[0] + 2, 3)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_20_sinh_cosh_map",
        family="cftl-transcend-map",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a tanh-like contraction on state x using natural_exponential: "
            "let ep = natural_exponential(x), let em = natural_exponential(-x); "
            "next x = (ep - em) / (ep + em) + 1/4."
        ),
        reference_canonical="""\
system tanh_exp
format fp64
round rne
state x
let ep = exp(x)
let em = exp(-x)
next x = (ep - em) / (ep + em) + 1/4
step map
""",
        n_steps=5,
        initial_states=((Fraction(1, 2),), (Fraction(-1),)),
        reference_fn=map_oracle(lambda s: [(mpmath.exp(s[0]) - mpmath.exp(-s[0])) / (mpmath.exp(s[0]) + mpmath.exp(-s[0])) + mpmath.mpf("0.25")]),
    ))

    # ---- L4 (5 tasks): 3D maps, fp128 precision, deep transcendental compositions ----
    T.append(CftlTaskSpec(
        task_id="cftl_tmap_21_trig_exp_3d",
        family="cftl-transcend-map",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y, z) where z > 0: "
            "let r = square_root(x * x + y * y + 1); "
            "next x = sine(y) / 2 + natural_exponential(-r), "
            "next y = cosine(x) / 2 + natural_logarithm(z + 1) / 4, "
            "next z = (z + r) / 2."
        ),
        reference_canonical="""\
system trig_exp_3d
format fp64
round rne
state x, y, z
let r = sqrt(x * x + y * y + 1)
next x = sin(y) / 2 + exp(-r)
next y = cos(x) / 2 + log(z + 1) / 4
next z = (z + r) / 2
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(-1, 2), Fraction(1)), (Fraction(1), Fraction(1, 4), Fraction(2))),
        reference_fn=map_oracle(
            lambda s: [
                mpmath.sin(s[1]) / 2 + mpmath.exp(-mpmath.sqrt(s[0] ** 2 + s[1] ** 2 + 1)),
                mpmath.cos(s[0]) / 2 + mpmath.log(s[2] + 1) / 4,
                (s[2] + mpmath.sqrt(s[0] ** 2 + s[1] ** 2 + 1)) / 2,
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_22_expm1_fp128",
        family="cftl-transcend-map",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: "
            "let e = exp_minus_one(x / 16), let l = log_one_plus(y / 8) (using the dedicated e^u - 1 and ln(1 + u) built-ins); "
            "next x = (e + l) / 2 + 1/8, next y = natural_logarithm(2 + e) / 2."
        ),
        reference_canonical="""\
system expm1_fp128
format fp128
round rne
state x, y
let e = expm1(x / 16)
let l = log1p(y / 8)
next x = (e + l) / 2 + 1/8
next y = log(2 + e) / 2
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1)), (Fraction(2), Fraction(3, 2))),
        reference_fn=map_oracle(
            lambda s: [
                (mpmath.expm1(s[0] / 16) + mpmath.log1p(s[1] / 8)) / 2 + mpmath.mpf("0.125"),
                mpmath.log(2 + mpmath.expm1(s[0] / 16)) / 2,
            ]
        ),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_23_softplus_chain",
        family="cftl-transcend-map",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 2D softplus-cosine network with states (x, y): "
            "let spx = log_one_plus(natural_exponential(x / 2)), let spy = log_one_plus(natural_exponential(y / 2)) "
            "(using the dedicated ln(1 + u) built-in); "
            "next x = spx / 2 + cosine(y) / 4, next y = spy / 2 + sine(x) / 4."
        ),
        reference_canonical="""\
system softplus_2d
format fp64
round rne
state x, y
let spx = log1p(exp(x / 2))
let spy = log1p(exp(y / 2))
next x = spx / 2 + cos(y) / 4
next y = spy / 2 + sin(x) / 4
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(-1)), (Fraction(0), Fraction(1, 2))),
        reference_fn=map_oracle(
            lambda s: [
                mpmath.log1p(mpmath.exp(s[0] / 2)) / 2 + mpmath.cos(s[1]) / 4,
                mpmath.log1p(mpmath.exp(s[1] / 2)) / 2 + mpmath.sin(s[0]) / 4,
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_24_power_root_composed",
        family="cftl-transcend-map",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) > 0: "
            "using the dedicated integer-power, integer-root, base-2 logarithm, and base-2 exponential built-ins, "
            "let u = integer_power(x / 2, 3) + 1, let v = integer_root(y + 1, 4); "
            "next x = base2_logarithm(u + v) + 1/2, next y = base2_exponential(-v / 2) + u / 4."
        ),
        reference_canonical="""\
system pow_root_comp
format fp64
round rne
state x, y
let u = pown(x / 2, 3) + 1
let v = rootn(y + 1, 4)
next x = log2(u + v) + 1/2
next y = exp2(-v / 2) + u / 4
step map
""",
        n_steps=4,
        initial_states=((Fraction(2), Fraction(1)), (Fraction(1), Fraction(3))),
        reference_fn=map_oracle(
            lambda s: [
                mpmath.log(((s[0] / 2) ** 3 + 1) + mpmath.root(s[1] + 1, 4), 2) + mpmath.mpf("0.5"),
                mpmath.power(2, -mpmath.root(s[1] + 1, 4) / 2) + ((s[0] / 2) ** 3 + 1) / 4,
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_tmap_25_polar_invtrig",
        family="cftl-transcend-map",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (r, phi) where r > 0: "
            "let c = cosine(phi), let s = sine(phi); "
            "next r = natural_logarithm(r + 2) + (c * c) / 4, "
            "next phi = arcsine(s / 2) + arccosine(c / 2) / 4."
        ),
        reference_canonical="""\
system polar_invtrig
format fp64
round rne
state r, phi
let c = cos(phi)
let s = sin(phi)
next r = log(r + 2) + (c * c) / 4
next phi = asin(s / 2) + acos(c / 2) / 4
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(1, 2)), (Fraction(2), Fraction(-1, 4))),
        reference_fn=map_oracle(
            lambda s: [
                mpmath.log(s[0] + 2) + (mpmath.cos(s[1]) ** 2) / 4,
                mpmath.asin(mpmath.sin(s[1]) / 2) + mpmath.acos(mpmath.cos(s[1]) / 2) / 4,
            ]
        ),
    ))

    assert len(T) == 25
    return T

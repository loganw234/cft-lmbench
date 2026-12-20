"""25 stratified .cftl tasks in family `cftl-array-lattice` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
import mpmath

from .types import CftlTaskSpec, map_oracle, rk4_oracle


def build_tasks() -> list[CftlTaskSpec]:
    T: list[CftlTaskSpec] = []

    # ---- L1 (6 tasks): elementwise 3- and 4-element array maps ----
    T.append(CftlTaskSpec(
        task_id="cftl_arr_01_sin_vec3",
        family="cftl-array-lattice",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 3-element state array u[3]: for i in 0..2, next u[i] = sine(u[i]) / 2 + 1/4."
        ),
        reference_canonical="""\
system sin_vec3
format fp64
round rne
state u[3]
next u[i] = sin(u[i]) / 2 + 1/4 for i in 0..2
step map
""",
        n_steps=4,
        initial_states=((Fraction(0), Fraction(1, 2), Fraction(1)), (Fraction(-1, 2), Fraction(1, 4), Fraction(3, 2))),
        reference_fn=map_oracle(lambda s: [mpmath.sin(x) / 2 + mpmath.mpf("0.25") for x in s]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_02_cos_vec4",
        family="cftl-array-lattice",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element state array u[4]: for i in 0..3, next u[i] = cosine(u[i] / 2) / 2."
        ),
        reference_canonical="""\
system cos_vec4
format fp64
round rne
state u[4]
next u[i] = cos(u[i] / 2) / 2 for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2)),
            (Fraction(1), Fraction(0), Fraction(-1, 2), Fraction(2)),
        ),
        reference_fn=map_oracle(lambda s: [mpmath.cos(x / 2) / 2 for x in s]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_03_exp_vec3",
        family="cftl-array-lattice",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 3-element state array u[3]: for i in 0..2, next u[i] = natural_exponential(-u[i]) / 2 + 1/4."
        ),
        reference_canonical="""\
system exp_vec3
format fp64
round rne
state u[3]
next u[i] = exp(-u[i]) / 2 + 1/4 for i in 0..2
step map
""",
        n_steps=4,
        initial_states=((Fraction(0), Fraction(1), Fraction(2)), (Fraction(1, 2), Fraction(3, 2), Fraction(3))),
        reference_fn=map_oracle(lambda s: [mpmath.exp(-x) / 2 + mpmath.mpf("0.25") for x in s]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_04_relu_vec4",
        family="cftl-array-lattice",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element state array u[4]: for i in 0..3, next u[i] = maximum(u[i] / 2 - 1/4, 0)."
        ),
        reference_canonical="""\
system relu_vec4
format fp64
round rne
state u[4]
next u[i] = max(u[i] / 2 - 1/4, 0) for i in 0..3
step map
""",
        n_steps=3,
        initial_states=(
            (Fraction(-1), Fraction(1, 2), Fraction(2), Fraction(4)),
            (Fraction(3), Fraction(-2), Fraction(5), Fraction(1)),
        ),
        reference_fn=map_oracle(lambda s: [max(x / 2 - mpmath.mpf("0.25"), mpmath.mpf(0)) for x in s]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_05_cap_vec3",
        family="cftl-array-lattice",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 3-element state array u[3]: for i in 0..2, next u[i] = minimum(u[i] + 1/2, 2)."
        ),
        reference_canonical="""\
system cap_vec3
format fp64
round rne
state u[3]
next u[i] = min(u[i] + 1/2, 2) for i in 0..2
step map
""",
        n_steps=3,
        initial_states=((Fraction(0), Fraction(1), Fraction(2)), (Fraction(-1), Fraction(0), Fraction(1, 2))),
        reference_fn=map_oracle(lambda s: [min(x + mpmath.mpf("0.5"), mpmath.mpf(2)) for x in s]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_06_select_vec4",
        family="cftl-array-lattice",
        difficulty="L1",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element state array u[4]: for i in 0..3, if u[i] < 1 then next u[i] = u[i] + 1/2 else next u[i] = u[i] / 2."
        ),
        reference_canonical="""\
system sel_vec4
format fp64
round rne
state u[4]
next u[i] = select(u[i] < 1, u[i] + 1/2, u[i] / 2) for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3)),
            (Fraction(2), Fraction(0), Fraction(5, 2), Fraction(1, 4)),
        ),
        reference_fn=map_oracle(lambda s: [x + mpmath.mpf("0.5") if x < 1 else x / 2 for x in s]),
    ))

    # ---- L2 (7 tasks): cyclic nearest-neighbor coupled maps ----
    T.append(CftlTaskSpec(
        task_id="cftl_arr_07_cyclic_sin_ring",
        family="cftl-array-lattice",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element cyclic state array u[4] and parameter eps = 1/4: "
            "for i in 0..3, next u[i] = u[i] / 2 + eps * (sine(u[i+1]) + sine(u[i-1]))."
        ),
        reference_canonical="""\
system cyc_sin4
format fp64
round rne
state u[4] cyclic
param eps = 1/4
next u[i] = u[i] / 2 + eps * (sin(u[i+1]) + sin(u[i-1])) for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(-1, 2)),
            (Fraction(1), Fraction(-1, 4), Fraction(0), Fraction(3, 2)),
        ),
        reference_fn=map_oracle(lambda s: [s[i] / 2 + mpmath.mpf("0.25") * (mpmath.sin(s[(i + 1) % 4]) + mpmath.sin(s[(i - 1) % 4])) for i in range(4)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_08_cyclic_max_diff",
        family="cftl-array-lattice",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element cyclic state array u[4]: "
            "for i in 0..3, next u[i] = (u[i] + maximum(u[i-1], u[i+1])) / 2."
        ),
        reference_canonical="""\
system cyc_max4
format fp64
round rne
state u[4] cyclic
next u[i] = (u[i] + max(u[i-1], u[i+1])) / 2 for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(1), Fraction(4), Fraction(0), Fraction(2)),
            (Fraction(3), Fraction(0), Fraction(5), Fraction(1)),
        ),
        reference_fn=map_oracle(lambda s: [(s[i] + max(s[(i - 1) % 4], s[(i + 1) % 4])) / 2 for i in range(4)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_09_cyclic_min_smooth",
        family="cftl-array-lattice",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element cyclic state array u[4]: "
            "for i in 0..3, next u[i] = minimum(u[i], (u[i-1] + u[i+1]) / 2) + 1/4."
        ),
        reference_canonical="""\
system cyc_min4
format fp64
round rne
state u[4] cyclic
next u[i] = min(u[i], (u[i-1] + u[i+1]) / 2) + 1/4 for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(3), Fraction(1), Fraction(2), Fraction(0)),
            (Fraction(0), Fraction(4), Fraction(1), Fraction(5)),
        ),
        reference_fn=map_oracle(lambda s: [min(s[i], (s[(i - 1) % 4] + s[(i + 1) % 4]) / 2) + mpmath.mpf("0.25") for i in range(4)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_10_cyclic_exp_couple",
        family="cftl-array-lattice",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element cyclic state array u[4]: "
            "for i in 0..3, next u[i] = (u[i] + natural_exponential(-absolute_value(u[i+1] - u[i]))) / 2."
        ),
        reference_canonical="""\
system cyc_exp4
format fp64
round rne
state u[4] cyclic
next u[i] = (u[i] + exp(-abs(u[i+1] - u[i]))) / 2 for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(0), Fraction(1), Fraction(1, 2), Fraction(2)),
            (Fraction(2), Fraction(0), Fraction(3), Fraction(1)),
        ),
        reference_fn=map_oracle(lambda s: [(s[i] + mpmath.exp(-abs(s[(i + 1) % 4] - s[i]))) / 2 for i in range(4)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_11_cyclic_cos_phase",
        family="cftl-array-lattice",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 5-element cyclic state array u[5]: "
            "for i in 0..4, next u[i] = u[i] / 2 + cosine(u[i+1] - u[i-1]) / 4."
        ),
        reference_canonical="""\
system cyc_cos5
format fp64
round rne
state u[5] cyclic
next u[i] = u[i] / 2 + cos(u[i+1] - u[i-1]) / 4 for i in 0..4
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(-1, 2), Fraction(1, 4)),
            (Fraction(1), Fraction(0), Fraction(-1, 2), Fraction(3, 4), Fraction(2)),
        ),
        reference_fn=map_oracle(lambda s: [s[i] / 2 + mpmath.cos(s[(i + 1) % 5] - s[(i - 1) % 5]) / 4 for i in range(5)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_12_cyclic_thresh",
        family="cftl-array-lattice",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element cyclic state array u[4]: "
            "for i in 0..3, if u[i] < u[i+1] then next u[i] = (u[i] + u[i+1]) / 2 else next u[i] = u[i] * 3/4."
        ),
        reference_canonical="""\
system cyc_thr4
format fp64
round rne
state u[4] cyclic
next u[i] = select(u[i] < u[i+1], (u[i] + u[i+1]) / 2, u[i] * 3/4) for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(1), Fraction(3), Fraction(2), Fraction(4)),
            (Fraction(5), Fraction(1), Fraction(4), Fraction(2)),
        ),
        reference_fn=map_oracle(lambda s: [(s[i] + s[(i + 1) % 4]) / 2 if s[i] < s[(i + 1) % 4] else s[i] * mpmath.mpf("0.75") for i in range(4)]),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_13_noncyclic_bc",
        family="cftl-array-lattice",
        difficulty="L2",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a non-cyclic 4-element state array u[4] with fixed boundary updates: "
            "next u[0] = maximum(u[0] / 2, 0), next u[3] = minimum(u[3] / 2 + 1, 2), "
            "and for interior indices i in 1..2, next u[i] = (u[i-1] + 2 * u[i] + u[i+1]) / 4."
        ),
        reference_canonical="""\
system bc_vec4
format fp64
round rne
state u[4]
next u[0] = max(u[0] / 2, 0)
next u[3] = min(u[3] / 2 + 1, 2)
next u[i] = (u[i-1] + 2 * u[i] + u[i+1]) / 4 for i in 1..2
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(-1), Fraction(1), Fraction(2), Fraction(4)),
            (Fraction(2), Fraction(1), Fraction(2), Fraction(0)),
        ),
        reference_fn=map_oracle(
            lambda s: [
                max(s[0] / 2, mpmath.mpf(0)),
                (s[0] + 2 * s[1] + s[2]) / 4,
                (s[1] + 2 * s[2] + s[3]) / 4,
                min(s[3] / 2 + 1, mpmath.mpf(2)),
            ]
        ),
    ))

    # ---- L3 (7 tasks): cyclic lattice ODE flows with rk4 ----
    T.append(CftlTaskSpec(
        task_id="cftl_arr_14_kuramoto_ring4",
        family="cftl-array-lattice",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-oscillator cyclic Kuramoto ring with a 4-element periodic state array theta[4] and parameter K = 1/2: "
            "for i in 0..3, dtheta[i]/dt = K * (sine(theta[i+1] - theta[i]) + sine(theta[i-1] - theta[i])). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system kuramoto4
format fp64
round rne
state theta[4] cyclic
param K = 1/2
d/dt theta[i] = K * (sin(theta[i+1] - theta[i]) + sin(theta[i-1] - theta[i])) for i in 0..3
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(0), Fraction(1, 2), Fraction(1), Fraction(-1, 4)),),
        reference_fn=rk4_oracle(
            lambda s: [mpmath.mpf("0.5") * (mpmath.sin(s[(i + 1) % 4] - s[i]) + mpmath.sin(s[(i - 1) % 4] - s[i])) for i in range(4)],
            Fraction(1, 8),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_15_heat_fma_ring4",
        family="cftl-array-lattice",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-node cyclic nonlinear heat ring with a 4-element periodic state array u[4] and parameters D = 1/2, r = 1/4: "
            "for i in 0..3, du[i]/dt = fused-multiply-add(D, u[i+1] - 2 * u[i] + u[i-1], -(r * u[i] * u[i])). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system heat_ring4
format fp64
round rne
state u[4] cyclic
param D = 1/2, r = 1/4
d/dt u[i] = fma(D, u[i+1] - 2 * u[i] + u[i-1], -(r * u[i] * u[i])) for i in 0..3
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(2), Fraction(0), Fraction(1), Fraction(1, 2)),),
        reference_fn=rk4_oracle(
            lambda s: [mpmath.mpf("0.5") * (s[(i + 1) % 4] - 2 * s[i] + s[(i - 1) % 4]) - mpmath.mpf("0.25") * s[i] ** 2 for i in range(4)],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_16_toda_rk4_3",
        family="cftl-array-lattice",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 3-particle cyclic Toda lattice with 3-element periodic state arrays q[3] and p[3]: "
            "for i in 0..2, dq[i]/dt = p[i], dp[i]/dt = natural_exponential(q[i-1] - q[i]) - natural_exponential(q[i] - q[i+1]). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system toda_rk4
format fp64
round rne
state q[3] cyclic, p[3] cyclic
d/dt q[i] = p[i] for i in 0..2
d/dt p[i] = exp(q[i-1] - q[i]) - exp(q[i] - q[i+1]) for i in 0..2
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(0), Fraction(-1, 2), Fraction(0), Fraction(1, 4), Fraction(-1, 4)),),
        reference_fn=rk4_oracle(
            lambda s: [
                s[3], s[4], s[5],
                mpmath.exp(s[2] - s[0]) - mpmath.exp(s[0] - s[1]),
                mpmath.exp(s[0] - s[1]) - mpmath.exp(s[1] - s[2]),
                mpmath.exp(s[1] - s[2]) - mpmath.exp(s[2] - s[0]),
            ],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_17_clamped_consensus",
        family="cftl-array-lattice",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-agent saturated consensus flow with a 4-element periodic state array x[4]: "
            "for i in 0..3, dx[i]/dt = minimum(1, maximum(-1, x[i+1] - x[i])) + minimum(1, maximum(-1, x[i-1] - x[i])). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system sat_cons4
format fp64
round rne
state x[4] cyclic
d/dt x[i] = min(1, max(-1, x[i+1] - x[i])) + min(1, max(-1, x[i-1] - x[i])) for i in 0..3
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(0), Fraction(3), Fraction(1), Fraction(-2)),),
        reference_fn=rk4_oracle(
            lambda s: [
                min(mpmath.mpf(1), max(mpmath.mpf(-1), s[(i + 1) % 4] - s[i]))
                + min(mpmath.mpf(1), max(mpmath.mpf(-1), s[(i - 1) % 4] - s[i]))
                for i in range(4)
            ],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_18_wave_damped3",
        family="cftl-array-lattice",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 3-node damped cyclic spring chain with 3-element periodic state arrays q[3] and v[3] and parameters k = 2, d = 1/4: "
            "for i in 0..2, dq[i]/dt = v[i], dv[i]/dt = fused-multiply-add(k, q[i+1] - 2 * q[i] + q[i-1], -(d * v[i])). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system wave_damped3
format fp64
round rne
state q[3] cyclic, v[3] cyclic
param k = 2, d = 1/4
d/dt q[i] = v[i] for i in 0..2
d/dt v[i] = fma(k, q[i+1] - 2 * q[i] + q[i-1], -(d * v[i])) for i in 0..2
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(0), Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(0)),),
        reference_fn=rk4_oracle(
            lambda s: [
                s[3], s[4], s[5],
                2 * (s[1] - 2 * s[0] + s[2]) - mpmath.mpf("0.25") * s[3],
                2 * (s[2] - 2 * s[1] + s[0]) - mpmath.mpf("0.25") * s[4],
                2 * (s[0] - 2 * s[2] + s[1]) - mpmath.mpf("0.25") * s[5],
            ],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_19_lorenz96_4",
        family="cftl-array-lattice",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-variable cyclic Lorenz-96 model with a 4-element periodic state array x[4] and forcing F = 4: "
            "for i in 0..3, dx[i]/dt = fused-multiply-add(x[i+1] - x[i-2], x[i-1], F - x[i]). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/32."
        ),
        reference_canonical="""\
system lorenz96_4
format fp64
round rne
state x[4] cyclic
param F = 4
d/dt x[i] = fma(x[i+1] - x[i-2], x[i-1], F - x[i]) for i in 0..3
step rk4, h = 1/32
""",
        n_steps=4,
        initial_states=((Fraction(4), Fraction(4), Fraction(4), Fraction(9, 2)),),
        reference_fn=rk4_oracle(
            lambda s: [(s[(i + 1) % 4] - s[(i - 2) % 4]) * s[(i - 1) % 4] + 4 - s[i] for i in range(4)],
            Fraction(1, 32),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_20_log_ring4",
        family="cftl-array-lattice",
        difficulty="L3",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 4-element cyclic state array u[4] > 0: "
            "for i in 0..3, next u[i] = (natural_logarithm(u[i] + 1) + natural_logarithm(u[i+1] + 1)) / 2 + 1/2."
        ),
        reference_canonical="""\
system log_ring4
format fp64
round rne
state u[4] cyclic
next u[i] = (log(u[i] + 1) + log(u[i+1] + 1)) / 2 + 1/2 for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(1), Fraction(2), Fraction(3), Fraction(1, 2)),
            (Fraction(3), Fraction(1, 2), Fraction(1), Fraction(4)),
        ),
        reference_fn=map_oracle(
            lambda s: [(mpmath.log(s[i] + 1) + mpmath.log(s[(i + 1) % 4] + 1)) / 2 + mpmath.mpf("0.5") for i in range(4)]
        ),
    ))

    # ---- L4 (5 tasks): multi-field 2-array cyclic lattices & fp128 lattices ----
    T.append(CftlTaskSpec(
        task_id="cftl_arr_21_dual_field_map",
        family="cftl-array-lattice",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 2-field 4-site cyclic lattice with 4-element periodic state arrays u[4] and v[4]: "
            "for i in 0..3, next u[i] = u[i] / 2 + sine(v[i+1] - v[i-1]) / 4, "
            "next v[i] = v[i] / 2 + cosine(u[i]) / 4."
        ),
        reference_canonical="""\
system dual_lat4
format fp64
round rne
state u[4] cyclic, v[4] cyclic
next u[i] = u[i] / 2 + sin(v[i+1] - v[i-1]) / 4 for i in 0..3
next v[i] = v[i] / 2 + cos(u[i]) / 4 for i in 0..3
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(1, 2), Fraction(0), Fraction(-1, 2), Fraction(1), Fraction(0), Fraction(1, 2), Fraction(1), Fraction(-1, 4)),
            (Fraction(1), Fraction(1, 2), Fraction(0), Fraction(-1, 2), Fraction(1, 4), Fraction(-1, 2), Fraction(0), Fraction(1)),
        ),
        reference_fn=map_oracle(
            lambda s: [
                *[s[i] / 2 + mpmath.sin(s[4 + (i + 1) % 4] - s[4 + (i - 1) % 4]) / 4 for i in range(4)],
                *[s[4 + i] / 2 + mpmath.cos(s[i]) / 4 for i in range(4)],
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_22_gray_scott_ring4",
        family="cftl-array-lattice",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-site cyclic reaction-diffusion ring with 4-element periodic state arrays u[4] and v[4] and parameters Du = 1/4, Dv = 1/8, F = 1/20, k = 1/16: "
            "for i in 0..3, du[i]/dt = fused-multiply-add(Du, u[i+1] - 2 * u[i] + u[i-1], -(u[i] * v[i] * v[i]) + F * (1 - u[i])), "
            "dv[i]/dt = fused-multiply-add(Dv, v[i+1] - 2 * v[i] + v[i-1], u[i] * v[i] * v[i] - (F + k) * v[i]). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system gs_ring4
format fp64
round rne
state u[4] cyclic, v[4] cyclic
param Du = 1/4, Dv = 1/8, F = 1/20, k = 1/16
d/dt u[i] = fma(Du, u[i+1] - 2 * u[i] + u[i-1], -(u[i] * v[i] * v[i]) + F * (1 - u[i])) for i in 0..3
d/dt v[i] = fma(Dv, v[i+1] - 2 * v[i] + v[i-1], u[i] * v[i] * v[i] - (F + k) * v[i]) for i in 0..3
step rk4, h = 1/16
""",
        n_steps=3,
        initial_states=((Fraction(1), Fraction(4, 5), Fraction(1), Fraction(9, 10), Fraction(0), Fraction(1, 4), Fraction(1, 10), Fraction(1, 5)),),
        reference_fn=rk4_oracle(
            lambda s: [
                *[mpmath.mpf("0.25") * (s[(i + 1) % 4] - 2 * s[i] + s[(i - 1) % 4]) - s[i] * s[4 + i] ** 2 + mpmath.mpf("0.05") * (1 - s[i]) for i in range(4)],
                *[mpmath.mpf("0.125") * (s[4 + (i + 1) % 4] - 2 * s[4 + i] + s[4 + (i - 1) % 4]) + s[i] * s[4 + i] ** 2 - (mpmath.mpf("0.05") + mpmath.mpf("0.0625")) * s[4 + i] for i in range(4)],
            ],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_23_kuramoto_fp128",
        family="cftl-array-lattice",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-node cyclic phase ring with a 4-element periodic state array phi[4] and parameter K = 3/4: "
            "for i in 0..3, dphi[i]/dt = K * sine(phi[i+1] - phi[i]) - phi[i] / 8. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system kura_fp128
format fp128
round rne
state phi[4] cyclic
param K = 3/4
d/dt phi[i] = K * sin(phi[i+1] - phi[i]) - phi[i] / 8 for i in 0..3
step rk4, h = 1/16
""",
        n_steps=3,
        initial_states=((Fraction(0), Fraction(1, 2), Fraction(1), Fraction(-1, 2)),),
        reference_fn=rk4_oracle(
            lambda s: [mpmath.mpf("0.75") * mpmath.sin(s[(i + 1) % 4] - s[i]) - s[i] / 8 for i in range(4)],
            Fraction(1, 16),
        ),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_24_piecewise_lattice5",
        family="cftl-array-lattice",
        difficulty="L4",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with a 5-element cyclic state array u[5]: "
            "for i in 0..4, if u[i] < (u[i-1] + u[i+1]) / 2 then next u[i] = minimum(2, u[i] + 1/4) "
            "else next u[i] = maximum(-2, u[i] - 1/4)."
        ),
        reference_canonical="""\
system pw_lat5
format fp64
round rne
state u[5] cyclic
next u[i] = select(u[i] < (u[i-1] + u[i+1]) / 2, min(2, u[i] + 1/4), max(-2, u[i] - 1/4)) for i in 0..4
step map
""",
        n_steps=4,
        initial_states=(
            (Fraction(0), Fraction(2), Fraction(-1), Fraction(1), Fraction(3, 2)),
            (Fraction(2), Fraction(5), Fraction(2), Fraction(5), Fraction(2)),
            (Fraction(-2), Fraction(-5), Fraction(-2), Fraction(-5), Fraction(-2)),
        ),
        reference_fn=map_oracle(
            lambda s: [
                min(mpmath.mpf(2), s[i] + mpmath.mpf("0.25"))
                if s[i] < (s[(i - 1) % 5] + s[(i + 1) % 5]) / 2
                else max(mpmath.mpf(-2), s[i] - mpmath.mpf("0.25"))
                for i in range(5)
            ]
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_arr_25_sine_gordon4",
        family="cftl-array-lattice",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a 4-site cyclic damped discrete sine-Gordon chain with 4-element periodic state arrays q[4] and p[4] and parameters c = 1/2, d = 1/8: "
            "for i in 0..3, dq[i]/dt = p[i], dp[i]/dt = c * (q[i+1] - 2 * q[i] + q[i-1]) - sine(q[i]) - d * p[i]. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system sine_gordon4
format fp64
round rne
state q[4] cyclic, p[4] cyclic
param c = 1/2, d = 1/8
d/dt q[i] = p[i] for i in 0..3
d/dt p[i] = c * (q[i+1] - 2 * q[i] + q[i-1]) - sin(q[i]) - d * p[i] for i in 0..3
step rk4, h = 1/16
""",
        n_steps=3,
        initial_states=((Fraction(1, 2), Fraction(0), Fraction(-1, 2), Fraction(1, 4), Fraction(0), Fraction(1, 4), Fraction(0), Fraction(-1, 4)),),
        reference_fn=rk4_oracle(
            lambda s: [
                s[4], s[5], s[6], s[7],
                *[mpmath.mpf("0.5") * (s[(i + 1) % 4] - 2 * s[i] + s[(i - 1) % 4]) - mpmath.sin(s[i]) - mpmath.mpf("0.125") * s[4 + i] for i in range(4)],
            ],
            Fraction(1, 16),
        ),
    ))

    assert len(T) == 25
    return T

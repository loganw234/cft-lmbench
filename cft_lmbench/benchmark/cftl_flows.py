"""25 stratified .cftl tasks in family `cftl-flow-rk4` (L1:6, L2:7, L3:7, L4:5)."""

from __future__ import annotations

from fractions import Fraction
import mpmath

from .types import CftlTaskSpec, rk4_oracle


def build_tasks() -> list[CftlTaskSpec]:
    T: list[CftlTaskSpec] = []

    # ---- L1 (6 tasks): 1D/2D flows with rk4 + 1 builtin ----
    T.append(CftlTaskSpec(
        task_id="cftl_flow_01_damped_osc",
        family="cftl-flow-rk4",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the damped harmonic oscillator with states (x, v), parameters k = 3/2 and c = 1/4: "
            "dx/dt = v, dv/dt = fused-multiply-add(-k, x, -(c * v)). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system damped_osc
format fp64
round rne
state x, v
param k = 3/2, c = 1/4
d/dt x = v
d/dt v = fma(-k, x, -(c * v))
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(0)), (Fraction(-1, 2), Fraction(3, 2))),
        reference_fn=rk4_oracle(lambda s: [s[1], -mpmath.mpf("1.5") * s[0] - mpmath.mpf("0.25") * s[1]], Fraction(1, 16)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_02_exp_forcing",
        family="cftl-flow-rk4",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for state x and parameter a = 1/4: dx/dt = natural_exponential(-x) - a * x. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system exp_forcing
format fp64
round rne
state x
param a = 1/4
d/dt x = exp(-x) - a * x
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(0),), (Fraction(1),)),
        reference_fn=rk4_oracle(lambda s: [mpmath.exp(-s[0]) - mpmath.mpf("0.25") * s[0]], Fraction(1, 8)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_03_gompertz",
        family="cftl-flow-rk4",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for Gompertz growth with state x > 0 and parameters r = 1/2, K = 4: "
            "dx/dt = -(r * x * natural_logarithm(x / K)). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system gompertz
format fp64
round rne
state x
param r = 1/2, K = 4
d/dt x = -(r * x * log(x / K))
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(2),)),
        reference_fn=rk4_oracle(lambda s: [-mpmath.mpf("0.5") * s[0] * mpmath.log(s[0] / 4)], Fraction(1, 8)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_04_sine_relax",
        family="cftl-flow-rk4",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for state x and parameter w = 3/4: dx/dt = sine(x) - w * x. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system sine_relax
format fp64
round rne
state x
param w = 3/4
d/dt x = sin(x) - w * x
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(1, 2),), (Fraction(3, 2),)),
        reference_fn=rk4_oracle(lambda s: [mpmath.sin(s[0]) - mpmath.mpf("0.75") * s[0]], Fraction(1, 8)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_05_cos_drift",
        family="cftl-flow-rk4",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for state x: dx/dt = cosine(x) - x / 3. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system cos_drift
format fp64
round rne
state x
d/dt x = cos(x) - x / 3
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(0),), (Fraction(1),)),
        reference_fn=rk4_oracle(lambda s: [mpmath.cos(s[0]) - s[0] / 3], Fraction(1, 8)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_06_sqrt_drain",
        family="cftl-flow-rk4",
        difficulty="L1",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for Torricelli tank drainage with state x > 0 and parameter k = 1/2: "
            "dx/dt = 1 - k * square_root(x). Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system sqrt_drain
format fp64
round rne
state x
param k = 1/2
d/dt x = 1 - k * sqrt(x)
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(9),)),
        reference_fn=rk4_oracle(lambda s: [1 - mpmath.mpf("0.5") * mpmath.sqrt(s[0])], Fraction(1, 8)),
    ))

    # ---- L2 (7 tasks): 2D nonlinear flows ----
    T.append(CftlTaskSpec(
        task_id="cftl_flow_07_pendulum",
        family="cftl-flow-rk4",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the nonlinear damped pendulum with states (theta, omega), parameters g = 9/2 and b = 1/5: "
            "dtheta/dt = omega, domega/dt = -(g * sine(theta)) - b * omega. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system pendulum
format fp64
round rne
state theta, omega
param g = 9/2, b = 1/5
d/dt theta = omega
d/dt omega = -(g * sin(theta)) - b * omega
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(0)), (Fraction(1), Fraction(-1, 2))),
        reference_fn=rk4_oracle(lambda s: [s[1], -mpmath.mpf("4.5") * mpmath.sin(s[0]) - mpmath.mpf("0.2") * s[1]], Fraction(1, 16)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_08_vanderpol",
        family="cftl-flow-rk4",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the Van der Pol oscillator with states (x, y) and parameter mu = 3/2: "
            "dx/dt = y, dy/dt = fused-multiply-add(mu * (1 - x * x), y, -x). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system vanderpol
format fp64
round rne
state x, y
param mu = 3/2
d/dt x = y
d/dt y = fma(mu * (1 - x * x), y, -x)
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(0)), (Fraction(1, 2), Fraction(1))),
        reference_fn=rk4_oracle(lambda s: [s[1], mpmath.mpf("1.5") * (1 - s[0] * s[0]) * s[1] - s[0]], Fraction(1, 16)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_09_lotka_volterra",
        family="cftl-flow-rk4",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the Lotka-Volterra system with states (x, y) and parameters a = 3/2, b = 1, c = 1, d = 1/2: "
            "dx/dt = fused-multiply-add(a, x, -(b * x * y)), dy/dt = fused-multiply-add(d * x, y, -(c * y)). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system lotka
format fp64
round rne
state x, y
param a = 3/2, b = 1, c = 1, d = 1/2
d/dt x = fma(a, x, -(b * x * y))
d/dt y = fma(d * x, y, -(c * y))
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(2), Fraction(1)), (Fraction(1), Fraction(3, 2))),
        reference_fn=rk4_oracle(
            lambda s: [mpmath.mpf("1.5") * s[0] - s[0] * s[1], mpmath.mpf("0.5") * s[0] * s[1] - s[1]],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_10_trig_coupled",
        family="cftl-flow-rk4",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for coupled phase-amplitude flow with states (x, y): "
            "dx/dt = cosine(y) - x / 2, dy/dt = sine(x) - y / 4. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system trig_coupled
format fp64
round rne
state x, y
d/dt x = cos(y) - x / 2
d/dt y = sin(x) - y / 4
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1, 4)), (Fraction(1), Fraction(-1, 2))),
        reference_fn=rk4_oracle(lambda s: [mpmath.cos(s[1]) - s[0] / 2, mpmath.sin(s[0]) - s[1] / 4], Fraction(1, 8)),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_11_duffing_drag",
        family="cftl-flow-rk4",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a quadratic-drag Duffing oscillator with states (x, v) and parameters a = 1, b = 1/2, d = 1/4: "
            "dx/dt = v, dv/dt = -(a * x) - b * x * x * x - d * v * absolute_value(v). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system duffing_drag
format fp64
round rne
state x, v
param a = 1, b = 1/2, d = 1/4
d/dt x = v
d/dt v = -(a * x) - b * x * x * x - d * v * abs(v)
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(1, 2)), (Fraction(-1), Fraction(1)), (Fraction(1), Fraction(-1))),
        reference_fn=rk4_oracle(
            lambda s: [s[1], -s[0] - mpmath.mpf("0.5") * s[0] ** 3 - mpmath.mpf("0.25") * s[1] * abs(s[1])],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_12_fitzhugh_nagumo",
        family="cftl-flow-rk4",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for FitzHugh-Nagumo excitable dynamics with states (v, w), parameters a = 7/10, b = 4/5, eps = 1/10, I = 1/2: "
            "dv/dt = v - (v * v * v) / 3 - w + I, dw/dt = eps * fused-multiply-add(-b, w, v + a). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system fhn
format fp64
round rne
state v, w
param a = 7/10, b = 4/5, eps = 1/10, I = 1/2
d/dt v = v - (v * v * v) / 3 - w + I
d/dt w = eps * fma(-b, w, v + a)
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(0), Fraction(0)), (Fraction(1), Fraction(1, 2))),
        reference_fn=rk4_oracle(
            lambda s: [s[0] - s[0] ** 3 / 3 - s[1] + mpmath.mpf("0.5"), mpmath.mpf("0.1") * (s[0] + mpmath.mpf("0.7") - mpmath.mpf("0.8") * s[1])],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_13_brusselator",
        family="cftl-flow-rk4",
        difficulty="L2",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the Brusselator chemical oscillator with states (x, y), parameters A = 1, B = 3/2: "
            "let x2y = x * x * y; dx/dt = A + x2y - (B + 1) * x, dy/dt = fused-multiply-add(B, x, -x2y). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system brusselator
format fp64
round rne
state x, y
param A = 1, B = 3/2
let x2y = x * x * y
d/dt x = A + x2y - (B + 1) * x
d/dt y = fma(B, x, -x2y)
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(1)), (Fraction(3, 2), Fraction(1, 2))),
        reference_fn=rk4_oracle(
            lambda s: [1 + s[0] * s[0] * s[1] - mpmath.mpf("2.5") * s[0], mpmath.mpf("1.5") * s[0] - s[0] * s[0] * s[1]],
            Fraction(1, 16),
        ),
    ))

    # ---- L3 (7 tasks): 3D/4D systems & coupled dynamics ----
    T.append(CftlTaskSpec(
        task_id="cftl_flow_14_rossler",
        family="cftl-flow-rk4",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the Rossler 3D system with states (x, y, z) and parameters a = 1/5, b = 1/5, c = 57/10: "
            "dx/dt = -(y + z), dy/dt = fused-multiply-add(a, y, x), dz/dt = fused-multiply-add(z, x - c, b). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/32."
        ),
        reference_canonical="""\
system rossler3d
format fp64
round rne
state x, y, z
param a = 1/5, b = 1/5, c = 57/10
d/dt x = -(y + z)
d/dt y = fma(a, y, x)
d/dt z = fma(z, x - c, b)
step rk4, h = 1/32
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(1), Fraction(1)), (Fraction(-1), Fraction(2), Fraction(1, 2))),
        reference_fn=rk4_oracle(
            lambda s: [-(s[1] + s[2]), mpmath.mpf("0.2") * s[1] + s[0], s[2] * (s[0] - mpmath.mpf("5.7")) + mpmath.mpf("0.2")],
            Fraction(1, 32),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_15_kepler2d",
        family="cftl-flow-rk4",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for 2D central-force motion with states (x, y, vx, vy): "
            "let r2 = x * x + y * y, let r = square_root(r2), let inv_r3 = 1 / (r2 * r); "
            "dx/dt = vx, dy/dt = vy, dvx/dt = -(x * inv_r3), dvy/dt = -(y * inv_r3). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system kepler2d
format fp64
round rne
state x, y, vx, vy
let r2 = x * x + y * y
let r = sqrt(r2)
let inv_r3 = 1 / (r2 * r)
d/dt x = vx
d/dt y = vy
d/dt vx = -(x * inv_r3)
d/dt vy = -(y * inv_r3)
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(0), Fraction(0), Fraction(1)),),
        reference_fn=rk4_oracle(
            lambda s: [
                s[2], s[3],
                -s[0] / ((s[0] * s[0] + s[1] * s[1]) * mpmath.sqrt(s[0] * s[0] + s[1] * s[1])),
                -s[1] / ((s[0] * s[0] + s[1] * s[1]) * mpmath.sqrt(s[0] * s[0] + s[1] * s[1])),
            ],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_16_thomas3d",
        family="cftl-flow-rk4",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for Thomas's cyclically symmetric 3D attractor with states (x, y, z) and parameter b = 1/5: "
            "dx/dt = sine(y) - b * x, dy/dt = sine(z) - b * y, dz/dt = sine(x) - b * z. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system thomas3d
format fp64
round rne
state x, y, z
param b = 1/5
d/dt x = sin(y) - b * x
d/dt y = sin(z) - b * y
d/dt z = sin(x) - b * z
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(0), Fraction(-1)), (Fraction(1, 2), Fraction(1), Fraction(1, 4))),
        reference_fn=rk4_oracle(
            lambda s: [mpmath.sin(s[1]) - mpmath.mpf("0.2") * s[0], mpmath.sin(s[2]) - mpmath.mpf("0.2") * s[1], mpmath.sin(s[0]) - mpmath.mpf("0.2") * s[2]],
            Fraction(1, 8),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_17_sir_epidemic",
        family="cftl-flow-rk4",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for the SIR epidemic model with states (S, I, R) and parameters beta = 3/2, gamma = 1/2: "
            "let rate = beta * S * I; dS/dt = -rate, dI/dt = fused-multiply-add(-gamma, I, rate), dR/dt = gamma * I. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/8."
        ),
        reference_canonical="""\
system sir_ode
format fp64
round rne
state S, I, R
param beta = 3/2, gamma = 1/2
let rate = beta * S * I
d/dt S = -rate
d/dt I = fma(-gamma, I, rate)
d/dt R = gamma * I
step rk4, h = 1/8
""",
        n_steps=4,
        initial_states=((Fraction(9, 10), Fraction(1, 10), Fraction(0)),),
        reference_fn=rk4_oracle(
            lambda s: [-mpmath.mpf("1.5") * s[0] * s[1], mpmath.mpf("1.5") * s[0] * s[1] - mpmath.mpf("0.5") * s[1], mpmath.mpf("0.5") * s[1]],
            Fraction(1, 8),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_18_halvorsen",
        family="cftl-flow-rk4",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a Halvorsen-like 3D system with states (x, y, z) and parameter a = 7/5: "
            "dx/dt = fused-multiply-add(-a, x, -(4 * y) - 4 * z - y * y), "
            "dy/dt = fused-multiply-add(-a, y, -(4 * z) - 4 * x - z * z), "
            "dz/dt = fused-multiply-add(-a, z, -(4 * x) - 4 * y - x * x). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/64."
        ),
        reference_canonical="""\
system halvorsen
format fp64
round rne
state x, y, z
param a = 7/5
d/dt x = fma(-a, x, -(4 * y) - 4 * z - y * y)
d/dt y = fma(-a, y, -(4 * z) - 4 * x - z * z)
d/dt z = fma(-a, z, -(4 * x) - 4 * y - x * x)
step rk4, h = 1/64
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(0), Fraction(0)),),
        reference_fn=rk4_oracle(
            lambda s: [
                -mpmath.mpf("1.4") * s[0] - 4 * s[1] - 4 * s[2] - s[1] ** 2,
                -mpmath.mpf("1.4") * s[1] - 4 * s[2] - 4 * s[0] - s[2] ** 2,
                -mpmath.mpf("1.4") * s[2] - 4 * s[0] - 4 * s[1] - s[0] ** 2,
            ],
            Fraction(1, 64),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_19_clamped_control",
        family="cftl-flow-rk4",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a saturated-actuator 2D system with states (x, v): "
            "let u = minimum(1, maximum(-1, -(2 * x + v))); dx/dt = v, dv/dt = u - v / 4. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system sat_ctrl
format fp64
round rne
state x, v
let u = min(1, max(-1, -(2 * x + v)))
d/dt x = v
d/dt v = u - v / 4
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(2), Fraction(0)), (Fraction(-2), Fraction(0)), (Fraction(-1, 4), Fraction(1, 2))),
        reference_fn=rk4_oracle(
            lambda s: [s[1], min(mpmath.mpf(1), max(mpmath.mpf(-1), -(2 * s[0] + s[1]))) - s[1] / 4],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_20_exp_predator",
        family="cftl-flow-rk4",
        difficulty="L3",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for an exponential-response 2D predator-prey flow with states (x, y): "
            "let sat = 1 - natural_exponential(-x); dx/dt = x * (1 - x / 4) - y * sat, dy/dt = y * (sat - 1/2). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system exp_pred
format fp64
round rne
state x, y
let sat = 1 - exp(-x)
d/dt x = x * (1 - x / 4) - y * sat
d/dt y = y * (sat - 1/2)
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(1)), (Fraction(2), Fraction(1, 2))),
        reference_fn=rk4_oracle(
            lambda s: [s[0] * (1 - s[0] / 4) - s[1] * (1 - mpmath.exp(-s[0])), s[1] * ((1 - mpmath.exp(-s[0])) - mpmath.mpf("0.5"))],
            Fraction(1, 16),
        ),
    ))

    # ---- L4 (5 tasks): high-precision fp128, 4D coupled systems, multi-let nonlinear flows ----
    T.append(CftlTaskSpec(
        task_id="cftl_flow_21_kepler_fp128",
        family="cftl-flow-rk4",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 128-bit IEEE 754 floating-point with round-to-nearest-even "
            "for perturbed 2D Kepler motion with states (x, y, vx, vy) and parameter eps = 1/20: "
            "let r2 = x * x + y * y, let r = square_root(r2), let coeff = -(1 / (r2 * r) + eps / (r2 * r2)); "
            "dx/dt = vx, dy/dt = vy, dvx/dt = x * coeff, dvy/dt = y * coeff. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/32."
        ),
        reference_canonical="""\
system kepler_p128
format fp128
round rne
state x, y, vx, vy
param eps = 1/20
let r2 = x * x + y * y
let r = sqrt(r2)
let coeff = -(1 / (r2 * r) + eps / (r2 * r2))
d/dt x = vx
d/dt y = vy
d/dt vx = x * coeff
d/dt vy = y * coeff
step rk4, h = 1/32
""",
        n_steps=3,
        initial_states=((Fraction(1), Fraction(0), Fraction(0), Fraction(1)),),
        reference_fn=rk4_oracle(
            lambda s: [
                s[2], s[3],
                -s[0] * (1 / ((s[0] ** 2 + s[1] ** 2) * mpmath.sqrt(s[0] ** 2 + s[1] ** 2)) + mpmath.mpf("0.05") / (s[0] ** 2 + s[1] ** 2) ** 2),
                -s[1] * (1 / ((s[0] ** 2 + s[1] ** 2) * mpmath.sqrt(s[0] ** 2 + s[1] ** 2)) + mpmath.mpf("0.05") / (s[0] ** 2 + s[1] ** 2) ** 2),
            ],
            Fraction(1, 32),
        ),
        rel_tol=1e-18,
        abs_tol=1e-20,
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_22_coupled_pendula",
        family="cftl-flow-rk4",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for two spring-coupled damped pendula with states (q1, q2, p1, p2) and parameters g = 4, k = 3/4, d = 1/8: "
            "let spring = k * (q2 - q1); "
            "dq1/dt = p1, dq2/dt = p2, "
            "dp1/dt = -(g * sine(q1)) + spring - d * p1, "
            "dp2/dt = -(g * sine(q2)) - spring - d * p2. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system coupled_pend
format fp64
round rne
state q1, q2, p1, p2
param g = 4, k = 3/4, d = 1/8
let spring = k * (q2 - q1)
d/dt q1 = p1
d/dt q2 = p2
d/dt p1 = -(g * sin(q1)) + spring - d * p1
d/dt p2 = -(g * sin(q2)) - spring - d * p2
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(-1, 4), Fraction(0), Fraction(1, 2)),),
        reference_fn=rk4_oracle(
            lambda s: [
                s[2], s[3],
                -4 * mpmath.sin(s[0]) + mpmath.mpf("0.75") * (s[1] - s[0]) - mpmath.mpf("0.125") * s[2],
                -4 * mpmath.sin(s[1]) - mpmath.mpf("0.75") * (s[1] - s[0]) - mpmath.mpf("0.125") * s[3],
            ],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_23_hodgkin_reduced",
        family="cftl-flow-rk4",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a sigmoid-gated 2D neuron model with states (v, n): "
            "let s_inf = 1 / (1 + natural_exponential(-(2 * v))); "
            "let tau = 1 + cosine(v) / 2; "
            "dv/dt = s_inf - n - v / 2, dn/dt = (s_inf - n) / tau. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system neuron_gate
format fp64
round rne
state v, n
let s_inf = 1 / (1 + exp(-(2 * v)))
let tau = 1 + cos(v) / 2
d/dt v = s_inf - n - v / 2
d/dt n = (s_inf - n) / tau
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1, 4)), (Fraction(-1), Fraction(3, 4))),
        reference_fn=rk4_oracle(
            lambda s: [
                1 / (1 + mpmath.exp(-2 * s[0])) - s[1] - s[0] / 2,
                (1 / (1 + mpmath.exp(-2 * s[0])) - s[1]) / (1 + mpmath.cos(s[0]) / 2),
            ],
            Fraction(1, 16),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_24_piecewise_chua",
        family="cftl-flow-rk4",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a piecewise-linear Chua circuit with states (x, y, z) and parameters alpha = 9, beta = 14: "
            "let h_x = -(5/7) * x + (-(8/7) + 5/7) * (absolute_value(x + 1) - absolute_value(x - 1)) / 2; "
            "dx/dt = alpha * (y - x - h_x), dy/dt = x - y + z, dz/dt = -(beta * y). "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/64."
        ),
        reference_canonical="""\
system chua3d
format fp64
round rne
state x, y, z
param alpha = 9, beta = 14
let h_x = -(5/7) * x + (-(8/7) + 5/7) * (abs(x + 1) - abs(x - 1)) / 2
d/dt x = alpha * (y - x - h_x)
d/dt y = x - y + z
d/dt z = -(beta * y)
step rk4, h = 1/64
""",
        n_steps=4,
        initial_states=(
            (Fraction(1, 2), Fraction(0), Fraction(-1, 2)),
            (Fraction(3, 2), Fraction(0), Fraction(-1, 2)),
            (Fraction(-3, 2), Fraction(0), Fraction(1, 2)),
        ),
        reference_fn=rk4_oracle(
            lambda s: [
                9 * (s[1] - s[0] - (-mpmath.mpf(5) / 7 * s[0] + (-mpmath.mpf(8) / 7 + mpmath.mpf(5) / 7) * (abs(s[0] + 1) - abs(s[0] - 1)) / 2)),
                s[0] - s[1] + s[2],
                -14 * s[1],
            ],
            Fraction(1, 64),
        ),
    ))

    T.append(CftlTaskSpec(
        task_id="cftl_flow_25_switched_flow",
        family="cftl-flow-rk4",
        difficulty="L4",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for a switched-regime 3D flow with states (x, y, z): "
            "let gain = cosine(z) if x < y else sine(z); "
            "dx/dt = gain - x / 2, dy/dt = fused-multiply-add(x, y, -z) / 4, dz/dt = minimum(x, y) - z / 2. "
            "Integrate with 4th-order Runge-Kutta and step size h = 1/16."
        ),
        reference_canonical="""\
system switched3d
format fp64
round rne
state x, y, z
let gain = select(x < y, cos(z), sin(z))
d/dt x = gain - x / 2
d/dt y = fma(x, y, -z) / 4
d/dt z = min(x, y) - z / 2
step rk4, h = 1/16
""",
        n_steps=4,
        initial_states=(
            (Fraction(0), Fraction(1), Fraction(1, 2)),
            (Fraction(2), Fraction(1), Fraction(1, 2)),
            (Fraction(1), Fraction(1), Fraction(1, 2)),
        ),
        reference_fn=rk4_oracle(
            lambda s: [
                (mpmath.cos(s[2]) if s[0] < s[1] else mpmath.sin(s[2])) - s[0] / 2,
                (s[0] * s[1] - s[2]) / 4,
                min(s[0], s[1]) - s[2] / 2,
            ],
            Fraction(1, 16),
        ),
    ))

    assert len(T) == 25
    return T

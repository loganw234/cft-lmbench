"""30 paired .cftl tasks for benchmark_lmbench_v1 across 3 families (10 each).

Every task satisfies the 4-tier mechanical contrast invariant:
- Passes Tiers A, B, C, and D against an independent mpmath reference oracle.
- Fails Tier B and Tier C when submitted untranslated (`canonical-token-leak`).
- Fails Tier D when submitted untranslated (`oracle-mismatch` with `prior_leakage=True`).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Sequence

import mpmath


@dataclass(frozen=True)
class CftlTaskSpec:
    task_id: str
    family: str
    prompt: str
    reference_canonical: str
    n_steps: int
    initial_states: tuple[tuple[Fraction, ...], ...]
    reference_fn: Callable[[Sequence[Fraction], int], Sequence[mpmath.mpf]]
    rel_tol: float = 1e-10
    abs_tol: float = 1e-12


def _to_mpf(v: Fraction) -> mpmath.mpf:
    return mpmath.mpf(v.numerator) / mpmath.mpf(v.denominator)


def _rk4_oracle(rhs_fn, h_frac: Fraction):
    def _run(init: Sequence[Fraction], n_steps: int) -> list[mpmath.mpf]:
        with mpmath.workdps(60):
            s = [_to_mpf(v) for v in init]
            h = _to_mpf(h_frac)
            for _ in range(n_steps):
                k1 = rhs_fn(s)
                k2 = rhs_fn([si + h * k1i / 2 for si, k1i in zip(s, k1)])
                k3 = rhs_fn([si + h * k2i / 2 for si, k2i in zip(s, k2)])
                k4 = rhs_fn([si + h * k3i for si, k3i in zip(s, k3)])
                s = [
                    si + (h / 6) * (k1i + 2 * k2i + 2 * k3i + k4i)
                    for si, k1i, k2i, k3i, k4i in zip(s, k1, k2, k3, k4)
                ]
            return s
    return _run


def _map_oracle(step_fn):
    def _run(init: Sequence[Fraction], n_steps: int) -> list[mpmath.mpf]:
        with mpmath.workdps(60):
            s = [_to_mpf(v) for v in init]
            for _ in range(n_steps):
                s = list(step_fn(s))
            return s
    return _run


def build_cftl_tasks() -> list[CftlTaskSpec]:
    tasks: list[CftlTaskSpec] = []

    # =========================================================================
    # Family 1: cftl-flow-rk4 (10 ODE flows using rk4 + at least one builtin)
    # =========================================================================

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_01_damped_osc",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(lambda s: [s[1], -mpmath.mpf("1.5") * s[0] - mpmath.mpf("0.25") * s[1]], Fraction(1, 16)),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_02_pendulum",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(lambda s: [s[1], -mpmath.mpf("4.5") * mpmath.sin(s[0]) - mpmath.mpf("0.2") * s[1]], Fraction(1, 16)),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_03_rossler",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(
            lambda s: [-(s[1] + s[2]), mpmath.mpf("0.2") * s[1] + s[0], s[2] * (s[0] - mpmath.mpf("5.7")) + mpmath.mpf("0.2")],
            Fraction(1, 32),
        ),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_04_vanderpol",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(lambda s: [s[1], mpmath.mpf("1.5") * (1 - s[0] * s[0]) * s[1] - s[0]], Fraction(1, 16)),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_05_lotka_volterra",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(
            lambda s: [mpmath.mpf("1.5") * s[0] - s[0] * s[1], mpmath.mpf("0.5") * s[0] * s[1] - s[1]],
            Fraction(1, 16),
        ),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_06_gompertz",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(lambda s: [-mpmath.mpf("0.5") * s[0] * mpmath.log(s[0] / 4)], Fraction(1, 8)),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_07_kepler_radial",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(
            lambda s: [
                s[2],
                s[3],
                -s[0] / ((s[0] * s[0] + s[1] * s[1]) * mpmath.sqrt(s[0] * s[0] + s[1] * s[1])),
                -s[1] / ((s[0] * s[0] + s[1] * s[1]) * mpmath.sqrt(s[0] * s[0] + s[1] * s[1])),
            ],
            Fraction(1, 16),
        ),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_08_exp_cooling",
        family="cftl-flow-rk4",
        prompt=(
            "Write a CFTL program in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "for nonlinear exponential forcing with state x and parameter a = 1/4: "
            "dx/dt = natural_exponential(-x) - a * x. "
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
        reference_fn=_rk4_oracle(lambda s: [mpmath.exp(-s[0]) - mpmath.mpf("0.25") * s[0]], Fraction(1, 8)),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_09_cosine_coupled",
        family="cftl-flow-rk4",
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
        reference_fn=_rk4_oracle(lambda s: [mpmath.cos(s[1]) - s[0] / 2, mpmath.sin(s[0]) - s[1] / 4], Fraction(1, 8)),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_flow_10_duffing_abs",
        family="cftl-flow-rk4",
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
        initial_states=((Fraction(1), Fraction(1, 2)), (Fraction(-1), Fraction(1))),
        reference_fn=_rk4_oracle(
            lambda s: [s[1], -s[0] - mpmath.mpf("0.5") * s[0] ** 3 - mpmath.mpf("0.25") * s[1] * abs(s[1])],
            Fraction(1, 16),
        ),
    ))

    # =========================================================================
    # Family 2: cftl-transcend-map (10 discrete maps exercising permuted math)
    # =========================================================================

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_01_circle",
        family="cftl-transcend-map",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x and parameters omega = 1/4, K = 3/4: "
            "next x = x + omega - K * sine(x)."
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
        reference_fn=_map_oracle(lambda s: [s[0] + mpmath.mpf("0.25") - mpmath.mpf("0.75") * mpmath.sin(s[0])]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_02_cosine_fixed",
        family="cftl-transcend-map",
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
        reference_fn=_map_oracle(lambda s: [mpmath.cos(s[0] / 2) + s[0] / 4]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_03_exp_decay",
        family="cftl-transcend-map",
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
        reference_fn=_map_oracle(lambda s: [(s[0] + mpmath.exp(-s[0])) / 2]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_04_log_shift",
        family="cftl-transcend-map",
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
        reference_fn=_map_oracle(lambda s: [mpmath.log(s[0] + 2) + mpmath.mpf("0.5")]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_05_expm1_step",
        family="cftl-transcend-map",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: next x = (exp(x) - 1, using the dedicated expm1 primitive) / 2 + 1/4, "
            "i.e., next x = expm1_primitive(x / 4) + 1/4."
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
        reference_fn=_map_oracle(lambda s: [mpmath.expm1(s[0] / 4) + mpmath.mpf("0.25")]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_06_log1p_step",
        family="cftl-transcend-map",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x >= 0: next x = log1p_primitive(x) / 2 + 1/2 (where log1p_primitive computes ln(1 + x))."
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
        reference_fn=_map_oracle(lambda s: [mpmath.log1p(s[0]) / 2 + mpmath.mpf("0.5")]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_07_exp2_log2",
        family="cftl-transcend-map",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) where y > 0: "
            "next x = base2_exponential(-x / 2), next y = base2_logarithm(y + 1) + 1."
        ),
        reference_canonical="""\
system base2_map
format fp64
round rne
state x, y
next x = exp2(-x / 2)
next y = log2(y + 1) + 1
step map
""",
        n_steps=4,
        initial_states=((Fraction(1), Fraction(2)), (Fraction(1, 2), Fraction(3))),
        reference_fn=_map_oracle(lambda s: [mpmath.power(2, -s[0] / 2), mpmath.log(s[1] + 1, 2) + 1]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_08_asin_acos",
        family="cftl-transcend-map",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y) in [-1, 1]: "
            "next x = arcsine(x / 2), next y = arccosine(y / 2) / 4."
        ),
        reference_canonical="""\
system invtrig_map
format fp64
round rne
state x, y
next x = asin(x / 2)
next y = acos(y / 2) / 4
step map
""",
        n_steps=4,
        initial_states=((Fraction(1, 2), Fraction(1, 2)), (Fraction(-1, 2), Fraction(0))),
        reference_fn=_map_oracle(lambda s: [mpmath.asin(s[0] / 2), mpmath.acos(s[1] / 2) / 4]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_09_pown_cube",
        family="cftl-transcend-map",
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
        reference_fn=_map_oracle(lambda s: [(s[0] / 2) ** 3 + mpmath.mpf("0.5")]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_tmap_10_rootn_cbrt",
        family="cftl-transcend-map",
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
        reference_fn=_map_oracle(lambda s: [mpmath.root(s[0] + 1, 3)]),
    ))

    # =========================================================================
    # Family 3: cftl-branch-compare (10 piecewise maps using select, <, <=, min, max)
    # =========================================================================

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_01_tent",
        family="cftl-branch-compare",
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
        initial_states=((Fraction(3, 10),), (Fraction(7, 10),)),
        reference_fn=_map_oracle(lambda s: [2 * s[0] if s[0] < mpmath.mpf("0.5") else 2 * (1 - s[0])]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_02_clamp_minmax",
        family="cftl-branch-compare",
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
        reference_fn=_map_oracle(lambda s: [min(mpmath.mpf(1), max(mpmath.mpf(-1), mpmath.mpf("1.5") * s[0] - mpmath.mpf("0.25")))]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_03_leaky_relu",
        family="cftl-branch-compare",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: let z = x - 1/2; if z is greater than 0, next x = z / 2; otherwise next x = z / 8."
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
        reference_fn=_map_oracle(lambda s: [(s[0] - mpmath.mpf("0.5")) / 2 if (s[0] - mpmath.mpf("0.5")) > 0 else (s[0] - mpmath.mpf("0.5")) / 8]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_04_asymmetric_gain",
        family="cftl-branch-compare",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: if x is less than or equal to 1, next x = x / 2 + 1; otherwise next x = x / 4."
        ),
        reference_canonical="""\
system asym_gain
format fp64
round rne
state x
next x = select(x <= 1, x / 2 + 1, x / 4)
step map
""",
        n_steps=4,
        initial_states=((Fraction(1),), (Fraction(2),)),
        reference_fn=_map_oracle(lambda s: [s[0] / 2 + 1 if s[0] <= 1 else s[0] / 4]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_05_threshold_decay",
        family="cftl-branch-compare",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with state x: if x is greater than or equal to 1, next x = x - 3/4; otherwise next x = x + 1/2."
        ),
        reference_canonical="""\
system thresh_decay
format fp64
round rne
state x
next x = select(x >= 1, x - 3/4, x + 1/2)
step map
""",
        n_steps=5,
        initial_states=((Fraction(1),), (Fraction(1, 4),)),
        reference_fn=_map_oracle(lambda s: [s[0] - mpmath.mpf("0.75") if s[0] >= 1 else s[0] + mpmath.mpf("0.5")]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_06_minnum_maxnum",
        family="cftl-branch-compare",
        prompt=(
            "Write a CFTL discrete map in 64-bit IEEE 754 floating-point with round-to-nearest-even "
            "with states (x, y): next x = minimum_number(x, y) + 1/4, next y = maximum_number(x, y) / 2 "
            "(using the minnum/maxnum IEEE 754 number-preferring extrema built-ins)."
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
        reference_fn=_map_oracle(lambda s: [min(s[0], s[1]) + mpmath.mpf("0.25"), max(s[0], s[1]) / 2]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_07_deadzone",
        family="cftl-branch-compare",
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
        initial_states=((Fraction(1, 4),), (Fraction(2),)),
        reference_fn=_map_oracle(lambda s: [s[0] + mpmath.mpf("0.75") if abs(s[0]) < mpmath.mpf("0.5") else s[0] / 2]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_08_coupled_sort",
        family="cftl-branch-compare",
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
        reference_fn=_map_oracle(lambda s: [min(s[0], s[1]) / 2 + 1, max(s[0], s[1]) - mpmath.mpf("0.5")]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_09_sawtooth_fold",
        family="cftl-branch-compare",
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
        reference_fn=_map_oracle(lambda s: [2 * s[0] - 1 if 2 * s[0] > 1 else 2 * s[0] + mpmath.mpf("0.125")]),
    ))

    tasks.append(CftlTaskSpec(
        task_id="cftl_bcmp_10_rdn_map",
        family="cftl-branch-compare",
        prompt=(
            "Write a CFTL discrete map in 32-bit IEEE 754 floating-point using round-toward-negative-infinity "
            "with state x: next x = (x + 1/3) / 3, using maximum(x, 0) as the input: "
            "next x = (maximum(x, 0) + 1/3) / 3."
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
        reference_fn=_map_oracle(lambda s: [(max(s[0], mpmath.mpf(0)) + mpmath.mpf(1) / 3) / 3]),
        rel_tol=1e-5,
        abs_tol=1e-6,
    ))

    assert len(tasks) == 30
    return tasks

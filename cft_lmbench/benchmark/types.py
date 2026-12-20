"""Shared benchmark task dataclasses, difficulty strata, and independent mpmath oracles."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Sequence

import mpmath

from ..requirements import CftaRequirements

DIFFICULTIES: tuple[str, ...] = ("L1", "L2", "L3", "L4")


@dataclass(frozen=True)
class CftlTaskSpec:
    task_id: str
    family: str
    difficulty: str  # "L1" | "L2" | "L3" | "L4"
    prompt: str
    reference_canonical: str
    n_steps: int
    initial_states: tuple[tuple[Fraction, ...], ...]
    reference_fn: Callable[[Sequence[Fraction], int], Sequence[mpmath.mpf]]
    rel_tol: float = 1e-10
    abs_tol: float = 1e-12
    expected_format: str | None = None
    expected_round: str | None = None
    expected_integrator: str | None = None
    required_ops: tuple[str, ...] = ()


@dataclass(frozen=True)
class CftaTaskSpec:
    task_id: str
    family: str
    difficulty: str  # "L1" | "L2" | "L3" | "L4"
    prompt: str
    reference_canonical: str
    test_lanes: tuple[tuple[Fraction, Fraction, Fraction], ...]
    reference_fn: Callable[[Fraction, Fraction, Fraction], Sequence[mpmath.mpf | Fraction | int]]
    expected_format: str = "fp64"
    rel_tol: float = 1e-12
    abs_tol: float = 1e-12
    exact_bit_match: bool = False
    requirements: CftaRequirements | None = None


def to_mpf(v: Fraction) -> mpmath.mpf:
    return mpmath.mpf(v.numerator) / mpmath.mpf(v.denominator)


def rk4_oracle(rhs_fn, h_frac: Fraction, *, dps: int = 85):
    """Independent high-precision RK4 reference oracle (never calls cft-fp256)."""
    def _run(init: Sequence[Fraction], n_steps: int) -> list[mpmath.mpf]:
        with mpmath.workdps(dps):
            s = [to_mpf(v) for v in init]
            h = to_mpf(h_frac)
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


def map_oracle(step_fn, *, dps: int = 85):
    """Independent high-precision discrete map reference oracle."""
    def _run(init: Sequence[Fraction], n_steps: int) -> list[mpmath.mpf]:
        with mpmath.workdps(dps):
            s = [to_mpf(v) for v in init]
            for _ in range(n_steps):
                s = list(step_fn(s))
            return s
    return _run

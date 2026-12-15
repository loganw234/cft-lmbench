"""Unified 250-task paired 4-tier stratified benchmark suite (`benchmark_lmbench_v1`).

Composition:
- 250 base tasks (125 .cftl + 125 .cfta) across 10 balanced families (25 each).
- 4 difficulty strata: L1 (60), L2 (70), L3 (70), L4 (50).
- × 4 semantic-shift tiers (A, B, C, D) = 1,000 exact paired instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..authority import Authority, TIER_IDS
from ..prompts import system_prompt_for
from ..tiers import canonical_to_surface
from ..verify import TierVerdict, verify_cfta_tier, verify_cftl_tier
from . import (
    cfta_arith,
    cfta_branch,
    cfta_loops,
    cfta_numerical,
    cfta_scratch,
    cftl_arrays,
    cftl_branch,
    cftl_flows,
    cftl_mixed,
    cftl_transcend,
)
from .types import DIFFICULTIES

SUITE_VERSION = "lmbench-v1"


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    language: str    # "cftl" | "cfta"
    family: str
    difficulty: str  # "L1" | "L2" | "L3" | "L4"
    prompt: str
    reference_canonical: str
    score_fn: Callable[..., TierVerdict]

    def system_prompt(self, tier: str) -> str:
        return system_prompt_for(tier, self.language)

    def reference_for_tier(self, tier: str) -> str:
        return canonical_to_surface(self.reference_canonical, tier, self.language)

    def score(self, auth: Authority, raw_output: str, *, tier: str, **kwargs) -> TierVerdict:
        return self.score_fn(auth, raw_output, tier=tier, **kwargs)


def build_benchmark_v1() -> list[BenchmarkTask]:
    """Return the ordered list of 250 paired base tasks (125 .cftl + 125 .cfta)."""
    out: list[BenchmarkTask] = []

    cftl_specs = (
        cftl_flows.build_tasks()
        + cftl_transcend.build_tasks()
        + cftl_branch.build_tasks()
        + cftl_arrays.build_tasks()
        + cftl_mixed.build_tasks()
    )
    for spec in cftl_specs:
        def _make_cftl_scorer(s=spec):
            def _score(auth: Authority, raw_output: str, *, tier: str, **kwargs) -> TierVerdict:
                return verify_cftl_tier(
                    auth,
                    raw_output,
                    tier=tier,
                    n_steps=s.n_steps,
                    initial_states=s.initial_states,
                    reference_fn=s.reference_fn,
                    rel_tol=s.rel_tol,
                    abs_tol=s.abs_tol,
                    **kwargs,
                )
            return _score

        out.append(BenchmarkTask(
            task_id=spec.task_id,
            language="cftl",
            family=spec.family,
            difficulty=spec.difficulty,
            prompt=spec.prompt,
            reference_canonical=spec.reference_canonical,
            score_fn=_make_cftl_scorer(),
        ))

    cfta_specs = (
        cfta_arith.build_tasks()
        + cfta_branch.build_tasks()
        + cfta_loops.build_tasks()
        + cfta_scratch.build_tasks()
        + cfta_numerical.build_tasks()
    )
    for spec in cfta_specs:
        def _make_cfta_scorer(s=spec):
            def _score(auth: Authority, raw_output: str, *, tier: str, **kwargs) -> TierVerdict:
                return verify_cfta_tier(
                    auth,
                    raw_output,
                    tier=tier,
                    test_lanes=s.test_lanes,
                    reference_fn=s.reference_fn,
                    rel_tol=s.rel_tol,
                    abs_tol=s.abs_tol,
                    expected_format=s.expected_format,
                    **kwargs,
                )
            return _score

        out.append(BenchmarkTask(
            task_id=spec.task_id,
            language="cfta",
            family=spec.family,
            difficulty=spec.difficulty,
            prompt=spec.prompt,
            reference_canonical=spec.reference_canonical,
            score_fn=_make_cfta_scorer(),
        ))

    assert len(out) == 250, f"expected 250 tasks, got {len(out)}"
    assert len({t.task_id for t in out}) == 250, "duplicate task_id detected"
    for t in out:
        assert t.difficulty in DIFFICULTIES, f"invalid difficulty {t.difficulty!r} on {t.task_id}"
    return out


def iter_paired_instances(
    tiers: tuple[str, ...] = TIER_IDS,
    *,
    difficulties: tuple[str, ...] | None = None,
    languages: tuple[str, ...] | None = None,
):
    """Yield `(tier, BenchmarkTask)` over all matching paired instances."""
    tasks = build_benchmark_v1()
    for tier in tiers:
        for task in tasks:
            if difficulties and task.difficulty not in difficulties:
                continue
            if languages and task.language not in languages:
                continue
            yield tier, task

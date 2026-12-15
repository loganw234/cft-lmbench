"""Unified 60-task paired 4-tier benchmark suite (`benchmark_lmbench_v1`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..authority import Authority, TIER_IDS
from ..prompts import system_prompt_for
from ..tiers import canonical_to_surface
from ..verify import TierVerdict, verify_cfta_tier, verify_cftl_tier
from .suite_cfta import build_cfta_tasks
from .suite_cftl import build_cftl_tasks

SUITE_VERSION = "lmbench-v1"


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    language: str   # "cftl" | "cfta"
    family: str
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
    """Return the ordered list of 60 paired base tasks (30 .cftl + 30 .cfta)."""
    out: list[BenchmarkTask] = []

    for spec in build_cftl_tasks():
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
            prompt=spec.prompt,
            reference_canonical=spec.reference_canonical,
            score_fn=_make_cftl_scorer(),
        ))

    for spec in build_cfta_tasks():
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
            prompt=spec.prompt,
            reference_canonical=spec.reference_canonical,
            score_fn=_make_cfta_scorer(),
        ))

    assert len(out) == 60
    assert len({t.task_id for t in out}) == 60
    return out


def iter_paired_instances(tiers: tuple[str, ...] = TIER_IDS):
    """Yield `(tier, BenchmarkTask)` over all 60 × len(tiers) = 240 paired instances."""
    tasks = build_benchmark_v1()
    for tier in tiers:
        for task in tasks:
            yield tier, task

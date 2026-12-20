"""Unified 250-task paired 4-tier stratified benchmark suite (`benchmark_lmbench_v1`).

Composition:
- 250 base tasks (125 .cftl + 125 .cfta) across 10 balanced families (25 each).
- 4 difficulty strata: L1 (60), L2 (70), L3 (70), L4 (50).
- × 4 semantic-shift tiers (A, B, C, D) = 1,000 exact paired instances.

Hardening (lmbench-v1.1, incorporating cft-llm RO-Crate audit Rounds 1–8):
- All 125 .cftl tasks enforce exact expected format, rounding mode, and integrator.
- Directed-rounding and TwoSum EFT .cfta tasks enforce exact IEEE-754 deposit bits.
- All .cfta tasks with explicit prompt constructs (loops, scratch memory, predication,
  quiet regions, raw integer bit-ops, hardware seeds, augmented addition) enforce
  authority-backed backward live-opcode slicing + fail-closed dynamic opcode ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable

from ..authority import Authority, TIER_IDS
from ..prompts import system_prompt_for
from ..requirements import CftaRequirements
from ..tiers import TierSpec, canonical_to_surface
from ..verify import (
    TierVerdict,
    compute_cfta_reference_bits,
    verify_cfta_tier,
    verify_cftl_tier,
)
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
from .types import DIFFICULTIES, CftaTaskSpec, CftlTaskSpec

SUITE_VERSION = "lmbench-v1.3"

_BIT_OPS = frozenset({"iand", "ior", "ixor", "iadd", "isub", "ishl", "ishr"})
_CFTL_DEDICATED_REQUIRED_OPS = frozenset({
    "expm1",
    "log1p",
    "pown",
    "rootn",
    "minnum",
    "maxnum",
    "exp2",
    "log2",
})
_SCRATCH_STORE_OPS = frozenset({"stl", "stx"})
_SCRATCH_LOAD_OPS = frozenset({"ldl", "ldx"})
_SEED_OPS = frozenset({"recip_seed", "rsqrt_seed"})
_PROMPT_ASKS_LOOP_RE = re.compile(r"\bloop\b", re.IGNORECASE)
_PROMPT_ASKS_INDEXED_RE = re.compile(r"\bindexed\b", re.IGNORECASE)


def _default_cfta_requirements(spec: CftaTaskSpec) -> CftaRequirements | None:
    """Derive explicit structural/live-opcode requirements strictly aligned with the prompt."""
    if spec.requirements is not None:
        return spec.requirements

    tid = spec.task_id
    ref = spec.reference_canonical.lower()
    asks_loop = bool(_PROMPT_ASKS_LOOP_RE.search(spec.prompt))
    asks_indexed = bool(_PROMPT_ASKS_INDEXED_RE.search(spec.prompt))

    if tid in ("cfta_loop_17_nested_3x2", "cfta_loop_22_nested_dep3"):
        return CftaRequirements(
            required_live_op_groups=(frozenset({"repeat"}),),
            min_loop_depth=2,
        )

    if tid.startswith("cfta_loop_"):
        if asks_loop:
            return CftaRequirements(required_live_op_groups=(frozenset({"repeat"}),))
        return None

    if tid.startswith("cfta_mem_"):
        groups: list[frozenset[str]] = [
            frozenset({"stx"}) if (asks_indexed and re.search(r"\bstx\b", ref)) else _SCRATCH_STORE_OPS,
            frozenset({"ldx"}) if (asks_indexed and re.search(r"\bldx\b", ref)) else _SCRATCH_LOAD_OPS,
        ]
        if asks_loop:
            groups.append(frozenset({"repeat"}))
        return CftaRequirements(
            required_live_op_groups=tuple(groups),
            require_scratch_in_loop=asks_loop,
        )

    if tid == "cfta_arith_12_minnum_maxnum_pair":
        return CftaRequirements(
            required_live_op_groups=(frozenset({"minnum"}), frozenset({"maxnum"})),
        )

    if tid in ("cfta_cmp_19_setact_filter", "cfta_cmp_24_piecewise_quad_act"):
        return CftaRequirements(
            required_live_op_groups=(frozenset({"setact"}),),
            forbidden_live_ops=frozenset({"select"}),
        )

    if tid == "cfta_cmp_23_quiet_guarded_math":
        return CftaRequirements(
            required_reachable_ops=(frozenset({"quiet"}), frozenset({"endquiet"})),
            require_live_in_quiet=True,
            dynamic_ablation=False,
        )

    if tid == "cfta_num_24_kahan_augadd_loop":
        return CftaRequirements(
            required_live_op_groups=(
                frozenset({"repeat"}),
                frozenset({"augadd"}),
                frozenset({"augerr"}),
            ),
            require_ops_in_loop=(frozenset({"augadd"}), frozenset({"augerr"})),
        )

    if tid.startswith("cfta_num_"):
        if re.search(r"\b(recip_seed|rsqrt_seed)\b", ref):
            groups = []
            if re.search(r"\brecip_seed\b", ref):
                groups.append(frozenset({"recip_seed"}))
            if re.search(r"\brsqrt_seed\b", ref):
                groups.append(frozenset({"rsqrt_seed"}))
            return CftaRequirements(required_live_op_groups=tuple(groups))
        bit_ops_in_ref = sorted(
            op for op in ("iand", "ior", "ixor", "iadd", "isub", "ishl", "ishr")
            if re.search(rf"\b{op}\b", ref)
        )
        if bit_ops_in_ref:
            return CftaRequirements(
                required_live_op_groups=tuple(frozenset({op}) for op in bit_ops_in_ref),
                passthrough_ablation=True,
            )

    return None


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    language: str    # "cftl" | "cfta"
    family: str
    difficulty: str  # "L1" | "L2" | "L3" | "L4"
    prompt: str
    reference_canonical: str
    score_fn: Callable[..., TierVerdict]

    def system_prompt(self, tier: str | TierSpec) -> str:
        return system_prompt_for(tier, self.language)

    def reference_for_tier(self, tier: str | TierSpec) -> str:
        return canonical_to_surface(self.reference_canonical, tier, self.language)

    def score(self, auth: Authority, raw_output: str, *, tier: str | TierSpec, **kwargs) -> TierVerdict:
        return self.score_fn(auth, raw_output, tier=tier, **kwargs)


def build_benchmark_v1() -> list[BenchmarkTask]:
    """Return the ordered list of 250 paired base tasks (125 .cftl + 125 .cfta)."""
    out: list[BenchmarkTask] = []

    cftl_specs: list[CftlTaskSpec] = (
        cftl_flows.build_tasks()
        + cftl_transcend.build_tasks()
        + cftl_branch.build_tasks()
        + cftl_arrays.build_tasks()
        + cftl_mixed.build_tasks()
    )
    for spec in cftl_specs:
        meta_cache: dict[str, tuple[str, str, str, tuple[str, ...]]] = {}

        def _make_cftl_scorer(
            s: CftlTaskSpec = spec,
            cache: dict[str, tuple[str, str, str, tuple[str, ...]]] = meta_cache,
        ):
            def _score(auth: Authority, raw_output: str, *, tier: str | TierSpec, **kwargs) -> TierVerdict:
                if "meta" not in cache:
                    g = auth.lang.compile_text(s.reference_canonical, f"<ref:{s.task_id}>").graph
                    integ = g.integrator[0] if isinstance(g.integrator, tuple) else str(g.integrator)
                    req_ops = s.required_ops or tuple(
                        sorted(set(g.op_counts().keys()) & _CFTL_DEDICATED_REQUIRED_OPS)
                    )
                    cache["meta"] = (
                        s.expected_format or g.fmt.name,
                        s.expected_round or auth.softfloat.RND_NAMES[g.rnd],
                        s.expected_integrator or integ,
                        req_ops,
                    )
                exp_fmt, exp_rnd, exp_integ, req_ops = cache["meta"]
                return verify_cftl_tier(
                    auth,
                    raw_output,
                    tier=tier,
                    n_steps=s.n_steps,
                    initial_states=s.initial_states,
                    reference_fn=s.reference_fn,
                    rel_tol=s.rel_tol,
                    abs_tol=s.abs_tol,
                    expected_format=exp_fmt,
                    expected_round=exp_rnd,
                    expected_integrator=exp_integ,
                    required_ops=req_ops,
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

    cfta_specs: list[CftaTaskSpec] = (
        cfta_arith.build_tasks()
        + cfta_branch.build_tasks()
        + cfta_loops.build_tasks()
        + cfta_scratch.build_tasks()
        + cfta_numerical.build_tasks()
    )
    for spec in cfta_specs:
        reqs = _default_cfta_requirements(spec)
        bits_cache: dict[str, tuple[tuple[int, ...], ...]] = {}

        def _make_cfta_scorer(
            s: CftaTaskSpec = spec,
            r: CftaRequirements | None = reqs,
            bcache: dict[str, tuple[tuple[int, ...], ...]] = bits_cache,
        ):
            def _score(auth: Authority, raw_output: str, *, tier: str | TierSpec, **kwargs) -> TierVerdict:
                ref_bits = None
                if s.exact_bit_match:
                    if "bits" not in bcache:
                        bcache["bits"] = compute_cfta_reference_bits(
                            auth, s.reference_canonical, s.test_lanes
                        )
                    ref_bits = bcache["bits"]
                return verify_cfta_tier(
                    auth,
                    raw_output,
                    tier=tier,
                    test_lanes=s.test_lanes,
                    reference_fn=s.reference_fn,
                    rel_tol=s.rel_tol,
                    abs_tol=s.abs_tol,
                    expected_format=s.expected_format,
                    reference_bits=ref_bits,
                    requirements=r,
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
